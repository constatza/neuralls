"""The parse and bind steps of config loading read and write no file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from neuralls.composition.comparison.config_assembler import (
    bind_comparison_config,
    resolve_comparison_config,
)
from neuralls.composition.comparison.models import MatrixRef, PlannedSystem
from neuralls.domain.solver.models.provenance import SharedSingleMatrix
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders import (
    parse_case_config,
    parse_data_config,
    read_dataset_source,
)
from neuralls.platform.config.models.dataset_source import (
    DatasetSourceError,
    DatasetSourceErrorReason,
    SweepMember,
    parse_dataset_source,
    sweep_member_digest,
)
from neuralls.platform.config.models.experiments import CompareSettings
from neuralls.platform.config.sweep_expansion import SweepValueNotListed
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import MatrixId
from tests.comparison_support import (
    VIRTUAL_CASE_PATH,
    VIRTUAL_HOME,
    in_memory_case,
    virtual_settings,
)

DATASET_CONFIG_PATH = VIRTUAL_CASE_PATH.parent / "datasets" / "solutions.toml"
SPEC_PATH = VIRTUAL_CASE_PATH.parent / "datasets" / "ds.sweep.toml"


@pytest.fixture
def ctx() -> ConfigContext:
    return ConfigContext(
        config_path=VIRTUAL_CASE_PATH, settings=virtual_settings(), home_dir=VIRTUAL_HOME
    )


def test_a_dataset_entry_without_an_id_takes_the_id_of_its_dataset_config(
    ctx: ConfigContext,
) -> None:
    raw: dict[str, Any] = {"datasets": [{"path": "datasets/solutions.toml"}]}
    read: list[Path] = []

    def read_dataset_config(path: Path) -> dict[str, Any]:
        read.append(path)
        return {"id": "from-the-dataset-config"}

    case = parse_case_config(raw, ctx, read_dataset_config)

    assert [entry.id for entry in case.datasets] == ["from-the-dataset-config"]
    assert read == [DATASET_CONFIG_PATH]


def test_an_unknown_top_level_case_table_is_rejected(ctx: ConfigContext) -> None:
    raw: dict[str, Any] = {"mlflow": {"tracking_uri": "http://localhost:5000"}}

    with pytest.raises(ValidationError) as error:
        parse_case_config(raw, ctx)

    assert [(detail["loc"], detail["type"]) for detail in error.value.errors()] == [
        (("mlflow",), "extra_forbidden")
    ]


_SWEEP_SPEC: dict[str, Any] = {
    "id": "ds",
    "source": {"matrix_path": "${NEURALLS_PROCESSED_DIR}/matrix.mtx"},
    "generation": {"seed": 1, "strategy": [{"name": "cg_errors", "samples": [10, 20], "stop": 5}]},
    "output": {"data_dir": "${NEURALLS_PROCESSED_DIR}"},
}


def _hand_written_member(dataset_id: str, samples: int) -> dict[str, Any]:
    return {
        "id": dataset_id,
        "source": {"matrix_path": "${NEURALLS_PROCESSED_DIR}/matrix.mtx"},
        "generation": {
            "seed": 1,
            "strategy": [{"name": "cg_errors", "samples": samples, "stop": 5}],
        },
        "output": {"data_dir": "${NEURALLS_PROCESSED_DIR}"},
    }


@pytest.mark.parametrize(
    ("spec", "member"),
    [
        (_SWEEP_SPEC, _hand_written_member("ds-20", 20)),
        ({**_SWEEP_SPEC, "id_template": "ds-n{value}-x"}, _hand_written_member("ds-n20-x", 20)),
    ],
    ids=["default-id", "id-template"],
)
def test_a_sweep_member_equals_its_hand_written_config(
    ctx: ConfigContext, spec: dict[str, Any], member: dict[str, Any]
) -> None:
    rendered = read_dataset_source(SweepMember(SPEC_PATH, 20), {SPEC_PATH: spec}.__getitem__)

    assert parse_data_config(rendered, ctx) == parse_data_config(member, ctx)


def _spec_listing(samples: list[Any]) -> dict[str, Any]:
    strategy = {"name": "cg_errors", "samples": samples, "stop": 5}
    return {**_SWEEP_SPEC, "generation": {"seed": 1, "strategy": [strategy]}}


@pytest.mark.parametrize(
    ("listed", "value"),
    [([10, 20], 30), ([280.0, 1120.0], 1120)],
    ids=["absent", "int-for-listed-float"],
)
def test_a_sweep_value_the_spec_does_not_list_is_rejected(
    ctx: ConfigContext, listed: list[Any], value: int
) -> None:
    raw: dict[str, Any] = {
        "dataset_sweeps": [
            {"label": "samples", "sweep": "datasets/ds.sweep.toml", "values": [value]}
        ]
    }

    with pytest.raises(SweepValueNotListed) as error:
        parse_case_config(raw, ctx, {SPEC_PATH: _spec_listing(listed)}.__getitem__)

    assert (error.value.value, error.value.field, error.value.listed) == (
        value,
        "samples",
        tuple(listed),
    )


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({key: value for key, value in _SWEEP_SPEC.items() if key != "id"}, ValueError),
        ({**_SWEEP_SPEC, "id_template": "ds-fixed"}, ValueError),
        (_spec_listing([True, False]), TypeError),
    ],
    ids=["no-id", "template-without-value", "bool-values"],
)
def test_a_malformed_sweep_spec_is_rejected(spec: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        read_dataset_source(SweepMember(SPEC_PATH, 10), {SPEC_PATH: spec}.__getitem__)


def test_listing_another_value_leaves_a_members_identity_unchanged() -> None:
    before = sweep_member_digest(_spec_listing([10, 20]), 20, SPEC_PATH)

    assert sweep_member_digest(_spec_listing([10, 20, 80]), 20, SPEC_PATH) == before


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        (
            {"path": "datasets/a.toml", "sweep": "datasets/ds.sweep.toml", "value": 10},
            DatasetSourceErrorReason.PATH_AND_SWEEP,
        ),
        ({"sweep": "datasets/ds.sweep.toml"}, DatasetSourceErrorReason.INCOMPLETE_SWEEP),
        ({"display_name": "nothing"}, DatasetSourceErrorReason.NO_SOURCE),
    ],
    ids=["path-with-sweep", "sweep-without-value", "no-source"],
)
def test_a_dataset_entry_names_exactly_one_source(
    ctx: ConfigContext, entry: dict[str, Any], reason: DatasetSourceErrorReason
) -> None:
    with pytest.raises(DatasetSourceError) as error:
        parse_case_config({"datasets": [entry]}, ctx, {SPEC_PATH: _SWEEP_SPEC}.__getitem__)

    assert error.value.reason == reason


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (
            {"path": "datasets/solutions.toml", "display_name": "x"},
            DatasetSourceErrorReason.UNKNOWN_KEY,
        ),
        ({"path": "datasets/solutions.toml"}, DatasetSourceErrorReason.RELATIVE_PATH),
    ],
    ids=["unknown-key", "relative-without-context"],
)
def test_a_persisted_source_is_exactly_its_keys_with_absolute_paths(
    raw: dict[str, Any], reason: DatasetSourceErrorReason
) -> None:
    with pytest.raises(DatasetSourceError) as error:
        parse_dataset_source(raw, None)

    assert error.value.reason == reason


def test_binding_uses_the_given_matrix_path_and_compare_settings() -> None:
    case = in_memory_case(with_comparisons=True)
    entry, _ = case.comparisons
    planned = PlannedSystem(
        entry=entry,
        matrix=MatrixRef(matrix_id=MatrixId(3), row=5),
        rhs_row=None,
        rhs_ordinal=1,
        provenance=SharedSingleMatrix(raw_matrix_index=5),
    )
    matrix_path = Path("virtual/processed/solutions")

    bound = bind_comparison_config(
        CompareSettings(max_iterations=10),
        NotationPolicy.default(),
        planned,
        matrix_path=matrix_path,
    )

    assert bound.general.data.matrix_path == matrix_path
    assert bound.general.data.matrix_index == 5
    assert bound.general.params.max_iterations == 10


def test_binding_without_a_baseline_is_refused() -> None:
    case = in_memory_case(with_comparisons=True).model_copy(update={"compare": None})
    (entry, *_) = case.comparisons
    planned = PlannedSystem(
        entry=entry,
        matrix=MatrixRef(matrix_id=MatrixId(0), row=0),
        rhs_row=None,
        rhs_ordinal=1,
        provenance=SharedSingleMatrix(raw_matrix_index=0),
    )

    with pytest.raises(ValueError, match="comparison_baseline"):
        resolve_comparison_config(case, Path("virtual"), planned, virtual_settings())
