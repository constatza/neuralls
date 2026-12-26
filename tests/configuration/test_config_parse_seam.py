"""The parse and bind steps of config loading read and write no file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.loaders.dataset import parse_data_config, read_dataset_source
from neuralls.platform.config.models.dataset_source import (
    DatasetSourceError,
    DatasetSourceErrorReason,
    SweepMember,
    sweep_member_digest,
)
from neuralls.platform.config.sweep_expansion import SweepValueNotListed
from tests.comparison_support import (
    VIRTUAL_CASE_PATH,
    VIRTUAL_HOME,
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


def test_a_sweep_member_equals_its_hand_written_config(ctx: ConfigContext) -> None:
    specs = [_SWEEP_SPEC, {**_SWEEP_SPEC, "id_template": "ds-n{value}-x"}]

    assert [
        parse_data_config(
            read_dataset_source(SweepMember(SPEC_PATH, 20), {SPEC_PATH: spec}.__getitem__), ctx
        )
        for spec in specs
    ] == [
        parse_data_config(_hand_written_member(dataset_id, 20), ctx)
        for dataset_id in ("ds-20", "ds-n20-x")
    ]


def _spec_listing(samples: list[Any]) -> dict[str, Any]:
    strategy = {"name": "cg_errors", "samples": samples, "stop": 5}
    return {**_SWEEP_SPEC, "generation": {"seed": 1, "strategy": [strategy]}}


def test_a_sweep_value_the_spec_does_not_list_is_rejected(ctx: ConfigContext) -> None:
    """An int is not the listed float of the same value either."""
    raw: dict[str, Any] = {
        "dataset_sweeps": [
            {"label": "samples", "sweep": "datasets/ds.sweep.toml", "values": [1120]}
        ]
    }

    with pytest.raises(SweepValueNotListed) as error:
        parse_case_config(raw, ctx, {SPEC_PATH: _spec_listing([280.0, 1120.0])}.__getitem__)

    assert (error.value.value, error.value.field, error.value.listed) == (
        1120,
        "samples",
        (280.0, 1120.0),
    )


def test_a_malformed_sweep_spec_is_rejected() -> None:
    specs = [
        {key: value for key, value in _SWEEP_SPEC.items() if key != "id"},
        {**_SWEEP_SPEC, "id_template": "ds-fixed"},
        _spec_listing([True, False]),
    ]

    def raised(spec: dict[str, Any]) -> type[Exception]:
        with pytest.raises((ValueError, TypeError)) as error:
            read_dataset_source(SweepMember(SPEC_PATH, 10), {SPEC_PATH: spec}.__getitem__)
        return type(error.value)

    assert [raised(spec) for spec in specs] == [ValueError, ValueError, TypeError]


def test_listing_another_value_leaves_a_members_identity_unchanged() -> None:
    before = sweep_member_digest(_spec_listing([10, 20]), 20, SPEC_PATH)

    assert sweep_member_digest(_spec_listing([10, 20, 80]), 20, SPEC_PATH) == before


def test_a_dataset_entry_names_exactly_one_source(ctx: ConfigContext) -> None:
    entries = [
        {"path": "datasets/a.toml", "sweep": "datasets/ds.sweep.toml", "value": 10},
        {"path": "datasets/a.toml", "unit": "units/a.toml"},
        {"sweep": "datasets/ds.sweep.toml"},
        {"display_name": "nothing"},
    ]

    def reason(entry: dict[str, Any]) -> DatasetSourceErrorReason:
        with pytest.raises(DatasetSourceError) as error:
            parse_case_config({"datasets": [entry]}, ctx, {SPEC_PATH: _SWEEP_SPEC}.__getitem__)
        return error.value.reason

    assert [reason(entry) for entry in entries] == [
        DatasetSourceErrorReason.SEVERAL_FORMS,
        DatasetSourceErrorReason.SEVERAL_FORMS,
        DatasetSourceErrorReason.INCOMPLETE_SWEEP,
        DatasetSourceErrorReason.NO_SOURCE,
    ]
