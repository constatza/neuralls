"""A case's compare units: one per method, refused when two methods share one result name."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.assignments import compare_units as compare_units_module
from neuralls.composition.assignments.compare_units import (
    DuplicateMethodNameError,
    compare_units,
)
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders import parse_case_config
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.units import AssignmentMethod, CompareMethod, PreconditionerMethod
from neuralls.shared.types import AssignmentId, PreconditionerName
from tests.comparison_support import (
    VIRTUAL_CASE_PATH,
    VIRTUAL_HOME,
    dataset_config_named_by_stem,
    virtual_settings,
)
from tests.presentation_support import pod_spec

POD = pod_spec(Path("virtual/processed/train"), 10)
JACOBI = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)


DECLARED_JACOBI: tuple[dict[str, object], ...] = ({"type": "jacobi"},)


def _case(
    *assignment_ids: str, declared: tuple[dict[str, object], ...] = DECLARED_JACOBI
) -> CaseConfig:
    """A case declaring ``declared`` and one POD-recipe assignment per id, all on one dataset."""
    raw: dict[str, object] = {
        "datasets": [{"path": "datasets/train.toml"}],
        "jobs": [{"id": "pod", "path": "jobs/pod.toml"}],
        "assignments": [
            {"id": assignment_id, "dataset": "train", "job": "pod"}
            for assignment_id in assignment_ids
        ],
        "comparison_baseline": {"preconditioners": list(declared)},
    }
    context = ConfigContext(
        config_path=VIRTUAL_CASE_PATH, settings=virtual_settings(), home_dir=VIRTUAL_HOME
    )
    return parse_case_config(raw, context, dataset_config_named_by_stem)


@pytest.fixture
def checkpoint_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip reading each assignment's job to refuse checkpoints; that check has its own tests."""
    monkeypatch.setattr(
        compare_units_module, "require_checkpoint_free_methods", lambda *_args: None
    )


def _generating(monkeypatch: pytest.MonkeyPatch, spec: PreconditionerConfig) -> None:
    """Stand in for loading an assignment's job: every assignment generates ``spec``."""
    monkeypatch.setattr(
        compare_units_module,
        "neural_specs_from_assignments",
        lambda *_args, **_kwargs: (spec,),
    )


@pytest.mark.usefixtures("checkpoint_free")
def test_every_method_is_one_unit_named_by_its_result_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _generating(monkeypatch, POD)

    units = compare_units(_case("pod-a"), Path("virtual/case"), virtual_settings())

    assert [unit.name for unit in units] == [PreconditionerName("jacobi"), POD.name]


@pytest.mark.parametrize(
    ("assignment_ids", "declared", "generated", "name", "methods"),
    [
        (
            ("pod-a", "pod-b"),
            DECLARED_JACOBI,
            POD,
            POD.name,
            (AssignmentMethod(AssignmentId("pod-a")), AssignmentMethod(AssignmentId("pod-b"))),
        ),
        (
            ("pod-a",),
            DECLARED_JACOBI,
            JACOBI,
            "jacobi",
            (
                PreconditionerMethod(PreconditionerName("jacobi")),
                AssignmentMethod(AssignmentId("pod-a")),
            ),
        ),
        (
            (),
            ({"type": "jacobi"}, {"type": "jacobi", "limit_iters": 10}),
            JACOBI,
            "jacobi",
            (
                PreconditionerMethod(PreconditionerName("jacobi")),
                PreconditionerMethod(PreconditionerName("jacobi")),
            ),
        ),
    ],
    ids=["two-assignments", "assignment-and-declared", "two-declared"],
)
@pytest.mark.usefixtures("checkpoint_free")
def test_two_methods_of_one_result_name_are_refused_naming_both(
    monkeypatch: pytest.MonkeyPatch,
    assignment_ids: tuple[str, ...],
    declared: tuple[dict[str, object], ...],
    generated: PreconditionerConfig,
    name: str,
    methods: tuple[CompareMethod, ...],
) -> None:
    _generating(monkeypatch, generated)

    with pytest.raises(DuplicateMethodNameError) as refused:
        compare_units(
            _case(*assignment_ids, declared=declared), Path("virtual/case"), virtual_settings()
        )

    assert (refused.value.name, refused.value.methods) == (PreconditionerName(name), methods)
