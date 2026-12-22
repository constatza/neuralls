"""Stage units: the case narrowed to one assignment, to one compare method, and to the report."""

from __future__ import annotations

import pytest

from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import parse_preconditioner_config
from neuralls.platform.config.units import (
    AssignmentMethod,
    PreconditionerMethod,
    UnknownCompareMethodError,
    narrow_to_assignment,
    narrow_to_method,
    report_unit,
)
from neuralls.shared.types import AssignmentId, PreconditionerName
from tests.configuration.conftest import CaseParser

JACOBI = {"type": "jacobi"}
NEURAL = {"type": "neural", "assignment": "neural-train", "architecture": "Graph Net"}
"""A declared preconditioner whose checkpoint ref claims the ``neural-train`` assignment."""

DATASETS = {
    name: {"path": f"datasets/{name}.toml"} for name in ("test", "family", "unrelated", "train")
}
JOBS = {
    "net": {
        "id": "net",
        "path": "jobs/net.toml",
        "architecture": "Graph Net",
    },
    "pod": {"id": "pod", "path": "jobs/pod.toml"},
    "unused": {"id": "unused", "path": "jobs/unused.toml"},
}
ASSIGNMENTS = {
    "neural-train": {
        "id": "neural-train",
        "dataset": "train",
        "job": "net",
        "display_name": "Graph net",
    },
    "pod-train": {"id": "pod-train", "dataset": "train", "job": "pod"},
}
SYSTEMS = {
    "comparisons": [
        {"id": "held-out", "matrix_dataset": "test", "rhs_source": {"kind": "gaussian"}}
    ],
    "comparison_sweeps": [
        {
            "matrix_dataset": "family",
            "rhs_source": {"kind": "gaussian"},
            "selector": {"kind": "first_n", "n": 2},
            "id_prefix": "family",
        }
    ],
}
SOLVER = {"rtol": 1.0e-4, "max_iterations": 50, "fit_device": "cpu", "timing": {"repeats": 1}}
REPORT = {
    "reference_preconditioner": "jacobi",
    "figure_style": {"label_rotation_deg": 30},
    "presentation": {"rendering": "plain"},
}

JACOBI_METHOD = PreconditionerMethod(PreconditionerName("jacobi"))
NEURAL_METHOD = PreconditionerMethod(PreconditionerName(parse_preconditioner_config(NEURAL).name))
POD_METHOD = AssignmentMethod(AssignmentId("pod-train"))


def case_payload(
    *,
    datasets: tuple[str, ...],
    jobs: tuple[str, ...],
    assignments: tuple[str, ...],
    preconditioners: list[dict[str, str]],
    systems: bool,
    solver_and_report: bool,
) -> dict[str, object]:
    """The raw case holding the named parts of the module's full case."""
    baseline: dict[str, object] = {"preconditioners": preconditioners}
    if solver_and_report:
        baseline |= SOLVER | REPORT
    return {
        "datasets": [DATASETS[name] for name in datasets],
        "jobs": [JOBS[name] for name in jobs],
        "assignments": [ASSIGNMENTS[name] for name in assignments],
        **(SYSTEMS if systems else {}),
        "comparison_baseline": baseline,
    }


def full_case(parse_case: CaseParser, preconditioners: list[dict[str, str]]) -> CaseConfig:
    """Every part of the module's case, with the given declared preconditioners."""
    return parse_case(
        case_payload(
            datasets=("train", "test", "family", "unrelated"),
            jobs=("net", "pod", "unused"),
            assignments=("neural-train", "pod-train"),
            preconditioners=preconditioners,
            systems=True,
            solver_and_report=True,
        )
    )


@pytest.fixture
def case(parse_case: CaseParser) -> CaseConfig:
    """Two declared preconditioners, one of them claiming an assignment, and a POD assignment."""
    return full_case(parse_case, [JACOBI, NEURAL])


def _compare_unit(
    datasets: tuple[str, ...],
    jobs: tuple[str, ...],
    assignments: tuple[str, ...],
    preconditioners: list[dict[str, str]],
) -> dict[str, object]:
    """A compare unit's raw case: the systems and solver settings, but no report settings."""
    payload = case_payload(
        datasets=datasets,
        jobs=jobs,
        assignments=assignments,
        preconditioners=preconditioners,
        systems=True,
        solver_and_report=False,
    )
    payload["comparison_baseline"] = {**SOLVER, "preconditioners": preconditioners}
    return payload


def test_a_compare_unit_holds_only_what_solving_with_its_method_reads(
    case: CaseConfig, parse_case: CaseParser
) -> None:
    methods = [JACOBI_METHOD, NEURAL_METHOD, POD_METHOD]

    assert [narrow_to_method(case, method) for method in methods] == [
        parse_case(_compare_unit(("test", "family"), (), (), [JACOBI])),
        parse_case(
            _compare_unit(("train", "test", "family"), ("net",), ("neural-train",), [NEURAL])
        ),
        parse_case(_compare_unit(("train", "test", "family"), ("pod",), ("pod-train",), [])),
    ]


def test_the_report_unit_holds_the_methods_their_datasets_the_report_settings_and_the_notation(
    case: CaseConfig, parse_case: CaseParser
) -> None:
    """The system datasets stay too: the report records their pinned splits."""
    expected = case_payload(
        datasets=("train", "test", "family"),
        jobs=("net", "pod"),
        assignments=("neural-train", "pod-train"),
        preconditioners=[JACOBI, NEURAL],
        systems=False,
        solver_and_report=False,
    )
    expected["comparison_baseline"] = {"preconditioners": [JACOBI, NEURAL], **REPORT}

    assert report_unit(case) == parse_case(expected)


def test_narrowing_to_no_method_of_the_case_names_the_available_ones(
    parse_case: CaseParser,
) -> None:
    """The available methods are the preconditioners, each name once, then the unclaimed assignments."""
    claimed = AssignmentMethod(AssignmentId("neural-train"))

    with pytest.raises(UnknownCompareMethodError) as raised:
        narrow_to_method(full_case(parse_case, [JACOBI, JACOBI, NEURAL]), claimed)

    assert (raised.value.method, raised.value.available) == (
        claimed,
        (JACOBI_METHOD, NEURAL_METHOD, POD_METHOD),
    )


def test_a_train_unit_holds_only_what_training_reads(
    case: CaseConfig, parse_case: CaseParser
) -> None:
    """The assignment's title, the job's architecture and the notation name the training runs;
    the job's and the dataset's titles, the systems and the solver and report settings do not
    reach training."""
    expected = {
        "datasets": [{"path": "datasets/train.toml"}],
        "jobs": [{"id": "net", "path": "jobs/net.toml", "architecture": "Graph Net"}],
        "assignments": [ASSIGNMENTS["neural-train"]],
        "comparison_baseline": {"presentation": REPORT["presentation"]},
    }

    assert narrow_to_assignment(case, AssignmentId("neural-train")) == parse_case(expected)
