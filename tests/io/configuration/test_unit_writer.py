"""A stage unit written as case TOML reads back to the same unit on every machine."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import tomli_w

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import ConfigUnderDataRootError, load_symbolic_case_config
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import RootVariable
from neuralls.platform.config.unit_writer import (
    StrayAbsolutePathError,
    UnitLocation,
    UnitOutsideRepositoryError,
    case_unit_document,
)
from neuralls.platform.config.units import compare_methods, narrow_to_method, report_unit

_CASE = """\
[[datasets]]
path = "../datasets/plain.toml"

[[dataset_sweeps]]
label = "samples"
sweep = "../datasets/gaussian-cg.sweep.toml"
values = [10]

[[jobs]]
id = "job"
path = "../jobs/job.toml"

[[assignments]]
id = "trained"
dataset = "plain"
job = "job"
checkpoint_path = "{checkpoint}"

[[comparisons]]
matrix_dataset = "plain"
rhs_source = {{ kind = "raw_lhs", path = "${{NEURALLS_RAW_DIR}}/rhs.txt", row_kind = "standard", scale = 1.0 }}

[comparison_baseline]
rtol = 1.0e-4
reference_preconditioner = "jacobi"
preconditioners = [
    {{ type = "jacobi" }},
    {{ type = "amg", coarsening = {{ method = "pod", dataset_dir = "${{NEURALLS_PROCESSED_DIR}}", rank = 4 }} }},
]

[comparison_baseline.presentation]
rendering = "plain"
"""

_UNIT_TO_CONFIGS = "../../../../configs"
"""From the unit directory `pipeline/units/cases/case` up to the repository's `configs`."""


@pytest.fixture
def unit_location(symbolic_repo: Path, symbolic_roots: SymbolicRoots) -> UnitLocation:
    """A unit file in another directory of the repository than the case."""
    return UnitLocation(
        symbolic_repo / "pipeline" / "units" / "cases" / "case" / "unit.toml", symbolic_roots
    )


@pytest.fixture
def load_case(
    write_symbolic_case: Callable[[str], Path], symbolic_roots: SymbolicRoots
) -> Callable[[str], CaseConfig]:
    """Load the module's case symbolically with the given assignment checkpoint path."""

    def load(checkpoint: str) -> CaseConfig:
        path = write_symbolic_case(_CASE.format(checkpoint=checkpoint))
        return load_symbolic_case_config(path, symbolic_roots)

    return load


def _written(unit: CaseConfig, location: UnitLocation) -> dict[str, Any]:
    """The unit's document as its TOML file holds it."""
    return tomllib.loads(tomli_w.dumps(case_unit_document(unit, location)))


@pytest.fixture
def case(load_case: Callable[[str], CaseConfig]) -> CaseConfig:
    """The module's case, its checkpoint under the processed-data root."""
    return load_case("${NEURALLS_PROCESSED_DIR}/runs/a.ckpt")


@pytest.mark.parametrize(
    "unit_of",
    [
        *(
            lambda case, index=index: narrow_to_method(case, compare_methods(case)[index])
            for index in range(3)
        ),
        report_unit,
    ],
    ids=["jacobi", "amg-pod", "assignment", "report"],
)
def test_a_written_unit_loads_back_equal(
    case: CaseConfig,
    unit_location: UnitLocation,
    symbolic_roots: SymbolicRoots,
    unit_of: Callable[[CaseConfig], CaseConfig],
) -> None:
    unit = unit_of(case)
    unit_location.path.parent.mkdir(parents=True)
    unit_location.path.write_text(
        tomli_w.dumps(case_unit_document(unit, unit_location)), encoding="utf-8"
    )

    assert load_symbolic_case_config(unit_location.path, symbolic_roots) == unit


def test_a_unit_names_roots_by_placeholder_and_repository_paths_relative_to_itself(
    case: CaseConfig, unit_location: UnitLocation
) -> None:
    document = _written(narrow_to_method(case, compare_methods(case)[1]), unit_location)

    assert (
        document["datasets"],
        document["comparisons"][0]["rhs_source"]["path"],
        document["comparison_baseline"]["preconditioners"][0]["coarsening"]["dataset_dir"],
    ) == (
        [{"path": f"{_UNIT_TO_CONFIGS}/datasets/plain.toml"}],
        "${NEURALLS_RAW_DIR}/rhs.txt",
        "${NEURALLS_PROCESSED_DIR}",
    )
    report = _written(report_unit(case), unit_location)
    assert (
        report["datasets"],
        report["jobs"][0]["path"],
        report["assignments"][0]["checkpoint_path"],
    ) == (
        [{"path": f"{_UNIT_TO_CONFIGS}/datasets/plain.toml"}],
        f"{_UNIT_TO_CONFIGS}/jobs/job.toml",
        "${NEURALLS_PROCESSED_DIR}/runs/a.ckpt",
    )


@pytest.mark.parametrize(
    ("checkpoint", "expected_path"),
    [
        ("~/a.ckpt", lambda roots, machine: roots.home / "a.ckpt"),
        ("{machine}/a.ckpt", lambda roots, machine: machine / "a.ckpt"),
    ],
    ids=["home", "machine-directory"],
)
def test_a_path_under_no_root_and_outside_the_repository_is_a_render_error(
    load_case: Callable[[str], CaseConfig],
    unit_location: UnitLocation,
    symbolic_roots: SymbolicRoots,
    tmp_path: Path,
    checkpoint: str,
    expected_path: Callable[[SymbolicRoots, Path], Path],
) -> None:
    machine = tmp_path / "machine"
    case = load_case(checkpoint.format(machine=machine.as_posix()))

    with pytest.raises(StrayAbsolutePathError) as error:
        case_unit_document(report_unit(case), unit_location)

    assert (error.value.path, error.value.field) == (
        expected_path(symbolic_roots, machine),
        "assignments[0].checkpoint_path",
    )


def test_a_unit_outside_the_repository_is_rejected(
    symbolic_roots: SymbolicRoots, tmp_path: Path
) -> None:
    with pytest.raises(UnitOutsideRepositoryError) as error:
        UnitLocation(tmp_path / "elsewhere" / "unit.toml", symbolic_roots)

    assert error.value.unit_path == tmp_path / "elsewhere" / "unit.toml"


@pytest.mark.parametrize(
    "dataset_entry",
    [
        'path = "${NEURALLS_PROCESSED_DIR}/configs/plain.toml"',
        'sweep = "${NEURALLS_PROCESSED_DIR}/configs/plain.toml"\nvalue = 10',
    ],
    ids=["dataset-config", "sweep-spec"],
)
def test_a_symbolic_load_rejects_a_config_under_a_data_root(
    write_symbolic_case: Callable[[str], Path],
    symbolic_roots: SymbolicRoots,
    dataset_entry: str,
) -> None:
    path = write_symbolic_case(f"[[datasets]]\n{dataset_entry}\n")

    with pytest.raises(ConfigUnderDataRootError) as error:
        load_symbolic_case_config(path, symbolic_roots)

    assert (error.value.path, error.value.variable) == (
        symbolic_roots.sentinels[RootVariable.PROCESSED_DIR] / "configs" / "plain.toml",
        RootVariable.PROCESSED_DIR,
    )
