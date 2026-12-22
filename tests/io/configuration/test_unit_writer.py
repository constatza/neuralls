"""A stage unit written as case TOML reads back to the same unit on every machine."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pytest
import tomli_w

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import (
    load_symbolic_case_config,
    load_symbolic_data_config,
    load_symbolic_family_config,
)
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    SourceConfig,
    StrategyConfig,
)
from neuralls.platform.config.models.dataset_source import DatasetFile, DatasetSource, SweepMember
from neuralls.platform.config.models.experiments import CaseConfig, CompareSettings, ReportSettings
from neuralls.platform.config.settings import RootVariable
from neuralls.platform.config.unit_writer import (
    StrayAbsolutePathError,
    TomlValue,
    UnitLocation,
    UnitOutsideRepositoryError,
    case_unit_document,
    data_unit_document,
    family_unit_document,
    train_unit_document,
)
from neuralls.platform.config.units import (
    compare_methods,
    narrow_to_assignment,
    narrow_to_method,
    report_unit,
)
from neuralls.shared.types import AssignmentId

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

[[comparison_sweeps]]
matrix_dataset = "sweep-ds-10"
rhs_source = {{ kind = "gaussian" }}
selector = {{ kind = "first_n", n = 2 }}
id_prefix = "family"

[comparison_baseline]
rtol = 1.0e-4
reference_preconditioner = "jacobi"
preconditioners = [
    {{ type = "jacobi" }},
    {{ type = "amg", coarsening = {{ method = "pod", dataset_dir = "${{NEURALLS_PROCESSED_DIR}}", rank = 4 }} }},
    {{ type = "neural", architecture = "Graph Net", config_path = "../jobs/job.toml", data_source = {{ path = "../datasets/plain.toml" }}, assignment = "graph_net" }},
    {{ type = "neural", architecture = "Other Net", assignment = "other_net" }},
]

[comparison_baseline.presentation]
rendering = "plain"
"""

_UNIT_TO_CONFIGS = "../../../../configs"
"""From the unit directory `pipeline/units/cases/case` up to the repository's `configs`."""

_BASELINE_KEYS = {*CompareSettings.model_fields, *ReportSettings.model_fields, "presentation"}
"""Every key of the report unit's ``[comparison_baseline]``: a unit states each default it reads."""
_COMPARE_BASELINE_KEYS = _BASELINE_KEYS - {"reference_preconditioner"}
"""A compare unit has no report reference, which TOML can only write by leaving it out."""

_PRECONDITIONERS = ("comparison_baseline", "preconditioners")


def _unit_location(roots: SymbolicRoots) -> UnitLocation:
    """A unit file in another directory of the repository than the case."""
    return UnitLocation(
        roots.repo_root / "pipeline" / "units" / "cases" / "case" / "unit.toml", roots
    )


@pytest.fixture
def unit_location(symbolic_roots: SymbolicRoots) -> UnitLocation:
    """The unit file of `_unit_location` in `symbolic_roots`."""
    return _unit_location(symbolic_roots)


@pytest.fixture
def load_case(
    write_symbolic_case: Callable[[str], Path], symbolic_roots: SymbolicRoots
) -> Callable[[str], CaseConfig]:
    """Load the module's case symbolically with the given assignment checkpoint path."""

    def load(checkpoint: str) -> CaseConfig:
        path = write_symbolic_case(_CASE.format(checkpoint=checkpoint))
        return load_symbolic_case_config(path, symbolic_roots)

    return load


def _compare_unit(index: int) -> Callable[[CaseConfig], CaseConfig]:
    """The compare unit of the case's ``index``-th method."""
    return lambda case: narrow_to_method(case, compare_methods(case)[index])


def _through_symlink(repo: Path, tmp_path: Path) -> Path:
    """A symlink to ``repo``, the path the checkout is reached by."""
    link = tmp_path / "link"
    link.symlink_to(repo, target_is_directory=True)
    return link


def _string_leaves(value: object) -> list[str]:
    """Every string leaf of a TOML document."""
    match value:
        case str():
            return [value]
        case dict():
            return [leaf for item in value.values() for leaf in _string_leaves(item)]
        case list():
            return [leaf for item in value for leaf in _string_leaves(item)]
        case _:
            return []


def _is_absolute(text: str) -> bool:
    """Whether ``text`` is an absolute path on any host."""
    return PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()


def _at(document: dict[str, Any], keys: tuple[str | int, ...]) -> object:
    """The value at ``keys`` in ``document``."""
    value: Any = document
    for key in keys:
        value = value[key]
    return value


@pytest.mark.parametrize(
    ("unit_of", "repo_entry", "keys", "expected", "baseline_keys"),
    [
        pytest.param(
            _compare_unit(0),
            lambda repo, tmp_path: repo,
            ("datasets", 1),
            {"sweep": f"{_UNIT_TO_CONFIGS}/datasets/gaussian-cg.sweep.toml", "value": 10},
            _COMPARE_BASELINE_KEYS,
            id="jacobi",
        ),
        pytest.param(
            _compare_unit(1),
            lambda repo, tmp_path: repo,
            ("datasets", 0),
            {"path": f"{_UNIT_TO_CONFIGS}/datasets/plain.toml"},
            _COMPARE_BASELINE_KEYS,
            id="amg-pod",
        ),
        pytest.param(
            _compare_unit(2),
            lambda repo, tmp_path: repo,
            (*_PRECONDITIONERS, 0, "data_source"),
            {"path": f"{_UNIT_TO_CONFIGS}/datasets/plain.toml"},
            _COMPARE_BASELINE_KEYS,
            id="neural-with-data-source",
        ),
        pytest.param(
            _compare_unit(3),
            lambda repo, tmp_path: repo,
            ("comparison_sweeps", 0, "matrix_dataset"),
            "sweep-ds-10",
            _COMPARE_BASELINE_KEYS,
            id="neural-without-data-source",
        ),
        pytest.param(
            _compare_unit(4),
            lambda repo, tmp_path: repo,
            ("jobs", 0, "path"),
            f"{_UNIT_TO_CONFIGS}/jobs/job.toml",
            _COMPARE_BASELINE_KEYS,
            id="assignment",
        ),
        pytest.param(
            report_unit,
            lambda repo, tmp_path: repo,
            (*_PRECONDITIONERS, 2, "config_path"),
            f"{_UNIT_TO_CONFIGS}/jobs/job.toml",
            _BASELINE_KEYS,
            id="report",
        ),
        pytest.param(
            report_unit,
            _through_symlink,
            ("datasets", 0),
            {"path": f"{_UNIT_TO_CONFIGS}/datasets/plain.toml"},
            _BASELINE_KEYS,
            id="report-of-a-checkout-reached-through-a-symlink",
            marks=pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges"),
        ),
    ],
)
def test_a_written_unit_loads_back_equal_and_names_no_absolute_path(
    write_symbolic_case: Callable[[str], Path],
    symbolic_repo: Path,
    tmp_path: Path,
    unit_of: Callable[[CaseConfig], CaseConfig],
    repo_entry: Callable[[Path, Path], Path],
    keys: tuple[str | int, ...],
    expected: object,
    baseline_keys: set[str],
) -> None:
    case_path = write_symbolic_case(
        _CASE.format(checkpoint="${NEURALLS_PROCESSED_DIR}/runs/a.ckpt")
    )
    entry = repo_entry(symbolic_repo, tmp_path)
    roots = SymbolicRoots.for_checkout(entry)
    unit = unit_of(load_symbolic_case_config(entry / case_path.relative_to(symbolic_repo), roots))
    location = _unit_location(roots)
    document = case_unit_document(unit, location)
    location.path.parent.mkdir(parents=True)
    location.path.write_text(tomli_w.dumps(document), encoding="utf-8")

    assert load_symbolic_case_config(location.path, roots) == unit
    assert [leaf for leaf in _string_leaves(document) if _is_absolute(leaf)] == []
    assert _at(document, keys) == expected
    assert set(document["comparison_baseline"]) == baseline_keys


def test_a_written_train_unit_loads_back_equal_and_holds_only_what_training_reads(
    load_case: Callable[[str], CaseConfig], unit_location: UnitLocation
) -> None:
    """The systems and the compare and report settings are left out; they load as defaults."""
    case = load_case("${NEURALLS_PROCESSED_DIR}/runs/a.ckpt")
    unit = narrow_to_assignment(case, AssignmentId("trained"))
    document = train_unit_document(unit, unit_location)
    unit_location.path.parent.mkdir(parents=True)
    unit_location.path.write_text(tomli_w.dumps(document), encoding="utf-8")

    assert load_symbolic_case_config(unit_location.path, unit_location.roots) == unit
    assert (set(document), set(document["comparison_baseline"])) == (
        {"datasets", "jobs", "assignments", "comparison_baseline"},
        {"presentation"},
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


_FAMILY = """\
[family]
kind = "rotated_anisotropy"
side = 9
eps = 1e-3
angle_deg = [20.0, 40.0]

[members]
construction_seeds = [0, 1]
held_out_seeds = [100]

[output]
dir = "${NEURALLS_RAW_DIR}/families/fam"
"""

_FAMILY_DATASET = """\
id = "fam-eval"

[source]
matrix_path = "${NEURALLS_RAW_DIR}/families/fam/held-out/*.npz"
parameters_paths = ["../params/*/theta.txt"]

[[generation.strategy]]
name = "neutral_ones"
samples = 4
"""

_UNIT_TO_REPO_CONFIGS = "../../../configs"
"""From the unit directory `pipeline/units/datasets` up to the repository's `configs`."""


@pytest.fixture
def family_repo(symbolic_repo: Path) -> Path:
    """`symbolic_repo` plus `configs/families/fam.toml` and a dataset reading its members."""
    (symbolic_repo / "configs" / "families").mkdir()
    (symbolic_repo / "configs" / "families" / "fam.toml").write_text(_FAMILY, encoding="utf-8")
    (symbolic_repo / "configs" / "datasets" / "fam-eval.toml").write_text(
        _FAMILY_DATASET, encoding="utf-8"
    )
    return symbolic_repo


type WrittenUnit = tuple[object, dict[str, TomlValue], Callable[[], object]]
"""A loaded config, its unit document, and the load of the written unit file."""
type UnitWriter = Callable[[Path, SymbolicRoots, UnitLocation], WrittenUnit]
"""Loads a config of the repository and writes its unit at the location."""


def _dataset_unit(source: Callable[[Path], DatasetSource]) -> UnitWriter:
    """Load the dataset config ``source`` names in the repository and write its unit."""

    def unit(repo: Path, roots: SymbolicRoots, location: UnitLocation) -> WrittenUnit:
        config = load_symbolic_data_config(source(repo / "configs" / "datasets"), roots)
        return (
            config,
            data_unit_document(config, location),
            lambda: load_symbolic_data_config(DatasetFile(location.path), roots),
        )

    return unit


def _family_unit(repo: Path, roots: SymbolicRoots, location: UnitLocation) -> WrittenUnit:
    """Load the repository's family config and write its unit."""
    config = load_symbolic_family_config(repo / "configs" / "families" / "fam.toml", roots)
    return (
        config,
        family_unit_document(config, location),
        lambda: load_symbolic_family_config(location.path, roots),
    )


@pytest.mark.parametrize(
    ("write_unit", "keys", "expected"),
    [
        pytest.param(
            _dataset_unit(lambda datasets: DatasetFile(datasets / "plain.toml")),
            ("source", "matrix_path"),
            "${NEURALLS_RAW_DIR}/matrix.mtx",
            id="dataset-file",
        ),
        pytest.param(
            _dataset_unit(lambda datasets: SweepMember(datasets / "gaussian-cg.sweep.toml", 10)),
            ("generation", "strategy", 0),
            {"name": "cg_errors", "samples": 10, "stop": 5},
            id="sweep-member",
        ),
        pytest.param(
            _dataset_unit(lambda datasets: DatasetFile(datasets / "fam-eval.toml")),
            ("source",),
            {
                "matrix_path": "${NEURALLS_RAW_DIR}/families/fam/held-out/*.npz",
                "parameters_paths": [f"{_UNIT_TO_REPO_CONFIGS}/params/*/theta.txt"],
                "exclude_indices": [],
            },
            id="dataset-globs",
        ),
        pytest.param(
            _family_unit,
            ("output",),
            {"dir": "${NEURALLS_RAW_DIR}/families/fam"},
            id="family",
        ),
    ],
)
def test_a_written_dataset_or_family_unit_loads_back_equal(
    family_repo: Path,
    write_unit: UnitWriter,
    keys: tuple[str | int, ...],
    expected: object,
) -> None:
    roots = SymbolicRoots.for_checkout(family_repo)
    location = UnitLocation(
        roots.repo_root / "pipeline" / "units" / "datasets" / "unit.toml", roots
    )
    config, document, load_back = write_unit(roots.repo_root, roots, location)
    location.path.parent.mkdir(parents=True)
    location.path.write_text(tomli_w.dumps(document), encoding="utf-8")

    assert load_back() == config
    assert [leaf for leaf in _string_leaves(document) if _is_absolute(leaf)] == []
    assert _at(document, keys) == expected


def test_only_a_marked_text_field_is_written_as_a_path(
    symbolic_roots: SymbolicRoots, unit_location: UnitLocation
) -> None:
    raw = symbolic_roots.sentinels[RootVariable.RAW_DIR]
    config = DataConfigFile(
        id="ds",
        source=SourceConfig(matrix_path=str(raw / "a.mtx")),
        generation=GenerationConfig(
            strategy=[
                StrategyConfig.model_validate(
                    {
                        "name": "scaled_solutions",
                        "samples": 1,
                        "solutions_glob": str(raw / "sols" / "*.npy"),
                        "note": "/text/that/only/looks/like/a/path",
                    }
                )
            ]
        ),
    )

    strategy = _at(data_unit_document(config, unit_location), ("generation", "strategy", 0))

    assert strategy == {
        "name": "scaled_solutions",
        "samples": 1,
        "solutions_glob": "${NEURALLS_RAW_DIR}/sols/*.npy",
        "note": "/text/that/only/looks/like/a/path",
    }
