"""A stage unit written as case TOML reads back to the same unit on every machine."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pytest
import tomli_w

from neuralls.domain.pipeline.operation import DATASET
from neuralls.platform.config.analysis_units import narrow_to_analysis
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders.symbolic import (
    load_symbolic_case_file,
    load_symbolic_data_config,
    load_symbolic_family_config,
)
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    SourceConfig,
    StrategyConfig,
)
from neuralls.platform.config.models.dataset_source import (
    DatasetFile,
    DatasetSource,
    DatasetUnit,
    SweepMember,
)
from neuralls.platform.config.models.experiments import CaseConfig, CompareSettings, ReportSettings
from neuralls.platform.config.models.preconditioner import NeuralPreconditionerConfig
from neuralls.platform.config.settings import RootVariable
from neuralls.platform.config.unit_file import SharedUnit, unit_document
from neuralls.platform.config.unit_writer import (
    CheckpointJobConfigError,
    StrayAbsolutePathError,
    TomlValue,
    UnitLocation,
    analysis_unit_document,
    cited_units,
    compare_unit_document,
    data_unit_document,
    family_unit_document,
    report_unit_document,
    train_unit_document,
)
from neuralls.platform.config.units import (
    compare_methods,
    narrow_to_assignment,
    narrow_to_method,
    report_unit,
)
from neuralls.shared.types import AnalysisId, AssignmentId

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

[[comparisons]]
matrix_dataset = "plain"
rhs_source = {{ kind = "raw_lhs", path = "{rhs_path}", row_kind = "standard", scale = 1.0 }}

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
    {{ type = "neural", architecture = "Graph Net", assignment = "graph_net" }},
    {{ type = "neural", architecture = "Other Net", assignment = "other_net" }},
]

[comparison_baseline.presentation]
rendering = "plain"
"""

_SCALING_CASE = """\
[[analyses]]
kind = "scaling"
id = "dofs"
points = [{ experiment = "ani-16k/default" }, { experiment = "ani-64k/default" }]

[[analyses]]
kind = "scaling"
id = "members"
points = [{ experiment = "ani-16k/default" }, { experiment = "ani-16k/members" }]

[comparison_baseline.presentation]
rendering = "plain"
"""

_UNIT_TO_DATA_UNITS = "../../../data/units"
"""From the unit's directory up to the units every experiment shares."""

_REPORT_BASELINE_KEYS = {
    *CompareSettings.model_fields,
    *ReportSettings.model_fields,
    "presentation",
}
"""Every key of the report unit's ``[comparison_baseline]``: a unit states each default it reads."""


def _unit_location(roots: SymbolicRoots) -> UnitLocation:
    """A unit file in another directory of the repository than the case."""
    return UnitLocation(
        roots.repo_root / "pipeline" / "experiments" / "toy" / "default" / "unit.toml", roots
    )


@pytest.fixture
def unit_location(symbolic_roots: SymbolicRoots) -> UnitLocation:
    """The unit file of `_unit_location` in `symbolic_roots`."""
    return _unit_location(symbolic_roots)


@pytest.fixture
def load_case(
    write_symbolic_case: Callable[[str], Path], symbolic_roots: SymbolicRoots
) -> Callable[[str], CaseConfig]:
    """Load the module's case symbolically with the given right-hand-side file path."""

    def load(rhs_path: str) -> CaseConfig:
        path = write_symbolic_case(_CASE.format(rhs_path=rhs_path))
        return load_symbolic_case_file(path, symbolic_roots).case

    return load


def _compare_unit(index: int) -> Callable[[CaseConfig], CaseConfig]:
    """The compare unit of the case's ``index``-th method."""
    return lambda case: narrow_to_method(case, compare_methods(case)[index])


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


def _citing_units(case: CaseConfig, roots: SymbolicRoots) -> CaseConfig:
    """``case`` with each dataset and job named by its data-level unit."""
    units = roots.repo_root / "pipeline" / "data" / "units"
    return case.model_copy(
        update={
            "datasets": [
                entry.model_copy(update={"source": DatasetUnit(units / f"dataset/{entry.id}.toml")})
                for entry in case.datasets
            ],
            "jobs": [
                entry.model_copy(update={"path": units / f"job/{entry.id}.toml"})
                for entry in case.jobs
            ],
        }
    )


def _write_dataset_units(case: CaseConfig, roots: SymbolicRoots) -> None:
    """The unit of each dataset of ``case``, as its generating stage reads it."""
    for entry in case.datasets:
        path = roots.repo_root / "pipeline" / "data" / "units" / "dataset" / f"{entry.id}.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        config = load_symbolic_data_config(entry.source, roots)
        document = data_unit_document(config, UnitLocation(path, roots))
        path.write_text(
            tomli_w.dumps(unit_document(DATASET, SharedUnit(), document)), encoding="utf-8"
        )


@pytest.mark.parametrize(
    ("unit_of", "document_of", "tables", "baseline_keys"),
    [
        pytest.param(
            _compare_unit(3),
            compare_unit_document,
            {"comparisons", "comparison_sweeps"},
            set(CompareSettings.model_fields),
            id="compare",
        ),
        pytest.param(
            report_unit,
            report_unit_document,
            {"comparisons", "comparison_sweeps"},
            _REPORT_BASELINE_KEYS,
            id="report",
        ),
        pytest.param(
            lambda case: narrow_to_assignment(case, AssignmentId("trained")),
            train_unit_document,
            set(),
            {"presentation"},
            id="train",
        ),
    ],
)
def test_a_written_unit_loads_back_citing_data_units_and_holds_only_what_its_stage_reads(
    write_symbolic_case: Callable[[str], Path],
    symbolic_repo: Path,
    unit_of: Callable[[CaseConfig], CaseConfig],
    document_of: Callable[[CaseConfig, UnitLocation], dict[str, Any]],
    tables: set[str],
    baseline_keys: set[str],
) -> None:
    """The dataset units' own header stays out of the dataset configs read through them."""
    case_path = write_symbolic_case(_CASE.format(rhs_path="${NEURALLS_RAW_DIR}/rhs.txt"))
    roots = SymbolicRoots.for_checkout(symbolic_repo)
    unit = unit_of(load_symbolic_case_file(case_path, roots).case)
    location = _unit_location(roots)
    _write_dataset_units(unit, roots)
    document = document_of(unit, location)
    location.path.parent.mkdir(parents=True)
    location.path.write_text(tomli_w.dumps(document), encoding="utf-8")

    loaded = load_symbolic_case_file(location.path, roots).case

    assert loaded == _citing_units(unit, roots)
    assert [load_symbolic_data_config(entry.source, roots) for entry in loaded.datasets] == [
        load_symbolic_data_config(entry.source, roots) for entry in unit.datasets
    ]
    assert document["datasets"][0]["unit"] == f"{_UNIT_TO_DATA_UNITS}/dataset/plain.toml"
    assert [leaf for leaf in _string_leaves(document) if _is_absolute(leaf)] == []
    assert (set(document), set(document["comparison_baseline"])) == (
        {"datasets", "jobs", "assignments", "comparison_baseline"} | tables,
        baseline_keys,
    )


def test_a_written_analysis_unit_loads_back_and_holds_only_its_analysis_and_the_notation(
    write_symbolic_case: Callable[[str], Path],
    symbolic_roots: SymbolicRoots,
    unit_location: UnitLocation,
) -> None:
    case = load_symbolic_case_file(write_symbolic_case(_SCALING_CASE), symbolic_roots)
    unit = narrow_to_analysis(case, AnalysisId("dofs"))
    document = analysis_unit_document(unit, unit_location)
    unit_location.path.parent.mkdir(parents=True)
    unit_location.path.write_text(tomli_w.dumps(document), encoding="utf-8")

    assert load_symbolic_case_file(unit_location.path, symbolic_roots) == unit
    assert document["analyses"] == [
        {
            "kind": "scaling",
            "id": "dofs",
            "points": [{"experiment": "ani-16k/default"}, {"experiment": "ani-64k/default"}],
        }
    ]
    assert (set(document), set(document["comparison_baseline"])) == (
        {"analyses", "comparison_baseline"},
        {"presentation"},
    )


def test_a_checkpoint_with_its_own_job_config_is_a_render_error(
    load_case: Callable[[str], CaseConfig], symbolic_repo: Path
) -> None:
    """Only a ``[[jobs]]`` entry has a unit a stage can depend on."""
    case = load_case("${NEURALLS_RAW_DIR}/rhs.txt")
    job = symbolic_repo / "configs" / "jobs" / "other.toml"
    method = NeuralPreconditionerConfig(assignment=AssignmentId("trained"), config_path=job)
    compare = case.compare.model_copy(update={"preconditioners": [method]})

    with pytest.raises(CheckpointJobConfigError) as refused:
        cited_units(case.model_copy(update={"compare": compare}))

    assert (refused.value.assignment, refused.value.config_path) == ("trained", job)


def test_a_path_under_no_root_and_outside_the_repository_is_a_render_error(
    load_case: Callable[[str], CaseConfig], unit_location: UnitLocation, tmp_path: Path
) -> None:
    machine = tmp_path / "machine"
    case = load_case(f"{machine.as_posix()}/rhs.txt")

    with pytest.raises(StrayAbsolutePathError) as error:
        compare_unit_document(_compare_unit(0)(case), unit_location)

    assert (error.value.path, error.value.field) == (
        machine / "rhs.txt",
        "comparisons[0].rhs_source.path",
    )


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


@pytest.fixture
def family_repo(symbolic_repo: Path) -> Path:
    """`symbolic_repo` plus `configs/families/fam.toml`."""
    (symbolic_repo / "configs" / "families").mkdir()
    (symbolic_repo / "configs" / "families" / "fam.toml").write_text(_FAMILY, encoding="utf-8")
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
            _dataset_unit(lambda datasets: SweepMember(datasets / "gaussian-cg.sweep.toml", 10)),
            ("generation", "strategy", 0),
            {"name": "cg_errors", "samples": 10, "stop": 5},
            id="sweep-member",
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
        roots.repo_root / "pipeline" / "data" / "units" / "dataset" / "unit.toml", roots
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
