"""Render the DVC pipeline from symbolically loaded configs: pure, so every machine renders it alike.

The shell loads every family and case config with sentinel roots (`SymbolicRoots`), so no path
names a machine's directories; this module turns them into the stage graph and the files the
graph reads: one unit per stage, one code file per stage kind and the runtime versions.

A path is mapped once, by `pipeline_path`: under a sentinel it becomes a `RootedPath`, in the
checkout a `RepoPath`, and anything else (a home directory, one machine's own directory) is a
render error, since another machine could not read it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.compare_inputs import CompareInputs
from neuralls.composition.assignments.compare_units import CompareUnit
from neuralls.composition.assignments.report_inputs import ReportInputs, ReportTarget
from neuralls.composition.assignments.train_inputs import TrainInputs
from neuralls.composition.assignments.train_units import TrainUnit
from neuralls.composition.pipeline import (
    compare_stage,
    dataset_stage,
    family_stage,
    report_stage,
    stage_start,
    train_stage,
)
from neuralls.composition.pipeline.code_closure import (
    ModuleName,
    SourceTree,
    code_closure,
    code_closure_document,
)
from neuralls.composition.pipeline.compare_stage import CompareTarget
from neuralls.composition.pipeline.inputs import dataset_inputs, source_dependency
from neuralls.composition.pipeline.layout import (
    FAMILIES_DIR,
    MACHINE_VARS_FILE,
    RUNTIME_VERSIONS_FILE,
    UnitKind,
    code_path,
    data_root,
    family_out,
    unit_path,
)
from neuralls.composition.pipeline.report_stage import report_unit_path
from neuralls.composition.pipeline.rules import require_hdf5
from neuralls.composition.pipeline.runtime_versions import (
    RuntimeVersions,
    runtime_versions_document,
)
from neuralls.composition.pipeline.train_stage import TrainTarget
from neuralls.domain.generation.batch_plan import ALL_SAMPLES
from neuralls.domain.generation.sample_ids import (
    FilePath,
    GlobPath,
    SourcePath,
    file_name,
    index_matched_files,
)
from neuralls.domain.pipeline.machine import MACHINE_KEY
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath, posix_below, repo_path
from neuralls.domain.pipeline.stage import (
    CachedOut,
    Dep,
    ParamsDep,
    PathDep,
    PipelineGraph,
    Stage,
    StageName,
    UncachedOut,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    FirstNSelector,
    FractionSelector,
)
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.settings import RootVariable
from neuralls.platform.config.unit_writer import (
    TomlValue,
    UnitLocation,
    case_unit_document,
    data_unit_document,
    family_unit_document,
    train_unit_document,
)
from neuralls.platform.storage.family_members import MemberRole, member_path
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.generation_timing import dataset_timing_location
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME
from neuralls.shared.digest import Json
from neuralls.shared.types import DatasetId

PRODUCTION_LAUNCHER: tuple[str, ...] = ("neuralls",)
"""The command every stage starts with: the console script, the same name on every machine."""
STAGE_COMMAND = "stage"
_FAMILY_PREFIX = "family"
_DATASET_PREFIX = "dataset"
_DATASET_OUT_FILES = (HDF5_FILENAME, SPLIT_FILENAME, DATASET_MANIFEST_FILENAME)
"""The files a dataset stage writes into its dataset directory, in out order."""


@dataclass(frozen=True, slots=True)
class LoadedFamily:
    """A family config loaded with sentinel roots.

    Attributes:
        path: The config file, relative to the checkout; its stem names the family.
        config: The config.
    """

    path: RepoPath
    config: FamilyConfigFile

    @property
    def name(self) -> str:
        """The family's name: its config file's stem."""
        return self.path.path.stem


@dataclass(frozen=True, slots=True)
class LoadedTrainUnit:
    """A train unit loaded with sentinel roots, with what its stage reads.

    Attributes:
        unit: The assignment and the case narrowed to it.
        inputs: What its stage reads besides the unit (`train_inputs`).
    """

    unit: TrainUnit
    inputs: TrainInputs


@dataclass(frozen=True, slots=True)
class LoadedCompareUnit:
    """A compare unit loaded with sentinel roots, with what its stage reads.

    Attributes:
        unit: The method's name and the case narrowed to it.
        inputs: What its stage reads besides the unit (`compare_inputs`).
    """

    unit: CompareUnit
    inputs: CompareInputs


@dataclass(frozen=True, slots=True)
class LoadedReport:
    """A report unit loaded with sentinel roots, with what its stage reads.

    Attributes:
        unit: The case narrowed to what the report reads (`report_unit`).
        inputs: What its stage reads besides the unit (`report_inputs`).
    """

    unit: CaseConfig
    inputs: ReportInputs


@dataclass(frozen=True, slots=True)
class LoadedComparison:
    """A case's compare units, one per method in method order, and its report unit."""

    compare: tuple[LoadedCompareUnit, ...]
    report: LoadedReport


@dataclass(frozen=True, slots=True)
class NoComparison:
    """A case that plans no system: it only trains, so it has no compare or report stage."""


type CaseComparison = LoadedComparison | NoComparison
"""What a case renders after its datasets: its compare and report stages, or none."""


@dataclass(frozen=True, slots=True)
class LoadedCase:
    """A case config's datasets, train, compare and report units, each loaded with sentinel roots.

    Attributes:
        path: The case config file, relative to the checkout:
            ``configs/cases/<case>/<config>.toml``.
        datasets: The dataset config of each ``[[datasets]]`` entry, sweep members included,
            in entry order.
        comparison: Its compare and report units, or none for a case that plans no system.
        train: Its train units, one per assignment dlkit trains, in case order; none for a
            case of POD recipes or no assignments.
        configs: The repository configs it names: each dataset config or sweep spec, each job
            and the dlkit profiles the job merges.
    """

    path: RepoPath
    datasets: tuple[DataConfigFile, ...]
    comparison: CaseComparison
    train: tuple[LoadedTrainUnit, ...]
    configs: tuple[RepoPath, ...]

    @property
    def target(self) -> ReportTarget:
        """The case directory's name and the config's stem, which name its stages and outs."""
        return ReportTarget(CaseConfigKey.of(self.path.path))


@dataclass(frozen=True, slots=True)
class RenderedPipeline:
    """The stage graph and every file it reads that the render writes.

    Attributes:
        graph: The stages: families, then datasets, then trained assignments, then compare
            methods, then reports, each sorted by name.
        units: Each stage's unit document by its path.
        code: Each stage kind's ``pipeline/code/<kind>.toml`` document by its path.
        runtime_versions: The ``pipeline/runtime-versions.toml`` document.
    """

    graph: PipelineGraph
    units: Mapping[RepoPath, Mapping[str, TomlValue]]
    code: Mapping[RepoPath, Mapping[str, Json]]
    runtime_versions: Mapping[str, Json]


class StrayPathError(ValueError):
    """A stage path under no data root and outside the checkout: only one machine has it.

    Attributes:
        stage: The stage naming it.
        path: The absolute path.
    """

    def __init__(self, stage: StageName, path: Path) -> None:
        super().__init__(
            f"Stage {stage.value!r} names '{path}', which is under no data root and outside "
            "the repository."
        )
        self.stage = stage
        self.path = path


class OutOutsideDataRootsError(ValueError):
    """A data out in the checkout: data outs live under a data root, never in git.

    Attributes:
        stage: The stage writing it.
        path: The out, relative to the checkout.
    """

    def __init__(self, stage: StageName, path: RepoPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} writes '{path.render()}' inside the repository; set it "
            "under a ${NEURALLS_*} data root."
        )
        self.stage = stage
        self.path = path


class UnlinkedGlobRootError(ValueError):
    """A dataset glob whose root is under no family out and no raw root.

    Such a glob reads files another stage may write without DVC knowing the two are linked.

    Attributes:
        stage: The dataset stage.
        root: The glob's literal root.
    """

    def __init__(self, stage: StageName, root: RepoPath | RootedPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} globs under '{root.render()}', which is under no family "
            f"output and not under ${{roots.{DataRoot.RAW.value}}}."
        )
        self.stage = stage
        self.root = root


class FamilyOutLayoutError(ValueError):
    """A family writing anywhere but ``${roots.raw}/families/<its config's stem>``.

    Attributes:
        stage: The family stage.
        out: Where its config writes.
        expected: Where a family of its name writes.
    """

    def __init__(self, stage: StageName, out: RootedPath, expected: RootedPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} writes '{out.render()}'; a family writes its members to "
            f"'{expected.render()}', named by its config file."
        )
        self.stage = stage
        self.out = out
        self.expected = expected


class FamilyNotRenderedError(ValueError):
    """A dataset source under the families directory that no family config writes.

    Its family config is missing (deleted, misplaced, or named otherwise), so no stage
    builds the files and DVC would not rerun the dataset when they change.

    Attributes:
        stage: The dataset stage.
        path: The source's file or glob root.
    """

    def __init__(self, stage: StageName, path: RootedPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} reads '{path.render()}', under "
            f"'{FAMILIES_DIR.render()}', but no family config under configs/families "
            "writes it."
        )
        self.stage = stage
        self.path = path


class FitDatasetNotRenderedError(ValueError):
    """A report charging a fit dataset's generation that no dataset stage writes.

    The fit dataset is in no case's datasets, so no stage writes its generation timing and
    DVC could neither order nor run the report.

    Attributes:
        stage: The report stage.
        path: The generation timing it reads.
    """

    def __init__(self, stage: StageName, path: RepoPath | RootedPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} reads the generation timing '{path.render()}' of a fit "
            "dataset that no dataset stage writes; list the dataset in a case's datasets."
        )
        self.stage = stage
        self.path = path


class ConflictingDatasetConfigError(ValueError):
    """One dataset id with two different configs in two cases.

    Attributes:
        dataset_id: The id.
        first_case: The case whose config was seen first.
        second_case: The case with the other config.
    """

    def __init__(self, dataset_id: DatasetId, first_case: RepoPath, second_case: RepoPath) -> None:
        super().__init__(
            f"Dataset '{dataset_id}' has one config in '{first_case.render()}' and another in "
            f"'{second_case.render()}'; one id names one dataset."
        )
        self.dataset_id = dataset_id
        self.first_case = first_case
        self.second_case = second_case


class FamilySliceReason(StrEnum):
    """How a dataset or sweep over a family's held-out members disagrees with the family."""

    SAMPLES_NOT_HELD_OUT_COUNT = "samples_not_held_out_count"
    FIRST_N_ABOVE_HELD_OUT_COUNT = "first_n_above_held_out_count"


class FamilySliceError(ValueError):
    """A held-out family slice whose declared size is not the family's held-out member count.

    A held-out dataset generates one row per member only when its ``samples`` equal the member
    count (generation allocates rows evenly over the matrices), and a ``first_n`` sweep over it
    can select at most that many matrices. Both are config facts, so the render refuses them
    before any family is generated.

    Attributes:
        reason: Which declaration disagrees.
        dataset: The held-out dataset.
        held_out: The family's members the dataset reads.
        declared: The dataset's total ``samples`` (-1 when a strategy leaves its count open),
            or the sweep's ``n``.
    """

    def __init__(
        self, reason: FamilySliceReason, dataset: DatasetId, *, held_out: int, declared: int
    ) -> None:
        self.reason = reason
        self.dataset = dataset
        self.held_out = held_out
        self.declared = declared
        super().__init__(
            f"Dataset '{dataset}' reads {held_out} family members, held-out ones among them, but "
            f"{_SLICE_DECLARATIONS[reason]} {declared}."
        )


_SLICE_DECLARATIONS: Mapping[FamilySliceReason, str] = {
    FamilySliceReason.SAMPLES_NOT_HELD_OUT_COUNT: "its strategies' samples add up to",
    FamilySliceReason.FIRST_N_ABOVE_HELD_OUT_COUNT: "a first_n sweep over it selects",
}


class OrphanConfigError(ValueError):
    """Job, profile or dataset configs that no case names.

    No stage reads such a file, so an edit to it changes nothing the pipeline runs: it is
    either dead or a case forgot to name it.

    Attributes:
        paths: The files, relative to the checkout, sorted.
    """

    def __init__(self, paths: tuple[RepoPath, ...]) -> None:
        self.paths = paths
        super().__init__(
            f"No case config names {[path.render() for path in paths]}; name each in a case "
            "or delete it."
        )


def require_no_orphan_configs(present: Iterable[RepoPath], cases: Sequence[LoadedCase]) -> None:
    """Refuse a config among ``present`` that none of ``cases`` names.

    Raises:
        OrphanConfigError: Naming every such file.
    """
    named = {path for case in cases for path in case.configs}
    orphans = tuple(sorted((path for path in present if path not in named), key=RepoPath.render))
    if orphans:
        raise OrphanConfigError(orphans)


def _runner_module(kind: UnitKind) -> ModuleName:
    """The module ``kind``'s runner lives in."""
    match kind:
        case UnitKind.FAMILY:
            return ModuleName(family_stage.__name__)
        case UnitKind.DATASET:
            return ModuleName(dataset_stage.__name__)
        case UnitKind.TRAIN:
            return ModuleName(train_stage.__name__)
        case UnitKind.COMPARE:
            return ModuleName(compare_stage.__name__)
        case UnitKind.REPORT:
            return ModuleName(report_stage.__name__)
        case unreachable:
            assert_never(unreachable)


def _entry_modules(kind: UnitKind) -> tuple[ModuleName, ...]:
    """The modules a stage of ``kind`` runs; their import closure is the kind's code dep.

    Its runner and the start every stage runs first (runtime version check, machine check,
    thread placement), so an edit to either reruns the stage.
    """
    return (_runner_module(kind), ModuleName(stage_start.__name__))


def pipeline_path(path: Path, roots: SymbolicRoots, stage: StageName) -> RepoPath | RootedPath:
    """How ``stage`` names the symbolically loaded absolute ``path`` in the pipeline.

    Raises:
        StrayPathError: ``path`` is under no sentinel and outside the checkout.
    """
    variable = roots.data_root_of(path)
    if variable is not None:
        return RootedPath(data_root(variable), posix_below(path, roots.sentinels[variable]))
    if path.is_relative_to(roots.repo_root):
        return repo_path(path, roots.repo_root)
    raise StrayPathError(stage, path)


def _rooted(path: Path, roots: SymbolicRoots, stage: StageName) -> RootedPath:
    """``path`` as a data out: under a data root."""
    match pipeline_path(path, roots, stage):
        case RootedPath() as rooted:
            return rooted
        case RepoPath() as repo:
            raise OutOutsideDataRootsError(stage, repo)
        case unreachable:
            assert_never(unreachable)


def _absolute(path: RepoPath, roots: SymbolicRoots) -> Path:
    return roots.repo_root.joinpath(*path.path.parts)


def _command(launcher: Sequence[str], unit: RepoPath) -> tuple[str, ...]:
    return (*launcher, STAGE_COMMAND, unit.render())


@dataclass(frozen=True, slots=True)
class _FamilyOut:
    """A family's output directory, as loaded and as the pipeline names it, and its member files."""

    loaded: Path
    out: RootedPath
    construction: tuple[Path, ...]
    held_out: tuple[Path, ...]

    @property
    def members(self) -> tuple[Path, ...]:
        """Every member file the family writes."""
        return (*self.construction, *self.held_out)


def _family_stage(
    family: LoadedFamily, roots: SymbolicRoots, launcher: Sequence[str]
) -> tuple[Stage, Mapping[str, TomlValue], _FamilyOut]:
    name = StageName.sanitize(f"{_FAMILY_PREFIX}-{family.name}")
    unit = unit_path(UnitKind.FAMILY, family.name)
    out = _rooted(family.config.output.dir, roots, name)
    if out != family_out(family.name):
        raise FamilyOutLayoutError(name, out, family_out(family.name))
    # The runtime versions are a dep of every data stage: a numerics library upgrade can
    # change the bytes it generates. A rerun that writes the same bytes changes no out
    # hash, so nothing downstream reruns.
    stage = Stage(
        name=name,
        cmd=_command(launcher, unit),
        deps=(
            PathDep(unit),
            PathDep(code_path(UnitKind.FAMILY)),
            PathDep(RUNTIME_VERSIONS_FILE),
        ),
        outs=(UncachedOut(out),),
    )
    document = family_unit_document(family.config, UnitLocation(_absolute(unit, roots), roots))
    loaded, members = family.config.output.dir, family.config.members
    return (
        stage,
        document,
        _FamilyOut(
            loaded,
            out,
            tuple(
                member_path(loaded, MemberRole.CONSTRUCTION, seed)
                for seed in members.construction_seeds
            ),
            tuple(
                member_path(loaded, MemberRole.HELD_OUT, seed) for seed in members.held_out_seeds
            ),
        ),
    )


def _input_dep(
    source: SourcePath,
    families: Sequence[_FamilyOut],
    roots: SymbolicRoots,
    stage: StageName,
) -> RepoPath | RootedPath:
    """The dep of one dataset source: the family out it lies in, else its own path.

    A source under a family's output depends on that output exactly, so DVC orders the
    family stage first; a source elsewhere under the families directory has no family
    stage, and a glob elsewhere must lie under the raw root.

    Raises:
        FamilyNotRenderedError: A source under the families directory but under no family out.
        UnlinkedGlobRootError: A glob root under no family out and not under the raw root.
    """
    dependency = source_dependency(source)
    for family in families:
        if dependency.is_relative_to(family.loaded):
            return family.out
    path = pipeline_path(dependency, roots, stage)
    match path:
        case RootedPath(root=FAMILIES_DIR.root, relative=relative) if relative.is_relative_to(
            FAMILIES_DIR.relative
        ):
            raise FamilyNotRenderedError(stage, path)
        case _:
            pass
    match source:
        case GlobPath():
            match path:
                case RootedPath(root=DataRoot.RAW):
                    return path
                case _:
                    raise UnlinkedGlobRootError(stage, path)
        case FilePath():
            return path
        case unreachable:
            assert_never(unreachable)


def _dataset_stage(
    config: DataConfigFile,
    families: Sequence[_FamilyOut],
    roots: SymbolicRoots,
    launcher: Sequence[str],
) -> tuple[Stage, Mapping[str, TomlValue], RepoPath]:
    """A dataset's stage, its unit document and the generation timing it writes."""
    require_hdf5(config)
    name = StageName.sanitize(f"{_DATASET_PREFIX}-{config.id}")
    unit = unit_path(UnitKind.DATASET, config.id)
    inputs = tuple(
        dict.fromkeys(
            _input_dep(source, families, roots, name) for source in dataset_inputs(config).sources
        )
    )
    data_dir = config.output.data_dir or roots.sentinels[RootVariable.PROCESSED_DIR]
    dataset_dir = _rooted(data_dir / config.id, roots, name)
    deps: tuple[Dep, ...] = (
        PathDep(unit),
        *(PathDep(path) for path in inputs),
        PathDep(code_path(UnitKind.DATASET)),
        PathDep(RUNTIME_VERSIONS_FILE),
    )
    timing = RepoPath(dataset_timing_location(DatasetId(config.id)))
    stage = Stage(
        name=name,
        cmd=_command(launcher, unit),
        deps=deps,
        outs=(
            *(
                UncachedOut(RootedPath(dataset_dir.root, dataset_dir.relative / file))
                for file in _DATASET_OUT_FILES
            ),
            CachedOut(timing),
        ),
    )
    document = data_unit_document(config, UnitLocation(_absolute(unit, roots), roots))
    return stage, document, timing


def _train_stage(
    case: ReportTarget,
    loaded: LoadedTrainUnit,
    roots: SymbolicRoots,
    launcher: Sequence[str],
) -> tuple[Stage, RepoPath, Mapping[str, TomlValue]]:
    """One assignment's train stage: its unit, everything it reads, its checkpoint and record.

    The fit record keeps the training's wall time, so the stage reads the machine facts as
    params like a compare stage: the same unit trained on another machine reruns.
    """
    target = TrainTarget(case.key, loaded.unit.assignment)
    name = target.stage
    deps: tuple[Dep, ...] = (
        PathDep(target.unit),
        *(PathDep(pipeline_path(path, roots, name)) for path in loaded.inputs.files),
        PathDep(code_path(UnitKind.TRAIN)),
        PathDep(RUNTIME_VERSIONS_FILE),
        ParamsDep(MACHINE_VARS_FILE, (MACHINE_KEY,)),
    )
    stage = Stage(
        name=name,
        cmd=_command(launcher, target.unit),
        deps=deps,
        outs=(UncachedOut(target.checkpoint), CachedOut(target.fit_record)),
    )
    document = train_unit_document(
        loaded.unit.case, UnitLocation(_absolute(target.unit, roots), roots)
    )
    return stage, target.unit, document


def _compare_stage(
    case: ReportTarget,
    loaded: LoadedCompareUnit,
    roots: SymbolicRoots,
    launcher: Sequence[str],
) -> tuple[Stage, RepoPath, Mapping[str, TomlValue]]:
    """One method's compare stage: its unit, everything it reads, its result directory.

    Timing depends on the machine, so the stage reads the machine facts as params: the same
    unit timed on another machine, or with another thread count, reruns.
    """
    target = CompareTarget(case.key, loaded.unit.name)
    name = case.compare_stage(target.method)
    inputs = loaded.inputs
    deps: tuple[Dep, ...] = (
        PathDep(target.unit),
        *(PathDep(pipeline_path(path, roots, name)) for path in inputs.files),
        PathDep(code_path(UnitKind.COMPARE)),
        PathDep(RUNTIME_VERSIONS_FILE),
        ParamsDep(MACHINE_VARS_FILE, (MACHINE_KEY,)),
    )
    stage = Stage(
        name=name,
        cmd=_command(launcher, target.unit),
        deps=deps,
        outs=(CachedOut(target.result),),
    )
    document = case_unit_document(
        loaded.unit.case, UnitLocation(_absolute(target.unit, roots), roots)
    )
    return stage, target.unit, document


def _report_stage(
    target: ReportTarget,
    loaded: LoadedReport,
    timings: frozenset[RepoPath],
    roots: SymbolicRoots,
    launcher: Sequence[str],
) -> tuple[Stage, Mapping[str, TomlValue]]:
    """A case config's report stage: its unit, everything it reads, its report directory.

    Its deps include every method's result directory, each a compare stage's out, so DVC runs
    the report after its compare stages, and each fit dataset's generation timing, a dataset
    stage's out among ``timings``. The report times nothing, so it reads no machine facts: it
    reruns only when a result, a dataset, a generation timing, the unit or the code changes.

    Raises:
        FitDatasetNotRenderedError: A fit dataset's timing is none of ``timings``.
    """
    name = target.report_stage()
    for timing in loaded.inputs.fit_timings.values():
        path = pipeline_path(timing, roots, name)
        if path not in timings:
            raise FitDatasetNotRenderedError(name, path)
    unit = report_unit_path(target)
    deps: tuple[Dep, ...] = (
        PathDep(unit),
        *(PathDep(pipeline_path(path, roots, name)) for path in loaded.inputs.files),
        PathDep(code_path(UnitKind.REPORT)),
        PathDep(RUNTIME_VERSIONS_FILE),
    )
    stage = Stage(
        name=name,
        cmd=_command(launcher, unit),
        deps=deps,
        outs=(CachedOut(target.report),),
    )
    document = case_unit_document(loaded.unit, UnitLocation(_absolute(unit, roots), roots))
    return stage, document


def _held_out_slice(config: DataConfigFile, families: Sequence[_FamilyOut]) -> int:
    """How many members ``config`` reads, 0 unless a held-out member is among them.

    The planned members its glob matches, numbered and filtered as generation does
    (`index_matched_files`). A creation or modification time orders files that do not exist
    yet, so any order stands in for it: it decides which member gets which id, not how many
    are read.

    Raises:
        ValueError: Generation would refuse the glob: two members share an id, or a listed id
            names none.
    """
    match dataset_inputs(config).matrices:
        case GlobPath(expression=expression) as glob:
            root = glob.root
        case FilePath():
            return 0
        case unreachable:
            assert_never(unreachable)
    held_out = {
        path
        for family in families
        if root.is_relative_to(family.loaded)
        for path in family.held_out
        if path.full_match(expression)
    }
    if not held_out:
        return 0
    members = [
        path for family in families for path in family.members if path.full_match(expression)
    ]
    source = config.source
    read = index_matched_files(
        expression,
        members,
        noun="matrix",
        sample_id_regex=source.sample_id_regex,
        order=None if source.enumerate_by is None else file_name,
        include_indices=source.include_indices,
        exclude_indices=source.exclude_indices,
    )
    return len(read) if held_out.intersection(read.values()) else 0


def _declared_samples(config: DataConfigFile) -> int:
    """The rows ``config`` asks for, or ``ALL_SAMPLES`` when a strategy leaves its count open."""
    samples = [strategy.samples for strategy in config.generation.strategy]
    return ALL_SAMPLES if ALL_SAMPLES in samples else sum(samples)


def _held_out_slices(
    datasets: Sequence[DataConfigFile], families: Sequence[_FamilyOut]
) -> dict[DatasetId, int]:
    """Each held-out family slice's member count, by dataset id.

    Raises:
        FamilySliceError: A slice's total ``samples`` is not its member count, or is open.
        ValueError: Every error of `_held_out_slice`.
    """
    slices: dict[DatasetId, int] = {}
    for config in datasets:
        members = _held_out_slice(config, families)
        if members == 0:
            continue
        dataset = DatasetId(config.id)
        samples = _declared_samples(config)
        if samples != members:
            raise FamilySliceError(
                FamilySliceReason.SAMPLES_NOT_HELD_OUT_COUNT,
                dataset,
                held_out=members,
                declared=samples,
            )
        slices[dataset] = members
    return slices


def _require_first_n_within_slices(
    units: Sequence[LoadedCompareUnit], slices: Mapping[DatasetId, int]
) -> None:
    """Refuse a ``first_n`` sweep over a held-out slice that selects more than its members.

    Raises:
        FamilySliceError: Such a sweep.
    """
    for loaded in units:
        for sweep in loaded.unit.case.comparison_sweeps:
            dataset = DatasetId(sweep.matrix_dataset)
            match sweep.selector:
                case FirstNSelector(n=n) if dataset in slices and n > slices[dataset]:
                    raise FamilySliceError(
                        FamilySliceReason.FIRST_N_ABOVE_HELD_OUT_COUNT,
                        dataset,
                        held_out=slices[dataset],
                        declared=n,
                    )
                case FirstNSelector() | FractionSelector():
                    pass
                case unreachable:
                    assert_never(unreachable)


def _datasets(cases: Sequence[LoadedCase]) -> tuple[DataConfigFile, ...]:
    """Every case's dataset configs, one per id, sorted by id.

    Raises:
        ConflictingDatasetConfigError: Two cases name one id with different configs.
    """
    seen: dict[str, tuple[DataConfigFile, RepoPath]] = {}
    for case in cases:
        for config in case.datasets:
            match seen.get(config.id):
                case None:
                    seen[config.id] = (config, case.path)
                case (first, first_case) if first != config:
                    raise ConflictingDatasetConfigError(DatasetId(config.id), first_case, case.path)
                case _:
                    pass
    return tuple(seen[dataset_id][0] for dataset_id in sorted(seen))


def render_pipeline(
    cases: Sequence[LoadedCase],
    families: Sequence[LoadedFamily],
    sources: SourceTree,
    runtime: RuntimeVersions,
    launcher: Sequence[str],
    roots: SymbolicRoots,
) -> RenderedPipeline:
    """Render the ``family-*``, ``dataset-*``, ``train-*``, ``compare-*`` and ``report-*`` stages.

    Args:
        cases: Every case config, its datasets, train and compare units loaded with ``roots``.
        families: Every family config, loaded with ``roots``.
        sources: The package source the code deps are read from.
        runtime: The locked runtime package versions.
        launcher: The tokens every stage command starts with (`PRODUCTION_LAUNCHER`).
        roots: The sentinel roots every config was loaded with.

    Returns:
        The graph, its units, the code documents of every kind and the runtime versions.

    Raises:
        ConflictingDatasetConfigError: One dataset id has two configs.
        NonHdf5DatasetError: A dataset is not stored as HDF5.
        FamilyOutLayoutError: A family writes elsewhere than its directory under the families
            directory.
        FamilyNotRenderedError: A dataset source is under the families directory but under no
            family out.
        UnlinkedGlobRootError: A dataset glob is under no family out and no raw root.
        FamilySliceError: A held-out family slice's ``samples`` or a ``first_n`` sweep over it
            disagrees with the family's held-out member count.
        FitDatasetNotRenderedError: A report charges a fit dataset no dataset stage writes.
        StrayPathError: A path is under no data root and outside the checkout.
        OutOutsideDataRootsError: A family or dataset writes inside the checkout.
        StrayAbsolutePathError: A unit names a path under no data root and outside the
            checkout.
        DuplicateStageNameError: Two stages sanitize to one name.
    """
    units: dict[RepoPath, Mapping[str, TomlValue]] = {}
    stages: list[Stage] = []
    family_outs: list[_FamilyOut] = []
    for family in sorted(families, key=lambda loaded: loaded.name):
        stage, document, out = _family_stage(family, roots, launcher)
        stages.append(stage)
        units[unit_path(UnitKind.FAMILY, family.name)] = document
        family_outs.append(out)
    timings: set[RepoPath] = set()
    datasets = _datasets(cases)
    slices = _held_out_slices(datasets, family_outs)
    for config in datasets:
        stage, document, timing = _dataset_stage(config, family_outs, roots, launcher)
        stages.append(stage)
        units[unit_path(UnitKind.DATASET, config.id)] = document
        timings.add(timing)
    train: list[tuple[Stage, RepoPath, Mapping[str, TomlValue]]] = []
    compare: list[tuple[Stage, RepoPath, Mapping[str, TomlValue]]] = []
    reports: list[tuple[Stage, RepoPath, Mapping[str, TomlValue]]] = []
    for case in cases:
        train.extend(_train_stage(case.target, loaded, roots, launcher) for loaded in case.train)
        match case.comparison:
            case LoadedComparison(compare=methods, report=report):
                _require_first_n_within_slices(methods, slices)
                compare.extend(
                    _compare_stage(case.target, loaded, roots, launcher) for loaded in methods
                )
                stage, document = _report_stage(
                    case.target, report, frozenset(timings), roots, launcher
                )
                reports.append((stage, report_unit_path(case.target), document))
            case NoComparison():
                pass
            case unreachable:
                assert_never(unreachable)
    for stage, unit, document in (
        *sorted(train, key=lambda rendered: rendered[0].name.value),
        *sorted(compare, key=lambda rendered: rendered[0].name.value),
        *sorted(reports, key=lambda rendered: rendered[0].name.value),
    ):
        stages.append(stage)
        units[unit] = document
    return RenderedPipeline(
        graph=PipelineGraph(tuple(stages)),
        units=units,
        code={
            code_path(kind): code_closure_document(code_closure(sources, _entry_modules(kind)))
            for kind in UnitKind
        },
        runtime_versions=runtime_versions_document(runtime),
    )
