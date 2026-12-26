"""Render the pipeline from symbolically loaded configs, so every machine renders it alike.

Each operation plans its stages (`operations`); the render adds what every stage shares, the
command, the unit, the code and the runtime versions, checks each out against Windows' path
limit, and sorts the stages into the ``dvc.yaml`` files: one for the data stages every
experiment shares and one per experiment. It writes nothing: `workspace` does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from neuralls.composition.pipeline.code_closure import (
    SourceTree,
    code_closure,
    code_closure_document,
)
from neuralls.composition.pipeline.family_slices import require_consistent_family_slices
from neuralls.composition.pipeline.layout import (
    MACHINE_VARS_FILE,
    RUNTIME_VERSIONS_FILE,
    code_path,
)
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout
from neuralls.composition.pipeline.operations.contract import (
    MachineUse,
    Operation,
    StagePlan,
    code_entries,
)
from neuralls.composition.pipeline.operations.registry import (
    DATA_OPERATIONS,
    EXPERIMENT_OPERATIONS,
    KINDS,
)
from neuralls.composition.pipeline.runtime_versions import (
    RuntimeVersions,
    runtime_versions_document,
)
from neuralls.domain.pipeline.machine import MACHINE_KEY
from neuralls.domain.pipeline.path_budget import require_path_budget
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import (
    Dep,
    ParamsDep,
    PathDep,
    PipelineFile,
    PipelineGraph,
    Stage,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import DATA_FILE, experiment_file
from neuralls.platform.config.unit_file import TomlValue
from neuralls.shared.digest import Json

PRODUCTION_LAUNCHER: tuple[str, ...] = ("neuralls",)
"""The command every stage starts with: the console script, the same name on every machine."""
STAGE_COMMAND = "stage"


@dataclass(frozen=True, slots=True)
class RenderedStage:
    """One stage and the unit file it runs.

    Attributes:
        stage: The stage.
        unit: Its unit file.
        document: The unit file's TOML mapping.
    """

    stage: Stage
    unit: RepoPath
    document: Mapping[str, TomlValue]


@dataclass(frozen=True, slots=True)
class RenderedPipeline:
    """Every file the render writes.

    Attributes:
        files: Each ``dvc.yaml``: the data stages', then each experiment's, sorted by path.
        units: Each stage's unit document and each job's, by its path.
        code: Each operation's ``pipeline/code/<operation>.toml`` document by its path.
        runtime_versions: The ``pipeline/runtime-versions.toml`` document.
    """

    files: tuple[PipelineFile, ...]
    units: Mapping[RepoPath, Mapping[str, TomlValue]]
    code: Mapping[RepoPath, Mapping[str, Json]]
    runtime_versions: Mapping[str, Json]


class DuplicateExperimentError(ValueError):
    """Two case configs with one ``<case>/<config>``, which names every out of an experiment.

    Attributes:
        key: The repeated key.
    """

    def __init__(self, key: CaseConfigKey) -> None:
        super().__init__(f"Two case configs are named '{key}'; rename one of them.")
        self.key = key


class OrphanConfigError(ValueError):
    """Set, job, profile or dataset configs that no case names.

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


def _machine_deps(use: MachineUse) -> tuple[Dep, ...]:
    """The machine facts a timed stage reads as params: on another machine it reruns."""
    match use:
        case MachineUse.TIMED:
            return (ParamsDep(MACHINE_VARS_FILE, (MACHINE_KEY,)),)
        case MachineUse.FREE:
            return ()
        case unreachable:
            assert_never(unreachable)


def render_stage(operation: Operation, plan: StagePlan, launcher: Sequence[str]) -> RenderedStage:
    """``plan`` with the parts every stage shares.

    The runtime versions are a dep of every stage, since a numerics library upgrade can change
    the bytes it writes. A rerun that writes the same bytes changes no out hash, so nothing
    downstream reruns.

    Raises:
        PathBudgetError: An out's longest path would not fit Windows' path limit.
    """
    for planned in plan.outs:
        require_path_budget(plan.name, planned.out, planned.longest_file)
    stage = Stage(
        name=plan.name,
        cmd=(*launcher, STAGE_COMMAND, plan.unit.render()),
        deps=(
            PathDep(plan.unit),
            *(PathDep(path) for path in plan.inputs),
            PathDep(code_path(operation.name)),
            PathDep(RUNTIME_VERSIONS_FILE),
            *_machine_deps(operation.machine),
        ),
        outs=tuple(planned.out for planned in plan.outs),
    )
    return RenderedStage(stage, plan.unit, plan.document)


def _sorted_stages(
    operation: Operation, plans: Sequence[StagePlan], launcher: Sequence[str]
) -> list[RenderedStage]:
    rendered = (render_stage(operation, plan, launcher) for plan in plans)
    return sorted(rendered, key=lambda stage: stage.stage.name.value)


def _data_stages(checkout: LoadedCheckout, launcher: Sequence[str]) -> tuple[RenderedStage, ...]:
    return tuple(
        stage
        for operation in DATA_OPERATIONS
        for stage in _sorted_stages(operation, operation.plans(checkout), launcher)
    )


def _experiment_stages(
    case: LoadedCase, checkout: LoadedCheckout, launcher: Sequence[str]
) -> tuple[RenderedStage, ...]:
    return tuple(
        stage
        for operation in EXPERIMENT_OPERATIONS
        for stage in _sorted_stages(operation, operation.plans(case, checkout), launcher)
    )


def render_pipeline(
    cases: Sequence[LoadedCase],
    checkout: LoadedCheckout,
    sources: SourceTree,
    runtime: RuntimeVersions,
    launcher: Sequence[str],
) -> RenderedPipeline:
    """Render the data file and one file per experiment that has a stage.

    Args:
        cases: Every case config.
        checkout: The families, datasets and jobs the cases share, and the sentinel roots.
        sources: The package source the code deps are read from.
        runtime: The locked runtime package versions.
        launcher: The tokens every stage command starts with (`PRODUCTION_LAUNCHER`).

    Raises:
        DuplicateExperimentError: Two cases have one ``<case>/<config>``.
        FamilySliceError: A held-out family slice's ``samples`` or a ``first_n`` sweep over it
            disagrees with the family's held-out member count.
        DuplicateStageNameError: Two stages of one file sanitize to one name.
        PathBudgetError: An out's longest path would not fit Windows' path limit.
        StrayAbsolutePathError: A unit names a path under no data root and outside the
            checkout.
        Every error of an operation's ``plans``.
    """
    require_consistent_family_slices(checkout, cases)
    stages: dict[RepoPath, tuple[RenderedStage, ...]] = {
        DATA_FILE: _data_stages(checkout, launcher)
    }
    for case in sorted(cases, key=lambda case: str(case.key)):
        path = experiment_file(case.key)
        if path in stages:
            raise DuplicateExperimentError(case.key)
        stages[path] = _experiment_stages(case, checkout, launcher)
    return RenderedPipeline(
        files=tuple(
            PipelineFile(path, PipelineGraph(tuple(rendered.stage for rendered in file)))
            for path, file in stages.items()
            if file
        ),
        units={
            **{job.unit: job.document for job in checkout.jobs},
            **{rendered.unit: rendered.document for file in stages.values() for rendered in file},
        },
        code={
            code_path(name): code_closure_document(code_closure(sources, code_entries(operation)))
            for name, operation in KINDS.items()
        },
        runtime_versions=runtime_versions_document(runtime),
    )
