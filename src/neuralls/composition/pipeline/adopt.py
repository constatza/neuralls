"""``neuralls pipeline adopt``: bring data generated before the pipeline into its first lock.

A machine that generated its families and datasets before DVC ran them holds the data but no
``dvc.lock`` entry and no ``timings/datasets/<id>.toml``, the dataset stage's cached out. Adopt
writes that timing from the files alone (the dataset's old ``manifest.json`` timing fields,
never an earlier identity) and names the ``family-*`` and ``dataset-*`` stages whose outs all
exist, for ``dvc commit -f`` to record their hashes without a rerun.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from neuralls.composition.pipeline.checkout_render import render_checkout
from neuralls.composition.pipeline.layout import UNITS_DIR, UnitKind, unit_kind_of
from neuralls.composition.pipeline.machine import checked_machine_vars
from neuralls.domain.pipeline.machine import MachineRoots
from neuralls.domain.pipeline.paths import RepoPath, RootedPath
from neuralls.domain.pipeline.stage import (
    CachedOut,
    PathDep,
    PipelineGraph,
    Stage,
    StageName,
    UncachedOut,
)
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_timing import (
    GenerationTiming,
    UnrecordedGeneration,
    manifest_generation_timing,
    read_dataset_timing,
    write_dataset_timing,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.device import ResourceUsage


@dataclass(frozen=True, slots=True)
class FamilyStage:
    """A ``family-*`` stage, as adopt reads it.

    Attributes:
        name: The stage.
        outs: Its data-root outs.
    """

    name: StageName
    outs: tuple[RootedPath, ...]


@dataclass(frozen=True, slots=True)
class DatasetStage:
    """A ``dataset-*`` stage, as adopt reads it.

    Attributes:
        name: The stage.
        outs: Its data-root outs, the manifest among them.
        manifest: The dataset's ``manifest.json``.
        timing: The generation timing it writes, relative to the checkout.
    """

    name: StageName
    outs: tuple[RootedPath, ...]
    manifest: RootedPath
    timing: RepoPath


type DataStage = FamilyStage | DatasetStage


@dataclass(frozen=True, slots=True)
class FamilyAdopted:
    """A family whose member directory exists.

    Attributes:
        stage: Its stage.
    """

    stage: StageName


@dataclass(frozen=True, slots=True)
class TimingWritten:
    """A dataset whose timing adopt wrote from its manifest.

    Attributes:
        stage: Its stage.
        file: The timing file, relative to the checkout.
        timing: What the file holds.
    """

    stage: StageName
    file: RepoPath
    timing: GenerationTiming


@dataclass(frozen=True, slots=True)
class TimingKept:
    """A dataset whose generation already kept a timing, which adopt leaves as it is.

    Attributes:
        stage: Its stage.
        file: The timing file, relative to the checkout.
    """

    stage: StageName
    file: RepoPath


@dataclass(frozen=True, slots=True)
class NotGenerated:
    """A stage some of whose outs do not exist: it is left for ``dvc repro`` to run.

    Attributes:
        stage: Its stage.
        missing: Each out that does not exist, as this machine spells it.
    """

    stage: StageName
    missing: tuple[Path, ...]


type StageAdoption = FamilyAdopted | TimingWritten | TimingKept | NotGenerated
"""What adopt did for one ``family-*`` or ``dataset-*`` stage."""


@dataclass(frozen=True, slots=True)
class Adoption:
    """What adopt did for every ``family-*`` and ``dataset-*`` stage, in render order.

    Attributes:
        stages: One entry per stage.
    """

    stages: tuple[StageAdoption, ...]

    def commit_targets(self) -> tuple[StageName, ...]:
        """The stages ``dvc commit -f`` records: every one whose outs all exist."""
        return tuple(
            adoption.stage for adoption in self.stages if not isinstance(adoption, NotGenerated)
        )


def _unit_kind(stage: Stage) -> UnitKind | None:
    """The kind of the unit ``stage`` runs, from its unit dep; ``None`` when it has none."""
    for dep in stage.deps:
        match dep:
            case PathDep(path=RepoPath(path=path) as unit) if path.is_relative_to(UNITS_DIR.path):
                return unit_kind_of(unit)
            case _:
                pass
    return None


def _data_stage(stage: Stage) -> DataStage | None:
    """``stage`` as a family or dataset stage; ``None`` for a compare or report stage."""
    rooted = tuple(out.path for out in stage.outs if isinstance(out, UncachedOut))
    match _unit_kind(stage):
        case UnitKind.FAMILY:
            return FamilyStage(stage.name, rooted)
        case UnitKind.DATASET:
            (manifest,) = (out for out in rooted if out.relative.name == DATASET_MANIFEST_FILENAME)
            (timing,) = (out.path for out in stage.outs if isinstance(out, CachedOut))
            return DatasetStage(stage.name, rooted, manifest, timing)
        case UnitKind.COMPARE | UnitKind.REPORT | None:
            return None
        case unreachable:
            assert_never(unreachable)


def data_stages(graph: PipelineGraph) -> tuple[DataStage, ...]:
    """The ``family-*`` and ``dataset-*`` stages of ``graph``, in graph order."""
    return tuple(
        data for data in (_data_stage(stage) for stage in graph.stages) if data is not None
    )


def _on_machine(path: RootedPath, roots: MachineRoots) -> Path:
    return Path(roots.spelling(path.root).text).joinpath(*path.relative.parts)


def _adopt_dataset(
    stage: DatasetStage, checkout: CheckoutRoot, roots: MachineRoots
) -> TimingWritten | TimingKept:
    timing_file = checkout.path.joinpath(*stage.timing.path.parts)
    if timing_file.exists():
        read_dataset_timing(timing_file)
        return TimingKept(stage.name, stage.timing)
    timing = manifest_generation_timing(_on_machine(stage.manifest, roots))
    write_dataset_timing(timing_file, timing)
    return TimingWritten(stage.name, stage.timing, timing)


def _adopt(stage: DataStage, checkout: CheckoutRoot, roots: MachineRoots) -> StageAdoption:
    missing = tuple(
        path for path in (_on_machine(out, roots) for out in stage.outs) if not path.exists()
    )
    if missing:
        return NotGenerated(stage.name, missing)
    match stage:
        case FamilyStage(name=name):
            return FamilyAdopted(name)
        case DatasetStage():
            return _adopt_dataset(stage, checkout, roots)
        case unreachable:
            assert_never(unreachable)


def adopt_stages(
    stages: tuple[DataStage, ...], checkout: CheckoutRoot, roots: MachineRoots
) -> Adoption:
    """Adopt each of ``stages`` whose outs all exist under ``roots``.

    A dataset that has no timing file gets one from its manifest: the duration and peak memory
    the manifest's old fields hold, else `UnrecordedGeneration`, never a zero. A timing file
    that exists is kept.

    Raises:
        InvalidManifestTimingError: A manifest holds a malformed timing.
        InvalidGenerationTimingError: A kept timing file is malformed.
    """
    return Adoption(tuple(_adopt(stage, checkout, roots) for stage in stages))


def adopt_checkout(checkout: CheckoutRoot, settings: NeurallsSettings) -> Adoption:
    """Render the checkout's pipeline and adopt its data stages on this machine.

    Raises:
        Every error of `checked_machine_vars`, `render_checkout` and `adopt_stages`.
    """
    roots = checked_machine_vars(checkout, settings).roots
    graph = render_checkout(SymbolicRoots.for_checkout(checkout.path)).graph
    return adopt_stages(data_stages(graph), checkout, roots)


def _timing_text(timing: GenerationTiming) -> str:
    match timing:
        case ResourceUsage(wall_time_seconds=seconds, peak_memory_bytes=peak):
            return f"{seconds:.1f} s, peak {peak} bytes"
        case UnrecordedGeneration(reason=reason):
            return f"unrecorded: {reason}"
        case unreachable:
            assert_never(unreachable)


def describe_adoption(adoption: StageAdoption) -> str:
    """One line: the stage and what adopt did for it."""
    match adoption:
        case FamilyAdopted(stage=stage):
            return f"{stage.value}: generated"
        case TimingKept(stage=stage, file=file):
            return f"{stage.value}: kept {file.render()}"
        case TimingWritten(stage=stage, file=file, timing=timing):
            return f"{stage.value}: wrote {file.render()} ({_timing_text(timing)})"
        case NotGenerated(stage=stage, missing=missing):
            return f"{stage.value}: not generated, missing {', '.join(map(str, missing))}"
        case unreachable:
            assert_never(unreachable)
