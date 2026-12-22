"""``neuralls pipeline adopt``: bring data generated before the pipeline into its first lock.

A machine that generated its families and datasets before DVC ran them holds the data but no
``dvc.lock`` entry and no ``timings/datasets/<id>.toml``, the dataset stage's cached out. Adopt
writes that timing from the files alone (the dataset's old ``manifest.json`` timing fields,
never an earlier identity) and names the ``family-*``, ``dataset-*`` and ``train-*`` stages
whose outs all exist, for ``dvc commit -f`` to record their hashes without a rerun. A family
counts as generated only when every member file its config writes exists and its directory
holds no other file, the check ``neuralls generate-family`` runs before it writes.

A trained model is adopted only with both its checkpoint and its fit record in place, the
record read back whole. Adopt writes no fit record: the wall time, split and features it keeps
are known only to the training that wrote the checkpoint, so a checkpoint without one is left
for ``dvc repro`` to train again.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import assert_never

from neuralls.composition.generation.family_generation import family_member_files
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
from neuralls.platform.config.loaders import load_family_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_timing import (
    GenerationTiming,
    UnrecordedGeneration,
    manifest_generation_timing,
    read_dataset_timing,
    write_dataset_timing,
)
from neuralls.platform.storage.trained_model import read_fit_record
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.device import ResourceUsage
from neuralls.shared.errors import ReasonedError


@dataclass(frozen=True, slots=True)
class FamilyStage:
    """A ``family-*`` stage, as adopt reads it.

    Attributes:
        name: The stage.
        outs: Its data-root outs.
        unit: The family unit it runs, relative to the checkout.
    """

    name: StageName
    outs: tuple[RootedPath, ...]
    unit: RepoPath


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


@dataclass(frozen=True, slots=True)
class TrainStage:
    """A ``train-*`` stage, as adopt reads it.

    Attributes:
        name: The stage.
        checkpoint: The trained checkpoint, under the output data root.
        fit_record: The fit record, relative to the checkout.
    """

    name: StageName
    checkpoint: RootedPath
    fit_record: RepoPath

    @property
    def outs(self) -> tuple[RootedPath, ...]:
        """Its data-root outs: the checkpoint."""
        return (self.checkpoint,)


type AdoptableStage = FamilyStage | DatasetStage | TrainStage


@dataclass(frozen=True, slots=True)
class FamilyAdopted:
    """A family every member file of which exists, and nothing else under its directory.

    Attributes:
        stage: Its stage.
    """

    stage: StageName


@dataclass(frozen=True, slots=True)
class ModelAdopted:
    """A trained model whose checkpoint and fit record both exist, the record valid.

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
    """A stage some of whose outs (or family members) do not exist: left for ``dvc repro``.

    Attributes:
        stage: Its stage.
        missing: Each out or member file that does not exist, as this machine spells it.
    """

    stage: StageName
    missing: tuple[Path, ...]


type StageAdoption = FamilyAdopted | TimingWritten | TimingKept | ModelAdopted | NotGenerated
"""What adopt did for one ``family-*``, ``dataset-*`` or ``train-*`` stage."""


@dataclass(frozen=True, slots=True)
class Adoption:
    """What adopt did for every ``family-*``, ``dataset-*`` and ``train-*`` stage, in render order.

    Attributes:
        stages: One entry per stage.
    """

    stages: tuple[StageAdoption, ...]

    def commit_targets(self) -> tuple[StageName, ...]:
        """The stages ``dvc commit -f`` records: every one whose outs all exist."""
        return tuple(
            adoption.stage for adoption in self.stages if not isinstance(adoption, NotGenerated)
        )


class DataStageShapeReason(StrEnum):
    """What a rendered ``family-*``, ``dataset-*`` or ``train-*`` stage lacks that adopt reads."""

    NO_UNIT = "no_unit"
    """The stage has no ``pipeline/units/`` dep."""
    MANIFEST_COUNT = "manifest_count"
    """A dataset stage has not exactly one ``manifest.json`` out."""
    TIMING_COUNT = "timing_count"
    """A dataset stage has not exactly one cached out, its generation timing."""
    CHECKPOINT_COUNT = "checkpoint_count"
    """A train stage has not exactly one data-root out, its checkpoint."""
    FIT_RECORD_COUNT = "fit_record_count"
    """A train stage has not exactly one cached out, its fit record."""


class DataStageShapeError(ReasonedError[DataStageShapeReason], ValueError):
    """A rendered data stage that is not the shape the render gives it.

    Attributes:
        stage: The stage.
    """

    def __init__(self, reason: DataStageShapeReason, stage: StageName) -> None:
        super().__init__(reason, f"stage {stage.value!r} is malformed for adopt: {reason.value}")
        self.stage = stage

    def _constructor_args(self) -> tuple[object, ...]:
        return (self.reason, self.stage)


def _unit(stage: Stage) -> RepoPath | None:
    """The unit ``stage`` runs, from its unit dep; ``None`` when it has none."""
    for dep in stage.deps:
        match dep:
            case PathDep(path=RepoPath(path=path) as unit) if path.is_relative_to(UNITS_DIR.path):
                return unit
            case _:
                pass
    return None


def _only[T](items: tuple[T, ...], reason: DataStageShapeReason, stage: StageName) -> T:
    match items:
        case (item,):
            return item
        case _:
            raise DataStageShapeError(reason, stage)


def _adoptable_stage(stage: Stage) -> AdoptableStage | None:
    """``stage`` as a family, dataset or train stage; ``None`` for a compare or report stage.

    Raises:
        DataStageShapeError: A dataset stage without one manifest and one timing out, or a
            train stage without one checkpoint and one fit record out.
    """
    rooted = tuple(out.path for out in stage.outs if isinstance(out, UncachedOut))
    cached = tuple(out.path for out in stage.outs if isinstance(out, CachedOut))
    unit = _unit(stage)
    if unit is None:
        return None
    match unit_kind_of(unit):
        case UnitKind.FAMILY:
            return FamilyStage(stage.name, rooted, unit)
        case UnitKind.DATASET:
            manifests = tuple(o for o in rooted if o.relative.name == DATASET_MANIFEST_FILENAME)
            return DatasetStage(
                stage.name,
                rooted,
                _only(manifests, DataStageShapeReason.MANIFEST_COUNT, stage.name),
                _only(cached, DataStageShapeReason.TIMING_COUNT, stage.name),
            )
        case UnitKind.TRAIN:
            return TrainStage(
                stage.name,
                _only(rooted, DataStageShapeReason.CHECKPOINT_COUNT, stage.name),
                _only(cached, DataStageShapeReason.FIT_RECORD_COUNT, stage.name),
            )
        case UnitKind.COMPARE | UnitKind.REPORT:
            return None
        case unreachable:
            assert_never(unreachable)


def adoptable_stages(graph: PipelineGraph) -> tuple[AdoptableStage, ...]:
    """The ``family-*``, ``dataset-*`` and ``train-*`` stages of ``graph``, in graph order."""
    return tuple(
        adoptable
        for adoptable in (_adoptable_stage(stage) for stage in graph.stages)
        if adoptable is not None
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


def _adopt_family(
    stage: FamilyStage, checkout: CheckoutRoot, settings: NeurallsSettings
) -> FamilyAdopted | NotGenerated:
    config = load_family_config(checkout.path.joinpath(*stage.unit.path.parts), settings)
    missing = tuple(path for path in family_member_files(config) if not path.exists())
    return NotGenerated(stage.name, missing) if missing else FamilyAdopted(stage.name)


def _adopt_model(stage: TrainStage, checkout: CheckoutRoot) -> ModelAdopted | NotGenerated:
    record = checkout.path.joinpath(*stage.fit_record.path.parts)
    if not record.exists():
        return NotGenerated(stage.name, (record,))
    read_fit_record(record)
    return ModelAdopted(stage.name)


def _adopt(
    stage: AdoptableStage,
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
) -> StageAdoption:
    missing = tuple(
        path for path in (_on_machine(out, roots) for out in stage.outs) if not path.exists()
    )
    if missing:
        return NotGenerated(stage.name, missing)
    match stage:
        case FamilyStage():
            return _adopt_family(stage, checkout, settings)
        case DatasetStage():
            return _adopt_dataset(stage, checkout, roots)
        case TrainStage():
            return _adopt_model(stage, checkout)
        case unreachable:
            assert_never(unreachable)


def adopt_stages(
    stages: tuple[AdoptableStage, ...],
    checkout: CheckoutRoot,
    roots: MachineRoots,
    settings: NeurallsSettings,
) -> Adoption:
    """Adopt each of ``stages`` whose outs all exist under ``roots``.

    A family is adopted when every member file its unit (loaded with ``settings``) writes
    exists. A dataset that has no timing file gets one from its manifest: the duration and
    peak memory the manifest's old fields hold, else `UnrecordedGeneration`, never a zero. A
    timing file that exists is kept. A trained model is adopted when its fit record exists
    and reads back.

    Raises:
        StaleFamilyMembersError: A family's directory holds a file none of its members is.
        InvalidManifestTimingError: A manifest holds a malformed timing.
        InvalidGenerationTimingError: A kept timing file is malformed.
        InvalidFitRecordError: A trained model's fit record is malformed.
    """
    return Adoption(tuple(_adopt(stage, checkout, roots, settings) for stage in stages))


def adopt_checkout(checkout: CheckoutRoot, settings: NeurallsSettings) -> Adoption:
    """Render the checkout's pipeline and adopt its data and train stages on this machine.

    Raises:
        DataStageShapeError: A rendered data stage lacks what adopt reads.
        Every error of `checked_machine_vars`, `render_checkout` and `adopt_stages`.
    """
    roots = checked_machine_vars(checkout, settings).roots
    graph = render_checkout(SymbolicRoots.for_checkout(checkout.path)).graph
    return adopt_stages(adoptable_stages(graph), checkout, roots, settings)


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
        case ModelAdopted(stage=stage):
            return f"{stage.value}: trained"
        case TimingKept(stage=stage, file=file):
            return f"{stage.value}: kept {file.render()}"
        case TimingWritten(stage=stage, file=file, timing=timing):
            return f"{stage.value}: wrote {file.render()} ({_timing_text(timing)})"
        case NotGenerated(stage=stage, missing=missing):
            return f"{stage.value}: not generated, missing {', '.join(map(str, missing))}"
        case unreachable:
            assert_never(unreachable)
