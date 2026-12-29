"""The ``dataset-*`` stages: one per dataset id some case names, shared by every experiment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, assert_never

from neuralls.composition.generation.dataset_inputs import dataset_inputs, source_dependency
from neuralls.composition.pipeline.layout import FAMILIES_DIR
from neuralls.composition.pipeline.loaded import LoadedCheckout, LoadedFamily
from neuralls.composition.pipeline.operations.contract import (
    DataOperation,
    MachineUse,
    PlannedOut,
    StagePlan,
)
from neuralls.composition.pipeline.rules import require_hdf5
from neuralls.composition.pipeline.stage_paths import (
    data_out_path,
    pipeline_path,
    unit_location,
)
from neuralls.composition.work import dataset as work
from neuralls.domain.generation.sample_ids import FilePath, GlobPath, SourcePath
from neuralls.domain.pipeline.operation import DATASET
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import CachedOut, StageName, UncachedOut
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.pipeline_files import dataset_unit_path, subject_stage
from neuralls.platform.config.settings import RootVariable
from neuralls.platform.config.unit_file import SharedUnit, unit_document
from neuralls.platform.config.unit_writer import data_unit_document
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.generation_timing import dataset_timing_location
from neuralls.platform.storage.matrix_members import MATRIX_MEMBERS_FILENAME
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME
from neuralls.shared.types import DatasetId

_OUT_FILES: Final = (
    HDF5_FILENAME,
    SPLIT_FILENAME,
    MATRIX_MEMBERS_FILENAME,
    DATASET_MANIFEST_FILENAME,
)
"""The files a dataset stage writes into its dataset directory, in out order."""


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


def _input_dep(
    source: SourcePath,
    families: Sequence[LoadedFamily],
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
        if dependency.is_relative_to(family.directory):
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


def _plan(config: DataConfigFile, checkout: LoadedCheckout) -> StagePlan:
    require_hdf5(config)
    roots = checkout.roots
    name = subject_stage(DATASET, config.id)
    unit = dataset_unit_path(config.id)
    inputs = tuple(
        dict.fromkeys(
            _input_dep(source, checkout.families, roots, name)
            for source in dataset_inputs(config).sources
        )
    )
    data_dir = config.output.data_dir or roots.sentinels[RootVariable.PROCESSED_DIR]
    directory = data_out_path(data_dir / config.id, roots, name)
    return StagePlan(
        name=name,
        unit=unit,
        document=unit_document(
            DATASET, SharedUnit(), data_unit_document(config, unit_location(unit, roots))
        ),
        inputs=inputs,
        outs=(
            *(
                PlannedOut(UncachedOut(RootedPath(directory.root, directory.relative / file)))
                for file in _OUT_FILES
            ),
            PlannedOut(CachedOut(RepoPath(dataset_timing_location(DatasetId(config.id))))),
        ),
    )


def plans(checkout: LoadedCheckout) -> tuple[StagePlan, ...]:
    """One stage per dataset, each writing its directory's files and its generation timing.

    Raises:
        NonHdf5DatasetError: A dataset is not stored as HDF5.
        FamilyNotRenderedError: A source is under the families directory but no family's.
        UnlinkedGlobRootError: A glob is under no family out and not under the raw root.
        StrayPathError: A source is under no data root and outside the checkout.
        OutOutsideDataRootsError: A dataset is written inside the checkout.
    """
    return tuple(_plan(config, checkout) for config in checkout.datasets)


OPERATION: Final = DataOperation(DATASET, work.run, MachineUse.FREE, plans)
