"""Refuse to compare against datasets that are not generated or lack provenance or a split.

Comparison selects systems out of an existing pinned test fold and never generates,
splits or trains anything itself. Whether a dataset and its split are current with its config
and sources is DVC's job, not this gate's: the dataset stage's unit holds the `[split]`
section, so a split edit reruns the stage. This gate proves, before any planning, that each
dataset it will read was generated to the end and carries provenance and a pinned split whose fit and
test folds are disjoint, so a dataset missing any fails with the stage to run instead of
silently comparing on the wrong folds. It also reads the generation timings the methods' offline costs charge, before
any session opens or any basis is fitted, so a malformed timing fails the case up front rather
than a method after its fit.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import assert_never

from neuralls.composition.comparison.config_assembler import resolve_dataset_dir
from neuralls.composition.comparison.method_data_origin import MethodDataOrigin, fit_dataset_id
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.generation.ports import GenerationTimings, GenerationTimingStore
from neuralls.composition.generation.split_pinning import require_pinned_split
from neuralls.domain.solver.models.split_record import DatasetSplitRecord, build_split_record
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dataset_readers import load_matrix_sample_index
from neuralls.platform.storage.manifest import (
    DatasetManifest,
    GenerationInProgress,
    NotGenerated,
)
from neuralls.platform.storage.manifest_io import read_manifest_state
from neuralls.shared.constants import REGENERATE_DATASETS_COMMAND
from neuralls.shared.digest import content_digest
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason
from neuralls.shared.types import DatasetId


def require_current_inputs(
    case_cfg: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
    dataset_ids: Iterable[str],
) -> tuple[DatasetSplitRecord, ...]:
    """Check each dataset carries provenance and a pinned split with disjoint fit and test folds.

    Args:
        case_cfg: The validated case config.
        config_dir: Directory of the case config file.
        settings: Runtime settings.
        dataset_ids: Registry ids of the datasets comparison will read.

    Returns:
        What each dataset's pinned split holds out, in the order the ids first appear.

    Raises:
        StageInputsStale: Naming the dataset and the stage to run first; its reason is
            ``NOT_GENERATED`` for a dataset without a manifest, ``GENERATION_INCOMPLETE`` for
            one whose last build did not finish, ``NO_PROVENANCE`` for one without provenance,
            ``SPLIT_MISSING`` for one without a pinned split.
        ValueError: A pinned split puts a row, or a matrix of a multi-matrix dataset, in both
            the fit and the test folds.
    """
    records: list[DatasetSplitRecord] = []
    for dataset_id in dict.fromkeys(dataset_ids):
        dataset_dir = resolve_dataset_dir(case_cfg, config_dir, dataset_id, settings)
        _require_generated(dataset_id, dataset_dir)
        split = require_pinned_split(dataset_dir, FS_SPLIT_STORE)
        records.append(
            build_split_record(
                DatasetId(dataset_id),
                content_digest(FS_SPLIT_STORE.require(dataset_dir)),
                train=split.train,
                validation=split.validation,
                test=split.test,
                matrix_sample_index=load_matrix_sample_index(dataset_dir),
            )
        )
    return tuple(records)


def _require_generated(dataset_id: str, dataset_dir: Path) -> None:
    """Fail unless the dataset at ``dataset_dir`` was built to the end and carries provenance.

    Raises:
        StageInputsStale: ``NOT_GENERATED``, ``GENERATION_INCOMPLETE`` or ``NO_PROVENANCE``.
    """
    match read_manifest_state(dataset_dir):
        case NotGenerated():
            raise StageInputsStale(
                StageInputsStaleReason.NOT_GENERATED,
                f"Dataset '{dataset_id}' has not been generated: '{dataset_dir}' holds no "
                f"manifest. Run `{REGENERATE_DATASETS_COMMAND}` first.",
            )
        case GenerationInProgress():
            raise StageInputsStale(
                StageInputsStaleReason.GENERATION_INCOMPLETE,
                f"Dataset '{dataset_id}' at '{dataset_dir}' is partial: its last build did "
                f"not finish. Run `{REGENERATE_DATASETS_COMMAND}` to rebuild it.",
            )
        case DatasetManifest(provenance=None):
            raise StageInputsStale(
                StageInputsStaleReason.NO_PROVENANCE,
                f"Dataset '{dataset_id}' at '{dataset_dir}' has no scientific provenance (it "
                f"was generated before provenance was recorded): run "
                f"`{REGENERATE_DATASETS_COMMAND}` to rewrite it.",
            )
        case DatasetManifest():
            return
        case unreachable:
            assert_never(unreachable)


def read_generation_timings(
    origins: Iterable[MethodDataOrigin], store: GenerationTimingStore
) -> GenerationTimings:
    """The generation timing of every dataset a method fit reads, each read once.

    A dataset without a kept timing has no entry, and its methods' generation cost is
    unavailable.

    Raises:
        InvalidGenerationTimingError: A kept timing is malformed.
    """
    dataset_ids = dict.fromkeys(
        dataset for origin in origins if (dataset := fit_dataset_id(origin)) is not None
    )
    return {dataset: usage for dataset in dataset_ids if (usage := store.read(dataset)) is not None}
