"""Training-stage identity: everything that determines a trained model."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from neuralls.domain.identity import IdentityTag, StageIdentity
from neuralls.platform.config.dlkit_bridge import load_job_config
from neuralls.platform.config.loaders import load_data_config
from neuralls.platform.config.models.dataset_identity import resolve_dataset_identity
from neuralls.platform.config.models.dataset_source import DatasetSource
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dataset_digest import current_dataset_digest
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import canonical_digest, content_digest
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason

# DLKit job sections that only say where/how results are reported, not what is trained.
# Every other section — including ones added by future DLKit versions — is hashed.
_NON_IDENTITY_JOB_SECTIONS = frozenset({"tracking", "plots", "experiment"})


def assignment_dataset_dir(data_source: DatasetSource, settings: NeurallsSettings) -> Path:
    """Resolve the directory holding an assignment's generated dataset.

    Single definition shared by training and comparison, so both look at the
    same directory.

    Args:
        data_source (DatasetSource): Dataset config the assignment is bound to.
        settings (NeurallsSettings): Runtime settings (default data root).

    Returns:
        Path: ``<data_dir>/<dataset id>``.
    """
    data_cfg = load_data_config(data_source, settings)
    dataset_id = resolve_dataset_identity(data_cfg=data_cfg).name
    return (data_cfg.output.data_dir or settings.processed_dir) / dataset_id


def job_payload(job_config_path: Path, settings: NeurallsSettings) -> dict[str, Any]:
    """Return the identity-relevant content of a job, hashed after DLKit loads it.

    DLKit's loader inlines the referenced data profile and fills defaults, so
    comments, key order and profile file layout never matter, while any
    effective setting does.

    Args:
        job_config_path (Path): Job TOML.
        settings (NeurallsSettings): Runtime settings.

    Returns:
        dict[str, Any]: JSON-mode dump without reporting/location sections.
    """
    dumped = load_job_config(job_config_path, settings).model_dump(mode="json")
    return {k: v for k, v in dumped.items() if k not in _NON_IDENTITY_JOB_SECTIONS}


def training_identity(
    *,
    job_config_path: Path,
    data_source: DatasetSource,
    settings: NeurallsSettings,
) -> StageIdentity:
    """Derive the identity of one assignment's trained model.

    Args:
        job_config_path (Path): Job TOML.
        data_source (DatasetSource): Dataset config the job trains on.
        settings (NeurallsSettings): Runtime settings.

    Returns:
        StageIdentity: Changes iff the dataset content, its pinned split, or
        the effective job settings change.

    Raises:
        FileNotFoundError: If the dataset config is missing or the dataset has not been
            generated.
        StageInputsStale: If generation has not pinned the dataset's split.
    """
    return dataset_training_identity(
        job_config_path=job_config_path,
        dataset_dir=assignment_dataset_dir(data_source, settings),
        settings=settings,
    )


def dataset_training_identity(
    *,
    job_config_path: Path,
    dataset_dir: Path,
    settings: NeurallsSettings,
) -> StageIdentity:
    """Derive the identity of a model trained by a job on an already located dataset.

    Args:
        job_config_path (Path): Job TOML.
        dataset_dir (Path): Generated dataset directory (``assignment_dataset_dir``).
        settings (NeurallsSettings): Runtime settings.

    Returns:
        StageIdentity: As ``training_identity``.

    Raises:
        FileNotFoundError: If the dataset has not been generated.
        StageInputsStale: If generation has not pinned the dataset's split.
    """
    dataset_digest = current_dataset_digest(dataset_dir)
    split_path = dataset_dir / SPLIT_FILENAME
    if not split_path.exists():
        raise StageInputsStale(
            StageInputsStaleReason.SPLIT_MISSING,
            f"Dataset '{dataset_dir}' has no pinned split ({SPLIT_FILENAME}): "
            "run `neuralls generate` (or `neuralls run`) first.",
        )
    return StageIdentity.build(
        "training",
        {
            "dataset": dataset_digest,
            "split": content_digest(split_path),
            "job": canonical_digest(job_payload(job_config_path, settings)),
        },
    )


def dataset_unchanged_since(
    tags: Mapping[str, str], data_source: DatasetSource, settings: NeurallsSettings
) -> bool:
    """Check that the dataset still matches the one a training run was keyed on.

    Guards the window between computing the key and finishing training: a
    dataset regenerated meanwhile means the run's tags no longer describe the
    data the model actually saw.

    Args:
        tags (Mapping[str, str]): Identity tags written on the run (see
            ``StageIdentity.tags``).
        data_source (DatasetSource): Dataset config the job trained on.
        settings (NeurallsSettings): Runtime settings.

    Returns:
        bool: ``True`` iff the dataset digest recorded in the run's components
        still equals the dataset's current digest.
    """
    recorded = json.loads(tags[IdentityTag.COMPONENTS])["dataset"]
    current = current_dataset_digest(assignment_dataset_dir(data_source, settings))
    return current.startswith(recorded)
