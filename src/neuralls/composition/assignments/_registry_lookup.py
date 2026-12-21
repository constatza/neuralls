"""Shared registry-entry and config-path resolution for assignment workflows."""

from __future__ import annotations

from pathlib import Path

from neuralls.platform.config.models.dataset_source import DatasetSource, source_file
from neuralls.platform.config.models.experiments import AssignmentEntry, CaseConfig
from neuralls.platform.config.registry import resolve_dataset_source, resolve_job_config_path


def _resolve_config_paths(
    assignment: AssignmentEntry,
    configs_dir: Path,
    cfg: CaseConfig,
) -> tuple[Path, DatasetSource]:
    """Resolve the job config path and the dataset source of an assignment entry.

    Args:
        assignment: Single ``[[assignments]]`` entry.
        configs_dir: Parent directory of the assignments TOML.
        cfg: Case config the assignment belongs to.

    Returns:
        Tuple of ``(job_config_path, data_source)``.

    Raises:
        FileNotFoundError: If the job config or the dataset source's file does not exist.
    """
    job_path = resolve_job_config_path(
        cfg,
        configs_dir,
        assignment.job_id,
        assignment_id=assignment.id,
    )
    data_source = resolve_dataset_source(
        cfg,
        configs_dir,
        assignment.dataset_id,
        assignment_id=assignment.id,
    )
    if not job_path.exists():
        raise FileNotFoundError(f"Job config not found: {job_path}")
    if not source_file(data_source).exists():
        raise FileNotFoundError(f"Dataset config not found: {source_file(data_source)}")
    return job_path, data_source
