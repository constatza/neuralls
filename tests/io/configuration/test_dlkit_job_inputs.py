"""What dlkit reads into a job beyond the job file: its profile files and patch variables.

The render merges a job's profiles into the job's unit, so a profile dlkit would read and the
merge misses is an edit that never reruns a stage.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import tomli_w
from dlkit.infrastructure.config.factories import load_job

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.dlkit_bridge import DlkitOverridesError, require_no_dlkit_overrides
from neuralls.platform.config.job_unit import (
    JobNamesFileError,
    MissingProfileSectionError,
    read_merged_job,
)

_PROFILES: dict[str, dict[str, object]] = {
    "model": {"name": "ScaleEquivariantFFNN", "hidden_size": 2, "num_layers": 1},
    "data": {"name": "FlexibleDataset", "batch_size": 8, "module": {"name": "ArrayDataModule"}},
    "training": {"trainer": {"max_epochs": 1, "accelerator": "cpu"}},
    "tracking": {"backend": "mlflow", "max_retries": 2},
    "plots": {"enabled": True, "dpi": 90},
}
"""Every section dlkit reads from a profile file."""

type JobWriter = Callable[..., Path]


@pytest.fixture
def write_job(tmp_path: Path) -> JobWriter:
    """Write ``configs/jobs/net.toml`` naming a profile file per section of ``profiles``."""

    def write(profiles: dict[str, dict[str, object]], **sections: object) -> Path:
        directory = tmp_path / "configs" / "profiles"
        directory.mkdir(parents=True)
        (tmp_path / "configs" / "jobs").mkdir()
        for section, table in profiles.items():
            (directory / f"{section}.toml").write_text(tomli_w.dumps(table), encoding="utf-8")
        run = {
            "type": "train",
            "seed": 1,
            **{section: f"../profiles/{section}.toml" for section in profiles},
        }
        path = tmp_path / "configs" / "jobs" / "net.toml"
        path.write_text(tomli_w.dumps({"run": run, **sections}), encoding="utf-8")
        return path

    return write


def test_a_merged_job_is_the_job_dlkit_loads(tmp_path: Path, write_job: JobWriter) -> None:
    """The job's own values win over its profiles', nested tables merged key by key."""
    job = write_job(
        {section: {section: table} for section, table in _PROFILES.items()},
        model={"hidden_size": 4},
        training={"trainer": {"max_epochs": 3}},
    )
    merged = read_merged_job(job, SymbolicRoots.for_checkout(tmp_path))
    unit = tmp_path / "pipeline" / "unit.toml"
    unit.parent.mkdir()
    unit.write_text(tomli_w.dumps(merged.document), encoding="utf-8")

    assert load_job(unit) == load_job(job)
    assert merged.files == (
        job,
        *(tmp_path / "configs" / "profiles" / f"{section}.toml" for section in _PROFILES),
    )


@pytest.mark.parametrize(
    ("profile", "sections", "file", "fields"),
    [
        pytest.param(
            {"model": {"checkpoint": "../net.ckpt"}},
            {},
            "profiles/model.toml",
            ("model.checkpoint",),
            id="relative-in-a-profile",
        ),
        pytest.param(
            {"model": {}},
            {"training": {"resume_from_checkpoint": "C:/runs/last.ckpt"}},
            "jobs/net.toml",
            ("training.resume_from_checkpoint",),
            id="absolute-in-the-job",
        ),
        pytest.param(
            {"model": {}},
            {
                "training": {"resume_from_checkpoint": "runs/last.ckpt"},
                "search": {"storage": "sqlite:///study.db"},
                "data": {"root_dir": "arrays"},
            },
            "jobs/net.toml",
            ("training.resume_from_checkpoint", "search.storage", "data.root_dir"),
            id="fields-dlkit-opens-as-they-are",
        ),
        pytest.param(
            {"model": {}},
            {
                "model": {"checkpoint": "file:///runs/net.ckpt"},
                "data": {"features": [{"path": "file:///arrays/x.npy"}]},
            },
            "jobs/net.toml",
            ("model.checkpoint", "data.features[0].path"),
            id="file-urls",
        ),
    ],
)
def test_a_job_naming_a_file_no_stage_depends_on_is_refused(
    tmp_path: Path,
    write_job: JobWriter,
    profile: dict[str, dict[str, object]],
    sections: dict[str, object],
    file: str,
    fields: tuple[str, ...],
) -> None:
    job = write_job({"model": profile}, **sections)

    with pytest.raises(JobNamesFileError) as refused:
        read_merged_job(job, SymbolicRoots.for_checkout(tmp_path))

    assert (refused.value.path, refused.value.fields) == (tmp_path / "configs" / file, fields)


def test_a_profile_without_its_section_is_refused(tmp_path: Path, write_job: JobWriter) -> None:
    job = write_job({"plots": {"model": {}}})

    with pytest.raises(MissingProfileSectionError) as refused:
        read_merged_job(job, SymbolicRoots.for_checkout(tmp_path))

    assert refused.value.section == "plots"


def test_only_the_variables_dlkit_patches_jobs_from_are_refused() -> None:
    """dlkit's own settings (``DLKIT_ROOT_DIR``, ``DLKIT_LOG_LEVEL``) change no job."""
    environment = {
        "PATH": "/bin",
        "DLKIT_ROOT_DIR": "/runs",
        "DLKIT_LOG_LEVEL": "DEBUG",
        "DLKIT_TRAINING__loss": "mse",
        "dlkit_run__seed": "1",
    }

    with pytest.raises(DlkitOverridesError) as refused:
        require_no_dlkit_overrides(environment)

    assert refused.value.variables == ("DLKIT_TRAINING__loss", "dlkit_run__seed")
