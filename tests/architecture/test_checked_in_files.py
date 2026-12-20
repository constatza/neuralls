"""Checked-in project files stay consistent with the installed code and with DLKit."""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import pytest
from tests.architecture_support import REPO_ROOT

from neuralls.platform.config.dlkit_bridge import load_job_config
from neuralls.platform.config.models.pod_job import PODJobConfig
from neuralls.platform.config.settings import NeurallsSettings


def _repo_relative_id(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


@pytest.mark.parametrize(
    "config_path",
    tuple((REPO_ROOT / "configs/profiles/training").rglob("*.toml")),
    ids=_repo_relative_id,
)
def test_training_profiles_reference_existing_dlkit_exports(config_path: Path) -> None:
    """Training profiles must only point at DLKit names that exist in the installed package."""
    with config_path.open("rb") as fh:
        raw_config = tomllib.load(fh)

    training = raw_config.get("training", {})
    loss = training.get("loss")

    if loss is not None:
        loss_module = importlib.import_module(loss["module_path"])
        assert hasattr(loss_module, loss["name"]), (
            f"{config_path} references missing loss {loss['module_path']}.{loss['name']}"
        )

    for metric in training.get("metrics", ()):
        metric_module = importlib.import_module(metric["module_path"])
        assert hasattr(metric_module, metric["name"]), (
            f"{config_path} references missing metric {metric['module_path']}.{metric['name']}"
        )


@pytest.mark.parametrize(
    "config_path",
    tuple((REPO_ROOT / "configs/jobs").rglob("*.toml")),
    ids=_repo_relative_id,
)
def test_checked_in_jobs_load(config_path: Path, neuralls_settings: NeurallsSettings) -> None:
    """Every checked-in job config must validate as one job: a POD recipe or a DLKit job.

    Catches upstream DLKit field renames (e.g. training.loss_function -> training.loss)
    that synthetic test fixtures elsewhere don't exercise. Sweep-level configs are rejected
    by the loader itself.
    """
    job = load_job_config(config_path, neuralls_settings)
    assert isinstance(job, PODJobConfig) or job.data is not None


def test_project_scripts_only_expose_neuralls() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    assert pyproject["project"]["scripts"] == {"neuralls": "neuralls.cli.main:app"}
