"""A job registry entry names its neural architecture explicitly, apart from its editorial title."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.shared.scientific_description.models import ValidatedLabel

WORKSPACE = Path("workspace")
TRAINING_TITLE = "Constant Width FFNN Optuna Search (ReLU, no bias)"


def _case(job: dict[str, str]) -> CaseConfig:
    return CaseConfig.model_validate(
        {
            "datasets": [{"id": "d", "source": DatasetFile(Path("datasets/d.toml"))}],
            "jobs": [{"id": "j", "path": "jobs/j.toml", **job}],
            "assignments": [{"id": "a", "dataset": "d", "job": "j"}],
        }
    )


@pytest.mark.parametrize("bad", ["Wide FFNN (ReLU)", "ffnn_wide", "two  spaces", ""])
def test_an_invalid_architecture_fails_at_load_naming_the_job(bad: str) -> None:
    with pytest.raises(ValidationError, match="Job 'j' architecture"):
        _case({"architecture": bad})


def test_the_binding_carries_the_parsed_architecture_never_the_title() -> None:
    cfg = _case({"display_name": TRAINING_TITLE, "architecture": "Wide FFNN"})

    binding = resolve_assignment_binding(cfg, WORKSPACE, cfg.assignments[0])

    assert binding.architecture == ValidatedLabel("Wide FFNN")


def test_the_binding_has_no_architecture_when_the_job_declares_none() -> None:
    cfg = _case({"display_name": "Wide FFNN"})

    assert resolve_assignment_binding(cfg, WORKSPACE, cfg.assignments[0]).architecture is None
