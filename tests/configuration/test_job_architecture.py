"""A job registry entry names its neural architecture explicitly."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.shared.scientific_description.models import ValidatedLabel

WORKSPACE = Path("workspace")


def _case(job: dict[str, str]) -> CaseConfig:
    return CaseConfig.model_validate(
        {
            "datasets": [{"id": "d", "source": DatasetFile(Path("datasets/d.toml"))}],
            "jobs": [{"id": "j", "path": "jobs/j.toml", **job}],
            "assignments": [{"id": "a", "dataset": "d", "job": "j"}],
        }
    )


def test_an_invalid_architecture_fails_at_load_naming_the_job() -> None:
    for bad in ("Wide FFNN (ReLU)", "ffnn_wide", "two  spaces", ""):
        with pytest.raises(ValidationError, match="Job 'j' architecture"):
            _case({"architecture": bad})


def test_the_binding_carries_the_parsed_architecture() -> None:
    cfg = _case({"architecture": "Wide FFNN"})

    binding = resolve_assignment_binding(cfg, WORKSPACE, cfg.assignments[0])

    assert binding.architecture == ValidatedLabel("Wide FFNN")
