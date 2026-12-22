"""What the commands print about a training and a dataset is the plain text of the same
typed presentation MLflow names its runs with, carries the actual parameters, and never an id.

Execution is mocked; the results are built from the shared presentation fixtures.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from neuralls.application.models import AssignmentFailed, AssignmentSucceeded
from neuralls.cli.main import app
from neuralls.composition.generation.multi_generation import GenerationResult
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.run_names import (
    EditorialTrainingSubject,
    TrainingPresentation,
)
from neuralls.domain.presentation.titles import EditorialPresentation
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.shared.scientific_description.policy import NotationPolicy

runner = CliRunner()
WORKSPACE = Path("workspace")

DATASET_TEXT = "Test problem | CG Errors (k=20, N=100)"
EDITORIAL = "Spectral 3D comparison"


@pytest.fixture
def case_config(tmp_path: Path) -> Path:
    config = tmp_path / "case.toml"
    config.write_text("", encoding="utf-8")
    return config


def test_run_summary_names_trainings_by_their_descriptions(
    case_config: Path,
    dataset_presentation: DatasetPresentation,
    training_presentation_of: Callable[[str], TrainingPresentation],
) -> None:
    editorial = TrainingPresentation(
        EditorialTrainingSubject(EditorialPresentation(EDITORIAL), dataset_presentation),
        NotationPolicy.default(),
    )
    results = [
        AssignmentSucceeded("asg-1", training_presentation_of("POD"), mlflow_run_id="run-1"),
        AssignmentFailed("asg-2", editorial, error="out of memory"),
    ]
    with (
        patch("neuralls.cli.run.run_case_pipeline", return_value=(results, ())),
        patch("neuralls.cli.run.load_case_settings", return_value=MagicMock()),
    ):
        result = runner.invoke(app, ["run", str(case_config)])

    assert result.output.splitlines() == [
        f"Running case pipeline from: {case_config}",
        "",
        "Summary",
        "=" * 80,
        "Completed 2 assignments:",
        "  SUCCESS POD | CG Errors (k=20, N=100)",
        f"  FAILED {EDITORIAL} | {DATASET_TEXT} (out of memory)",
    ]


def test_generate_prints_the_dataset_description_beside_where_it_was_written(
    case_config: Path, dataset_presentation: DatasetPresentation
) -> None:
    generated = GenerationResult(
        dataset_id="residuals-registry-id",
        data_source=DatasetFile(WORKSPACE / "residuals.toml"),
        output_dir=WORKSPACE / "out",
        dataset=dataset_presentation,
        notation=NotationPolicy.default(),
    )
    with (
        patch("neuralls.cli.generate.generate_batch", return_value=[generated]),
        patch("neuralls.cli.generate.load_validated_case_config") as load_case,
        patch("neuralls.cli.generate.load_case_settings", return_value=MagicMock()),
    ):
        load_case.return_value = (MagicMock(), MagicMock())
        result = runner.invoke(app, ["generate", str(case_config)])

    assert result.exit_code == 0
    assert result.output.splitlines() == [f"{DATASET_TEXT} -> {WORKSPACE / 'out'}"]
