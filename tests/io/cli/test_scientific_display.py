"""What the commands print about a dataset is the plain text of the same typed presentation
MLflow names its runs with, carries the actual parameters, and never an id.

Execution is mocked; the results are built from the shared presentation fixtures.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from neuralls.cli.main import app
from neuralls.composition.generation.multi_generation import GenerationResult
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.shared.scientific_description.policy import NotationPolicy

runner = CliRunner()
WORKSPACE = Path("workspace")

DATASET_TEXT = "Test problem | CG Errors (k=20, N=100)"


@pytest.fixture
def case_config(tmp_path: Path) -> Path:
    config = tmp_path / "case.toml"
    config.write_text("", encoding="utf-8")
    return config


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
