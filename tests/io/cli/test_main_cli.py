"""Tests for the public neuralls CLI surface."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.core import TyperGroup as Group
from typer.main import get_command
from typer.testing import CliRunner

from neuralls.cli.error_messages import format_cli_error
from neuralls.cli.main import app
from neuralls.composition.assignments.scaling_points import MissingPointReportError
from neuralls.composition.comparison.trained_methods import StaleFitReason, StaleFitRecordError
from neuralls.composition.stale_output import ExperimentStage
from neuralls.composition.tracking.services import MLFLOW_TRACKING
from neuralls.domain.pipeline.operation import TRAIN
from neuralls.platform.config.case_path import CaseConfigKey, CaseConfigPath
from neuralls.platform.storage.dataset_hold import DatasetInUseError
from neuralls.shared.constants import EXIT_FAILURE
from neuralls.shared.types import AssignmentId

runner = CliRunner()
WORKSPACE = Path("workspace")


def test_root_help_lists_only_public_commands() -> None:
    command = get_command(app)
    assert isinstance(command, Group)

    assert sorted(command.commands) == [
        "config",
        "eval",
        "pipeline",
        "publish",
        "run",
        "stage",
    ]


@pytest.mark.parametrize(
    ("failed", "exit_code"), [((), 0), (("a2",), EXIT_FAILURE)], ids=["evaluated", "one-failed"]
)
@patch("neuralls.cli.eval.write_eval_metric_report")
@patch("neuralls.cli.eval.eval_batch")
@patch("neuralls.cli.eval.load_case_config")
@patch("neuralls.cli.eval.load_case_settings")
def test_eval_invokes_batch_workflow_and_fails_on_any_failure(
    mock_load_settings: MagicMock,
    mock_load_case_config: MagicMock,
    mock_eval_batch: MagicMock,
    mock_write_metric_report: MagicMock,
    failed: tuple[str, ...],
    exit_code: int,
    tmp_path: Path,
) -> None:
    config = tmp_path / "case.toml"
    config.write_text("", encoding="utf-8")
    settings = MagicMock()
    cfg = MagicMock()
    batch = MagicMock(failed=failed)
    mock_load_settings.return_value = settings
    mock_load_case_config.return_value = cfg
    mock_eval_batch.return_value = batch
    mock_write_metric_report.return_value = True

    result = runner.invoke(
        app,
        ["eval", str(config), "--assignment", "a1", "--assignment", "a2"],
    )

    assert result.exit_code == exit_code
    mock_load_settings.assert_called_once_with(None, profile=None)
    mock_load_case_config.assert_called_once_with(config.resolve(), settings)
    mock_eval_batch.assert_called_once_with(
        cfg=cfg,
        case_config_path=CaseConfigPath.resolve(config),
        settings=settings,
        assignment_ids=["a1", "a2"],
        tracking=MLFLOW_TRACKING,
    )
    mock_write_metric_report.assert_called_once_with(batch, metric="mae")


@patch("neuralls.cli.stage.load_case_settings")
@patch("neuralls.cli.stage.run_unit")
def test_stage_reports_a_dataset_another_run_uses(run_unit: MagicMock, _: MagicMock) -> None:
    refused = DatasetInUseError(WORKSPACE / "dataset")
    run_unit.side_effect = refused
    unit = WORKSPACE / "unit.toml"

    result = runner.invoke(app, ["stage", str(unit)])

    message = format_cli_error(f"Error running stage unit '{unit}'", refused)
    assert (result.exit_code, result.stderr) == (EXIT_FAILURE, f"{message}\n")


def test_a_stale_out_is_reported_with_the_command_that_replaces_it() -> None:
    stage = ExperimentStage(CaseConfigKey("toy", "one"), TRAIN, "net")
    stale = StaleFitRecordError(StaleFitReason.OTHER_SPLIT, AssignmentId("net"), stage)

    assert format_cli_error("Report workflow failed", stale) == (
        "Report workflow failed [StaleFitRecordError]: The trained model of assignment 'net' is "
        "stale (other_split).\nRun it again with `dvc repro -f -s "
        "pipeline/experiments/toy/one/dvc.yaml:train-net`."
    )


def test_a_missing_point_report_is_reported_with_the_command_that_writes_it() -> None:
    missing = MissingPointReportError(
        CaseConfigKey("toy", "one"), Path("reports/toy/one/methods.toml")
    )

    assert format_cli_error("Error running stage unit 'unit.toml'", missing) == (
        "Error running stage unit 'unit.toml' [MissingPointReportError]: the report of 'toy/one' "
        f"has no 'methods.toml': {Path('reports/toy/one/methods.toml')}\n"
        "Write it with `neuralls run toy/one`."
    )
