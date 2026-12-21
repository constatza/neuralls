"""Neural specs expand from assignments; unresolvable neural specs are rejected."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from neuralls.composition.assignments.comparison_resolution import (
    neural_specs_from_assignments,
    validate_neural_preconditioner,
)
from neuralls.platform.config.models.checkpoint_refs import (
    ByRunId,
    LoggedModelRefConfig,
    TrainedAssignmentRefConfig,
)
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import (
    AssignmentEntry,
    CaseConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    PreconditionerType,
)
from neuralls.platform.config.settings import NeurallsSettings
from tests.comparison_support import (
    write_dataset_config,
)
from tests.fakes.mlflow_client import FAKE_STORE

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")


def _write_train_job_config(path: Path) -> None:
    """Write a minimal, fully-loadable `run.type = "train"` job config."""
    path.write_text(
        '[run]\ntype = "train"\n\n[model]\nname = "ScaleEquivariantEmbeddedFactorizedFFNN"\nnum_layers = 1\nactivation = "gelu"\n\n[data]\nname = "FlexibleDataset"\nbatch_size = 4\n\n[data.module]\nname = "ArrayDataModule"\nmodule_path = "dlkit.engine.adapters.lightning.datamodules"\n\n[training]',
        encoding="utf-8",
    )


def _write_pod_recipe(path: Path, *, rank: int = 10) -> None:
    """Write a `run.type = "pod"` recipe job."""
    path.write_text(f'[run]\ntype = "pod"\n\n[pod]\nrank = {rank}\n', encoding="utf-8")


def _case_config_with_assignment(
    tmp_path: Path,
    *,
    job_writer: Callable[[Path], None],
    assignment_id: str = "ffnn_solutions",
    dataset_id: str = "solutions",
    job_id: str = "ffnn",
) -> tuple[CaseConfig, Path]:
    """Build a minimal case config with one dataset/job/assignment registered.

    Returns the ``(cfg, config_dir)`` pair `neural_specs_from_assignments`
    needs to resolve an assignment's declared job and dataset directory.
    """
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(exist_ok=True)
    write_dataset_config(datasets_dir / f"{dataset_id}.toml", dataset_id)

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(exist_ok=True)
    job_writer(jobs_dir / f"{job_id}.toml")

    cfg = CaseConfig.model_validate(
        {
            "datasets": [
                {"id": dataset_id, "source": DatasetFile(Path(f"datasets/{dataset_id}.toml"))}
            ],
            "jobs": [{"id": job_id, "path": f"jobs/{job_id}.toml"}],
            "assignments": [{"id": assignment_id, "dataset": dataset_id, "job": job_id}],
        }
    )
    return cfg, tmp_path


def _logged_ref(run_id: str) -> LoggedModelRefConfig:
    return LoggedModelRefConfig(selector=ByRunId(run_id=run_id))


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            NeuralPreconditionerConfig(type=PreconditionerType.NEURAL),
            "Neural preconditioner 'neural_unset' must define model_ref.",
        ),
        (
            NeuralPreconditionerConfig(
                type=PreconditionerType.NEURAL,
                checkpoint_path=Path("workspace/model.ckpt"),
                model_ref=_logged_ref("run-1"),
            ),
            (
                "Neural preconditioner 'neural_run_run_1' cannot use checkpoint_path/assignment "
                "legacy resolution in comparison configs."
            ),
        ),
    ],
    ids=["missing-model-ref", "checkpoint-path"],
)
def test_validate_neural_preconditioner_rejects_an_unresolvable_spec(
    spec: NeuralPreconditionerConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        validate_neural_preconditioner(spec)


def test_neural_specs_from_assignments_uses_strict_assignment_ref(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A train-kind assignment yields an unresolved neural preconditioner stub."""
    cfg, config_dir = _case_config_with_assignment(tmp_path, job_writer=_write_train_job_config)
    entry = AssignmentEntry(
        id="ffnn_solutions",
        dataset="solutions",
        job="ffnn",
        display_name="Shared model label",
    )
    specs = neural_specs_from_assignments(
        [entry],
        claimed_ids=set(),
        tracking=MagicMock(),
        tracking_store=FAKE_STORE,
        experiment_name="case/config",
        cfg=cfg,
        config_dir=config_dir,
        settings=neuralls_settings,
    )

    assert len(specs) == 1
    spec = specs[0]
    assert isinstance(spec, NeuralPreconditionerConfig)
    assert spec.name == "neural_assignment_ffnn_solutions"
    assert spec.assignment == "ffnn_solutions"
    assert spec.model_ref == TrainedAssignmentRefConfig(assignment_id="ffnn_solutions")


def test_neural_specs_from_assignments_skips_claimed_ids(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """Assignments already covered by an explicit preconditioner are skipped."""
    cfg, config_dir = _case_config_with_assignment(tmp_path, job_writer=_write_train_job_config)
    entry = AssignmentEntry(id="ffnn_solutions", dataset="solutions", job="ffnn")

    specs = neural_specs_from_assignments(
        [entry],
        claimed_ids={"ffnn_solutions"},
        tracking=MagicMock(),
        tracking_store=FAKE_STORE,
        experiment_name="case/config",
        cfg=cfg,
        config_dir=config_dir,
        settings=neuralls_settings,
    )

    assert specs == []


def test_neural_specs_from_assignments_dispatches_a_pod_recipe_to_a_pod_method(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A `run.type = "pod"` assignment yields a POD method on its dataset, with no checkpoint."""
    cfg, config_dir = _case_config_with_assignment(
        tmp_path,
        job_writer=lambda path: _write_pod_recipe(path, rank=25),
        assignment_id="pod_cg1",
        dataset_id="solutions-cg1",
        job_id="pod_cg-0",
    )
    tracking = MagicMock()
    entry = AssignmentEntry(
        id="pod_cg1",
        dataset="solutions-cg1",
        job="pod_cg-0",
        display_name="Shared model label",
    )

    specs = neural_specs_from_assignments(
        [entry],
        claimed_ids=set(),
        tracking=tracking,
        tracking_store=FAKE_STORE,
        experiment_name="case/config",
        cfg=cfg,
        config_dir=config_dir,
        settings=neuralls_settings,
    )

    assert specs == [
        AMGPreconditionerConfig(
            type=PreconditionerType.AMG,
            coarsening=PODCoarseningConfig(
                dataset_dir=neuralls_settings.processed_dir / "solutions-cg1", rank=25
            ),
        )
    ]
    tracking.client.assert_not_called()
