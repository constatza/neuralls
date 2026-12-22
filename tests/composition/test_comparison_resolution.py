"""Assignments expand to compare methods: a POD recipe to a POD method, a train job to its model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.composition.assignments.comparison_resolution import (
    InferenceAssignmentError,
    neural_specs_from_assignments,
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


def _write_inference_job_config(path: Path) -> None:
    """Write a `run.type = "predict"` job config: an inference job, which trains nothing."""
    path.write_text(
        '[run]\ntype = "predict"\n\n[model]\nname = "ScaleEquivariantEmbeddedFactorizedFFNN"\n'
        'checkpoint = "model.ckpt"\n',
        encoding="utf-8",
    )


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


def test_a_train_assignment_is_compared_as_the_model_it_trains(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """A ``train`` job yields the neural method bound to its assignment's trained model."""
    cfg, config_dir = _case_config_with_assignment(tmp_path, job_writer=_write_train_job_config)

    specs = neural_specs_from_assignments(
        cfg.assignments, set(), cfg=cfg, config_dir=config_dir, settings=neuralls_settings
    )

    assert specs == [
        NeuralPreconditionerConfig(type=PreconditionerType.NEURAL, assignment="ffnn_solutions")
    ]


def test_neural_specs_from_assignments_skips_claimed_ids(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """Assignments already covered by an explicit preconditioner are skipped."""
    cfg, config_dir = _case_config_with_assignment(tmp_path, job_writer=_write_train_job_config)
    entry = AssignmentEntry(id="ffnn_solutions", dataset="solutions", job="ffnn")

    specs = neural_specs_from_assignments(
        [entry],
        claimed_ids={"ffnn_solutions"},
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
    entry = AssignmentEntry(
        id="pod_cg1",
        dataset="solutions-cg1",
        job="pod_cg-0",
        display_name="Shared model label",
    )

    specs = neural_specs_from_assignments(
        [entry],
        claimed_ids=set(),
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


def test_an_inference_assignment_is_refused_naming_it(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """An inference job trains no model, so there is nothing to compare."""
    cfg, config_dir = _case_config_with_assignment(tmp_path, job_writer=_write_inference_job_config)

    with pytest.raises(InferenceAssignmentError) as refused:
        neural_specs_from_assignments(
            cfg.assignments, set(), cfg=cfg, config_dir=config_dir, settings=neuralls_settings
        )

    assert refused.value.assignment == "ffnn_solutions"
