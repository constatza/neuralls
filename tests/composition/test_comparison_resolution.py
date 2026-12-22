"""Assignments expand to compare methods; a method that loads a checkpoint is refused."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.composition.assignments.checkpoint_methods import (
    CheckpointMethodError,
    require_checkpoint_free_methods,
)
from neuralls.composition.assignments.comparison_resolution import (
    neural_specs_from_assignments,
)
from neuralls.platform.config.models.checkpoint_refs import (
    ByRunId,
    LoggedModelRefConfig,
)
from neuralls.platform.config.models.coarsening import (
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import (
    AssignmentEntry,
    CaseConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    NeuralAMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    NeuralTransferConfig,
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import AssignmentMethod, CompareMethod, PreconditionerMethod
from neuralls.shared.types import AssignmentId, PreconditionerName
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


def _logged_ref() -> LoggedModelRefConfig:
    return LoggedModelRefConfig(selector=ByRunId(run_id="run-1"))


def _with_preconditioner(cfg: CaseConfig, spec: PreconditionerConfig) -> CaseConfig:
    return cfg.model_copy(
        update={"compare": cfg.compare.model_copy(update={"preconditioners": [spec]})}
    )


def _neural_case(tmp_path: Path) -> CaseConfig:
    cfg, _ = _case_config_with_assignment(tmp_path, job_writer=_write_pod_recipe)
    return _with_preconditioner(
        cfg, NeuralPreconditionerConfig(type=PreconditionerType.NEURAL, model_ref=_logged_ref())
    )


def _neural_coarsening_case(tmp_path: Path) -> CaseConfig:
    cfg, _ = _case_config_with_assignment(tmp_path, job_writer=_write_pod_recipe)
    return _with_preconditioner(
        cfg,
        AMGPreconditionerConfig(
            type=PreconditionerType.AMG,
            coarsening=NeuralPODCoarseningConfig(
                dataset_dir=Path("workspace/params"),
                input_names=("params",),
                rank=4,
                model_ref=_logged_ref(),
            ),
        ),
    )


def _neural_transfer_case(tmp_path: Path) -> CaseConfig:
    cfg, _ = _case_config_with_assignment(tmp_path, job_writer=_write_pod_recipe)
    return _with_preconditioner(
        cfg,
        NeuralAMGPreconditionerConfig(
            prolongation=NeuralTransferConfig(checkpoint_path=Path("workspace/p.pt"))
        ),
    )


def _trained_assignment_case(tmp_path: Path) -> CaseConfig:
    cfg, _ = _case_config_with_assignment(tmp_path, job_writer=_write_train_job_config)
    return cfg


def _its_preconditioner(case: CaseConfig) -> CompareMethod:
    return PreconditionerMethod(PreconditionerName(case.compare.preconditioners[0].name))


def _its_assignment(case: CaseConfig) -> CompareMethod:
    return AssignmentMethod(AssignmentId(case.assignments[0].id))


@pytest.mark.parametrize(
    ("case_of", "refused_method"),
    [
        (_neural_case, _its_preconditioner),
        (_neural_coarsening_case, _its_preconditioner),
        (_neural_transfer_case, _its_preconditioner),
        (_trained_assignment_case, _its_assignment),
    ],
    ids=["neural", "neural-coarsening", "neural-transfer", "train-assignment"],
)
def test_compare_refuses_a_method_that_loads_a_checkpoint(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    case_of: Callable[[Path], CaseConfig],
    refused_method: Callable[[CaseConfig], CompareMethod],
) -> None:
    """Compare reads no training run, so every checkpoint-bearing method is refused up front."""
    case = case_of(tmp_path)

    with pytest.raises(CheckpointMethodError) as refused:
        require_checkpoint_free_methods(case, tmp_path, neuralls_settings)

    assert refused.value.method == refused_method(case)


def test_compare_accepts_a_pod_recipe_and_a_static_method(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    cfg, _ = _case_config_with_assignment(tmp_path, job_writer=_write_pod_recipe)
    case = _with_preconditioner(cfg, StandardPreconditionerConfig(type=PreconditionerType.JACOBI))

    assert require_checkpoint_free_methods(case, tmp_path, neuralls_settings) is case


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
