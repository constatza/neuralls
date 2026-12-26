"""Eval-only preparation: turn a case's trained assignments into dlkit run specs.

An assignment is evaluated from the files its ``train-*`` stage wrote, at the places
`TrainedModels` names, and its dataset's pinned split. Its fit record is checked first, as
compare checks it, so a model fit on another split, or a checkpoint that another training
replaced, is never scored on a test fold it may have trained on. The checkpoint evaluated is
the archived copy the record names: ``model.ckpt`` is shared by every checkout of the machine,
so another one's training may replace it after the check. Nothing is looked up in a tracking
store.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dlkit.engine.workflows.multi_run import RunSpec
from dlkit.infrastructure.config.data_entries import DataEntry
from dlkit.infrastructure.config.job_config import InferenceJobConfig

from neuralls.composition.assignments._dataset_assembly import (
    _load_and_prepare_data,
    resolve_dataset_format,
)
from neuralls.composition.assignments._job_types import DlkitJobConfig
from neuralls.composition.assignments._registry_lookup import _resolve_config_paths
from neuralls.composition.assignments.assembler import AssignmentIdentity, load_assignment
from neuralls.composition.assignments.case_models import trained_model
from neuralls.composition.assignments.job_loader import load_dlkit_job
from neuralls.composition.assignments.runtime_dataset_contract import (
    default_training_dataset_contract,
)
from neuralls.composition.assignments.runtime_dataset_patcher import patch_runtime_dataset
from neuralls.composition.assignments.runtime_workspace_patcher import patch_dataloader_runtime
from neuralls.composition.comparison.config_assembler import dataset_directory
from neuralls.composition.comparison.trained_methods import require_current_model
from neuralls.composition.tracking.run_specs import build_evaluation_run
from neuralls.domain.presentation.run_names import TrainingPresentation
from neuralls.platform.config.models.dataset_source import DatasetSource
from neuralls.platform.config.models.experiments import AssignmentEntry, CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.storage.trained_model import TrainedModels, checkpoint_archive
from neuralls.platform.tracking.run_names import render_training_label, run_name_text
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.types import AssignmentId

DEFAULT_EVAL_BATCH_SIZE = 32


@dataclass(frozen=True, slots=True)
class EvaluationInputs:
    """What one assignment's evaluation reads.

    Attributes:
        job_config_path: The assignment's job config, from the case.
        data_source: The assignment's dataset config or sweep member, from the case.
        checkpoint: The archived copy of the checkpoint its fit record names.
        fit_record: The fit record its train stage wrote beside the checkpoint.
        split_file: The pinned split of its dataset, whose test fold is evaluated.
    """

    job_config_path: Path
    data_source: DatasetSource
    checkpoint: Path
    fit_record: Path
    split_file: Path

    @property
    def dataset_dir(self) -> Path:
        """The dataset evaluated, whose directory holds the pinned split."""
        return self.split_file.parent


class MissingEvaluationInputsError(FileNotFoundError):
    """An assignment whose checkpoint, fit record or pinned split does not exist: train it first.

    Attributes:
        assignment: The assignment.
        missing: The missing files.
    """

    def __init__(self, assignment: AssignmentId, missing: tuple[Path, ...]) -> None:
        listed = ", ".join(f"'{path}'" for path in missing)
        super().__init__(
            f"Assignment '{assignment}' cannot be evaluated: {listed} do not exist; train it first."
        )
        self.assignment = assignment
        self.missing = missing


@dataclass(frozen=True, slots=True)
class PreparedEvaluation:
    """One assignment's fully-resolved eval settings, ready for a dlkit RunSpec."""

    inference_settings: InferenceJobConfig
    assignment: AssignmentEntry
    presentation: TrainingPresentation
    inputs: EvaluationInputs
    output_root: Path


@dataclass(frozen=True, slots=True)
class EvaluationPreparationBatch:
    """Prepared eval children, one per assignment, and their run specs in assignment order."""

    prepared_by_child_id: dict[str, PreparedEvaluation]
    run_specs: list[RunSpec]


def evaluation_inputs(
    assignment: AssignmentEntry,
    *,
    cfg: CaseConfig,
    configs_dir: Path,
    settings: NeurallsSettings,
    models: TrainedModels,
) -> EvaluationInputs:
    """The files ``assignment``'s evaluation reads.

    Raises:
        FileNotFoundError: The job config or the dataset source's file does not exist.
        MissingEvaluationInputsError: The checkpoint, the fit record or the pinned split does
            not exist.
        InvalidFitRecordError: The fit record is malformed.
        ArchiveRootUnsetError: The checkpoint archive root is unset.
        StaleFitRecordError: The fit record is of another dataset, other data or another split,
            or the checkpoint is not the one it names or is not archived.
    """
    assignment_id = AssignmentId(assignment.id)
    job_config_path, data_source = _resolve_config_paths(assignment, configs_dir, cfg)
    dataset_dir = dataset_directory(data_source, settings)
    files = models.files(assignment_id)
    split_file = dataset_dir / SPLIT_FILENAME
    missing = tuple(
        path for path in (files.checkpoint, files.fit_record, split_file) if not path.exists()
    )
    if missing:
        raise MissingEvaluationInputsError(assignment_id, missing)
    recorded = require_current_model(trained_model(models, assignment_id, dataset_dir), settings)
    return EvaluationInputs(
        job_config_path=job_config_path,
        data_source=data_source,
        checkpoint=checkpoint_archive(settings).path(recorded.record.checkpoint),
        fit_record=files.fit_record,
        split_file=split_file,
    )


def _with_eval_runtime_dataset(
    settings: DlkitJobConfig,
    *,
    split_file: Path,
    checkpoint_path: Path,
    features: list[DataEntry],
    targets: list[DataEntry],
    dataset_format: str,
) -> DlkitJobConfig:
    contract = default_training_dataset_contract()
    settings = patch_runtime_dataset(
        settings,
        features=features,
        targets=targets,
        contract=contract,
    )
    settings = patch_dataloader_runtime(settings, dataset_format=dataset_format)
    return settings.patch(
        {
            "run": {"type": "predict"},
            "model": {"checkpoint": str(checkpoint_path)},
            "data": {
                "splits": {"filepath": split_file},
                "module": {
                    "name": "ArrayDataModule",
                    "module_path": "dlkit.engine.adapters.lightning.datamodules",
                },
            },
        }
    )


def _materialize_inference_settings(
    *,
    experiment_name: str,
    settings: NeurallsSettings,
    assignment: AssignmentEntry,
    output_root: Path,
    inputs: EvaluationInputs,
) -> InferenceJobConfig:
    runnable = load_assignment(
        job_config_path=inputs.job_config_path,
        data_source=inputs.data_source,
        neuralls_settings=settings,
        output_root=output_root,
        mode="inference",
        identity=AssignmentIdentity(
            assignment_id=assignment.id,
            dataset_registry_id=assignment.dataset_id,
            job_registry_id=assignment.job_id,
        ),
    )
    job_settings = load_dlkit_job(inputs.job_config_path, settings)
    contract = default_training_dataset_contract()
    arrays, features, targets = _load_and_prepare_data(job_settings, runnable.workspace, contract)
    eval_settings = _with_eval_runtime_dataset(
        job_settings,
        split_file=inputs.split_file,
        checkpoint_path=inputs.checkpoint,
        features=features,
        targets=targets,
        dataset_format=resolve_dataset_format(arrays),
    )
    eval_settings = eval_settings.patch({"experiment": {"name": experiment_name}})
    return _as_inference_job(eval_settings)


def _as_inference_job(settings: DlkitJobConfig) -> InferenceJobConfig:
    return InferenceJobConfig(
        run=settings.run,
        experiment=settings.experiment,
        model=settings.model,
        data=settings.data,
        training=getattr(settings, "training", None),
        search=getattr(settings, "search", None),
        tracking=settings.tracking,
        plots=settings.plots,
    )


def prepare_evaluation_settings(
    *,
    cfg: CaseConfig,
    configs_dir: Path,
    settings: NeurallsSettings,
    assignment: AssignmentEntry,
    presentation: TrainingPresentation,
    output_root: Path,
    experiment_name: str,
    tracking_store: TrackingStore,
    models: TrainedModels,
) -> PreparedEvaluation:
    """Resolve one assignment's checkpoint, split, and dlkit eval settings.

    Building a distinct InferenceJobConfig per assignment (vs. one settings
    object shared across the sweep) is what lets each child evaluate against
    the dataset it was actually trained on. Each child tracks to ``tracking_store``
    through its settings' ``tracking.uri``, the only store dlkit reads, and the
    sweep's parent run takes its tracking from the first child.

    Raises:
        Every error of `evaluation_inputs`.
    """
    inputs = evaluation_inputs(
        assignment, cfg=cfg, configs_dir=configs_dir, settings=settings, models=models
    )
    inference_settings = _materialize_inference_settings(
        experiment_name=experiment_name,
        settings=settings,
        assignment=assignment,
        output_root=output_root,
        inputs=inputs,
    )
    data_settings = inference_settings.data
    batch_size = (
        data_settings.batch_size if data_settings is not None else None
    ) or DEFAULT_EVAL_BATCH_SIZE
    inference_settings = inference_settings.patch(
        {
            "tracking": {"backend": "mlflow", "uri": tracking_store.uri},
            "data": {"batch_size": batch_size},
        }
    )
    return PreparedEvaluation(
        inference_settings=inference_settings,
        assignment=assignment,
        presentation=presentation,
        inputs=inputs,
        output_root=output_root,
    )


def to_eval_run_spec(prepared: PreparedEvaluation) -> RunSpec:
    """Build a dlkit multirun ``RunSpec`` for one already-prepared evaluation."""
    return RunSpec(
        id=prepared.assignment.id,
        label=render_training_label(prepared.presentation),
        settings=prepared.inference_settings,
        run_name=run_name_text(build_evaluation_run(prepared.presentation)),
    )


def prepare_eval_run_specs(
    *,
    assignments: list[AssignmentEntry],
    presentations: Mapping[str, TrainingPresentation],
    cfg: CaseConfig,
    configs_dir: Path,
    settings: NeurallsSettings,
    output_root: Path,
    experiment_name: str,
    tracking_store: TrackingStore,
    models: TrainedModels,
) -> EvaluationPreparationBatch:
    """Prepare every assignment's evaluation before any runs, so a missing input aborts them all.

    Raises:
        Every error of `prepare_evaluation_settings`.
    """
    prepared = [
        prepare_evaluation_settings(
            cfg=cfg,
            configs_dir=configs_dir,
            settings=settings,
            assignment=assignment,
            presentation=presentations[assignment.id],
            output_root=output_root,
            experiment_name=experiment_name,
            tracking_store=tracking_store,
            models=models,
        )
        for assignment in assignments
    ]
    return EvaluationPreparationBatch(
        prepared_by_child_id={item.assignment.id: item for item in prepared},
        run_specs=[to_eval_run_spec(item) for item in prepared],
    )
