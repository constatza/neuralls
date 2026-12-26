"""Eval-only assignment workflow backed by DLKit checkpoint evaluation.

Each trained assignment is evaluated from its ``train-*`` stage's checkpoint on its dataset's
pinned split, as one dlkit multirun sweep logged to the session's tracking store. There is no
``eval-*`` stage: evaluation is a view, and any assignment that fails fails the batch.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from dlkit.common import ChildFailure, ChildSuccess
from dlkit.common.results import EvaluationResult
from dlkit.engine.workflows.multi_run import MultiRunSpec
from dlkit.interfaces.api import run_multirun_spec
from loguru import logger
from mlflow.tracking import MlflowClient

from neuralls.composition.assignments.assignment_subjects import (
    case_notation,
    training_presentations,
)
from neuralls.composition.assignments.evaluation_prepare import (
    EvaluationPreparationBatch,
    PreparedEvaluation,
    prepare_eval_run_specs,
)
from neuralls.composition.assignments.job_loader import is_pod_recipe
from neuralls.composition.comparison.config_assembler import dataset_directory
from neuralls.composition.generation.default_services import FS_SPLIT_STORE
from neuralls.composition.tracking.run_specs import (
    build_evaluation_tags,
    build_session_run_spec,
)
from neuralls.composition.tracking.services import MLFLOW_TRACKING, TrackingServices
from neuralls.domain.presentation.run_names import NamedRun, TrainingPresentation, training_dataset
from neuralls.domain.presentation.titles import ComparisonScopePresentation, session_title
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.models.experiments import (
    AssignmentEntry,
    CaseConfig,
)
from neuralls.platform.config.registry import resolve_assignment_binding
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.storage.dataset_hold import (
    DatasetChangedError,
    DatasetHold,
    hold_datasets,
)
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.platform.tracking.environment import scoped_mlflow_environment
from neuralls.platform.tracking.mlflow import (
    mlflow_environment,
    resolve_session_tracking,
    terminate_run,
)
from neuralls.platform.tracking.run_names import render_training_label, run_name_text
from neuralls.platform.tracking.runtime_environment import neuralls_revision
from neuralls.shared.constants import LF_NEWLINE
from neuralls.shared.types import AssignmentId

EVAL_OUTPUT_DIR_NAME = "eval"


@dataclass(frozen=True, slots=True)
class EvaluationRunResult:
    """Immutable result for one eval-only assignment run."""

    assignment_id: str
    presentation: TrainingPresentation
    evaluation_run_id: str | None
    metrics: dict[str, float]
    checkpoint: Path
    split_file: Path
    figures_dir: Path


@dataclass(frozen=True, slots=True)
class _EvaluationSweep:
    """What one eval sweep left: its parent run, each child evaluated and each that failed."""

    parent_run_id: str
    results: list[EvaluationRunResult]
    failed: tuple[AssignmentId, ...]


@dataclass(frozen=True, slots=True)
class EvaluationBatchResult:
    """Immutable result for a completed eval-only batch.

    Attributes:
        results: Each assignment evaluated, in assignment order.
        failed: Each assignment whose evaluation failed, or whose dataset was generated again
            during it.
        label_map: What each result's label and files are, logged with the batch.
        output_dir: Where each assignment's metrics and figures were saved.
        tracking_store: The session's tracking store.
        parent_run_id: The session's parent run.
    """

    results: list[EvaluationRunResult]
    failed: tuple[AssignmentId, ...]
    label_map: dict[str, dict[str, str | None]]
    output_dir: Path
    tracking_store: TrackingStore
    parent_run_id: str


def _sanitize_path_part(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return sanitized or "assignment"


def _make_label_map(
    results: Sequence[EvaluationRunResult],
) -> dict[str, dict[str, str | None]]:
    return {
        result.assignment_id: {
            "assignment_id": result.assignment_id,
            "assignment_label": render_training_label(result.presentation),
            "evaluation_run_id": result.evaluation_run_id,
            "checkpoint": str(result.checkpoint),
            "split_file": str(result.split_file),
        }
        for result in results
    }


def _save_eval_outputs(
    result: EvaluationResult,
    *,
    assignment_dir: Path,
) -> Path:
    metrics_dir = assignment_dir / "metrics"
    figures_dir = assignment_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "evaluation_metrics.json").write_text(
        json.dumps(result.metrics, indent=2, sort_keys=True),
        encoding="utf-8",
        newline=LF_NEWLINE,
    )
    for key, figure in result.figures.items():
        savefig = getattr(figure, "savefig", None)
        if callable(savefig):
            savefig(figures_dir / f"{_sanitize_path_part(key)}.png")
    return figures_dir


def _tag_evaluation_run(
    *,
    client: MlflowClient,
    run_id: str | None,
    prepared: PreparedEvaluation,
) -> None:
    """Set bookkeeping tags dlkit has no concept of on a completed eval run."""
    if run_id is None:
        return
    tags = build_evaluation_tags(
        assignment_id=prepared.assignment.id,
        presentation=prepared.presentation,
        checkpoint=prepared.inputs.checkpoint,
        split_file=prepared.inputs.split_file,
    ).as_mlflow_tags()
    for key, value in tags.items():
        client.set_tag(run_id, key, value)


def _finalize_eval_child(
    prepared: PreparedEvaluation,
    execution_result: object,
    client: MlflowClient,
) -> EvaluationRunResult:
    """Finalize one successful multirun child: save outputs, tag, and build the result."""
    result = cast(EvaluationResult, execution_result)
    assignment_dir = (
        prepared.output_root / EVAL_OUTPUT_DIR_NAME / _sanitize_path_part(prepared.assignment.id)
    )
    figures_dir = _save_eval_outputs(result, assignment_dir=assignment_dir)
    _tag_evaluation_run(client=client, run_id=result.mlflow_run_id, prepared=prepared)
    return EvaluationRunResult(
        assignment_id=prepared.assignment.id,
        presentation=prepared.presentation,
        evaluation_run_id=result.mlflow_run_id,
        metrics=dict(result.metrics),
        checkpoint=prepared.inputs.checkpoint,
        split_file=prepared.inputs.split_file,
        figures_dir=figures_dir,
    )


def _run_prepared_eval_sweep(
    *,
    preparation: EvaluationPreparationBatch,
    experiment_name: str,
    parent_run: NamedRun,
    parent_tags: dict[str, str],
    client: MlflowClient,
    store: TrackingStore,
    hold: DatasetHold,
) -> _EvaluationSweep:
    """Run every prepared child as one dlkit sweep; ``preparation`` holds at least one.

    A child whose dataset was generated again meanwhile fails: nothing of it is saved, and its
    run, which dlkit ended as finished, is failed in the tracking store.
    """
    sweep_result = run_multirun_spec(
        MultiRunSpec(
            experiment_name=experiment_name,
            parent_run_name=run_name_text(parent_run),
            parent_tags=parent_tags,
            failure_policy="continue",
            children=tuple(preparation.run_specs),
        )
    )
    results: list[EvaluationRunResult] = []
    failed: list[AssignmentId] = []
    for child_outcome in sweep_result.children:
        prepared = preparation.prepared_by_child_id[child_outcome.child_id]
        match child_outcome:
            case ChildSuccess(run_id=run_id):
                try:
                    hold.require_unchanged(prepared.inputs.dataset_dir)
                except DatasetChangedError as error:
                    failed.append(AssignmentId(prepared.assignment.id))
                    logger.error(
                        "{} failed: {}", render_training_label(prepared.presentation), error
                    )
                    if run_id is not None:
                        terminate_run(store=store, run_id=run_id, status="FAILED")
                    continue
                results.append(_finalize_eval_child(prepared, child_outcome.result, client))
            case ChildFailure():
                failed.append(AssignmentId(prepared.assignment.id))
                logger.error(
                    "{} failed: {}",
                    render_training_label(prepared.presentation),
                    child_outcome.message,
                )
    return _EvaluationSweep(sweep_result.parent_run_id, results, tuple(failed))


def _trained_assignments(
    assignments: list[AssignmentEntry],
    *,
    cfg: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
) -> list[AssignmentEntry]:
    """Leave POD recipe assignments out: the comparison fits them, so no checkpoint exists.

    Raises:
        ValueError: When every selected assignment is a POD recipe.
    """
    pod_ids = [
        assignment.id
        for assignment in assignments
        if is_pod_recipe(
            resolve_assignment_binding(cfg, config_dir, assignment).job_config_path, settings
        )
    ]
    if pod_ids:
        logger.info(
            "Not evaluating POD assignments {}: they are fitted inside the comparison.",
            ", ".join(pod_ids),
        )
    trained = [assignment for assignment in assignments if assignment.id not in pod_ids]
    if not trained:
        raise ValueError("No trained assignments to evaluate: POD assignments have no checkpoint.")
    return trained


def eval_batch(
    cfg: CaseConfig,
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    output_root: Path | None = None,
    assignment_ids: Sequence[str] | None = None,
    tracking: TrackingServices = MLFLOW_TRACKING,
) -> EvaluationBatchResult:
    """Evaluate selected assignments from one case config as one dlkit multirun sweep.

    Raises:
        CheckoutNotFoundError: The case config is in no git checkout.
        ValueError: An assignment id is unknown, or no selected assignment is trained.
        Every error of `hold_datasets`: another process is generating a dataset, or its last
            generation did not finish.
        Every error of `prepare_eval_run_specs`: a checkpoint or split does not exist.
    """
    configs_dir = case_config_path.config_dir
    selected_ids = set(assignment_ids or ())
    assignments = [
        assignment
        for assignment in cfg.assignments
        if not selected_ids or assignment.id in selected_ids
    ]
    missing_ids = sorted(selected_ids - {assignment.id for assignment in cfg.assignments})
    if missing_ids:
        raise ValueError(f"Unknown assignment ids for eval: {', '.join(missing_ids)}.")
    if not assignments:
        raise ValueError("No [[assignments]] entries found in case config.")
    assignments = _trained_assignments(
        assignments, cfg=cfg, config_dir=configs_dir, settings=settings
    )

    datasets = (
        dataset_directory(
            resolve_assignment_binding(cfg, configs_dir, assignment).data_source, settings
        )
        for assignment in assignments
    )
    with hold_datasets(datasets) as hold:
        return _evaluate_held(
            cfg, case_config_path, settings, output_root, assignments, tracking, hold
        )


def _evaluate_held(
    cfg: CaseConfig,
    case_config_path: CaseConfigPath,
    settings: NeurallsSettings,
    output_root: Path | None,
    assignments: list[AssignmentEntry],
    tracking: TrackingServices,
    hold: DatasetHold,
) -> EvaluationBatchResult:
    """`eval_batch` of the trained ``assignments``, their datasets held until all is saved."""
    configs_dir = case_config_path.config_dir
    presentations = training_presentations(
        cfg,
        config_dir=configs_dir,
        settings=settings,
        assignment_ids=[assignment.id for assignment in assignments],
        load_dataset=load_dataset_presentation,
        splits=FS_SPLIT_STORE,
    )
    base_output = output_root or settings.output_dir
    models = TrainedModels(
        case_config_path.key, settings.output_dir, find_checkout_root(case_config_path.path).path
    )
    store = resolve_session_tracking(settings).store
    experiment_name = case_config_path.key.experiment_name

    with scoped_mlflow_environment(mlflow_environment(store)):
        session_run, session_tags = build_session_run_spec(
            title=session_title(
                [
                    ComparisonScopePresentation(training_dataset(p.subject))
                    for p in presentations.values()
                ]
            ),
            notation=case_notation(cfg),
            case_config_path=case_config_path.path,
            config=case_config_path.key,
            phase="session_evaluation",
            revision=neuralls_revision(),
        )
        session_tag_map = dict(session_tags.as_mlflow_tags())

        preparation = prepare_eval_run_specs(
            assignments=assignments,
            presentations=presentations,
            cfg=cfg,
            configs_dir=configs_dir,
            settings=settings,
            output_root=base_output,
            experiment_name=experiment_name,
            tracking_store=store,
            models=models,
        )
        sweep = _run_prepared_eval_sweep(
            preparation=preparation,
            experiment_name=experiment_name,
            parent_run=session_run,
            parent_tags=session_tag_map,
            client=tracking.client(store),
            store=store,
            hold=hold,
        )
        terminate_run(
            store=store,
            run_id=sweep.parent_run_id,
            status="FAILED" if sweep.failed else "FINISHED",
        )

    return EvaluationBatchResult(
        results=sweep.results,
        failed=sweep.failed,
        label_map=_make_label_map(sweep.results),
        output_dir=base_output / EVAL_OUTPUT_DIR_NAME,
        tracking_store=store,
        parent_run_id=sweep.parent_run_id,
    )
