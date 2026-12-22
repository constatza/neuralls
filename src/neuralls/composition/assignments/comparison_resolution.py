"""Method specs of a comparison entry: its declared preconditioners and assignment methods."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from dlkit.infrastructure.config.job_config import (
    InferenceJobConfig,
    SearchJobConfig,
    TrainingJobConfig,
)

from neuralls.composition.assignments.assignment_subjects import (
    pod_spec_from_assignment,
    resolve_assignment_inputs,
)
from neuralls.composition.assignments.comparison_topology import ComparisonTopology
from neuralls.composition.assignments.presentation_preflight import (
    DatasetPresentationLoader,
)
from neuralls.composition.pipeline.rules import CheckpointMethodError
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import (
    AssignmentEntry,
    CaseConfig,
)
from neuralls.platform.config.models.pod_job import PODJobConfig
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    referenced_assignment_ids,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import AssignmentMethod
from neuralls.shared.types import AssignmentId, ComparisonRhsSourceKind


def existing_assignment_ids(specs: tuple[PreconditionerConfig, ...]) -> set[str]:
    """Return assignment ids already claimed by explicit checkpoint-bearing preconditioners."""
    return set(referenced_assignment_ids(specs))


def neural_specs_from_assignments(
    entries: Sequence[AssignmentEntry],
    claimed_ids: set[str],
    *,
    cfg: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
) -> list[PreconditionerConfig]:
    """Generate the preconditioner of every assignment no explicit preconditioner claims.

    Dispatches on each assignment's declared job kind: a POD recipe
    (`PODJobConfig`) yields a complete `AMGPreconditionerConfig` over the assignment's
    dataset, which the comparison fits once per method. A `train`/`search` job's method
    would load a trained checkpoint, which compare does not build; the case is refused
    before any work (`require_checkpoint_free_methods`), so reaching one here raises the
    same error. A future job kind adds one more dispatch branch here, not a new isinstance
    chain elsewhere.

    Args:
        entries: Assignment entries to convert.
        claimed_ids: Assignment ids already covered by explicit preconditioners.
        cfg: The assignments' owning case config, for job/dataset resolution.
        config_dir: Directory `cfg`'s registry paths resolve relative to.
        settings: Runtime settings used to load each assignment's job/dataset config.

    Returns:
        List of auto-generated preconditioner configs, one per unclaimed entry.

    Raises:
        CheckpointMethodError: An unclaimed assignment's job is not a POD recipe.
    """
    specs: list[PreconditionerConfig] = []
    for entry in entries:
        if entry.id in claimed_ids:
            continue
        inputs = resolve_assignment_inputs(entry, cfg=cfg, config_dir=config_dir, settings=settings)
        match inputs.job:
            case PODJobConfig() as job:
                specs.append(pod_spec_from_assignment(job, dataset_dir=inputs.dataset_dir))
            case TrainingJobConfig() | SearchJobConfig() | InferenceJobConfig():
                raise CheckpointMethodError(AssignmentMethod(AssignmentId(entry.id)))
            case _ as unreachable:
                assert_never(unreachable)
    return specs


@dataclass(frozen=True, slots=True)
class ComparisonResolutionContext:
    """Everything needed to prepare one comparison entry's methods.

    One instance is built once per `prepare_comparison_batch` call and threaded unchanged
    through `prepare_comparison_entry`, instead of each function separately re-declaring
    `topology`/`case_config_path`/`settings`/`master_cfg` as their own loose parameters.

    Attributes:
        load_dataset: Reads a dataset's presentation from its directory, so scope and
            POD method descriptions never touch a manifest directly.
        master_cfg: The already-loaded case config, when the caller has one
            in scope (the batch path) — avoids reloading it from
            `case_config_path` for every comparison entry. Standalone
            callers with no preloaded config leave this unset and pay one
            lazy reload.
    """

    topology: ComparisonTopology
    case_config_path: Path
    settings: NeurallsSettings
    load_dataset: DatasetPresentationLoader
    master_cfg: CaseConfig | None = None


def require_rhs_source_kind(cfg: ComparisonConfig) -> ComparisonRhsSourceKind:
    """Return the configured RHS source kind or fail with a focused error."""
    kind = cfg.general.data.rhs_source_kind
    if kind is None:
        raise ValueError("Comparison config must define rhs_source.")
    return kind
