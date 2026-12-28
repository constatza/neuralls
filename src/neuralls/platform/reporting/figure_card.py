"""The figure card: one TOML document beside each figure holding what produced it.

A card is the single record of a figure's parameters (solver tolerances, methods drawn,
failure treatment, population) and of the stored artifacts its numbers came from. The
figure index only lists cards; it never repeats their parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, assert_never

import tomli_w

from neuralls.domain.benchmarking.scaling import (
    SeriesSlope,
    missing_point_fields,
    slope_fields,
)
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceFailed,
    ReferenceNotRun,
    ReferenceSelection,
    ReferenceUnavailable,
    ReferenceUnavailableCause,
)
from neuralls.domain.benchmarking.uncertainty import (
    MIN_INTERVAL_MATRICES,
    BootstrapKind,
    ClusterBootstrap,
    TooFewMatrices,
)
from neuralls.domain.presentation.methods import ConfiguredMethodPresentation
from neuralls.domain.presentation.recipes import render_recipe
from neuralls.domain.solver.models.figure_scope import render_figure_scope
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.reporting.cohorts import (
    Cohort,
    MixtureCohort,
    WholeGroup,
    mixture_label,
)
from neuralls.platform.reporting.figure_evidence import (
    SINGLE_REPEAT_WARNING,
    FigureInterval,
    FigureTimingEvidence,
    MethodInterval,
    NoSharedSetup,
    NotDrawnByKind,
    NoTimingEvidence,
    PerMethodIntervals,
    PerPairIntervals,
    SetupSharedOverRhs,
    SetupSharing,
    TimingEvidence,
    TimingRepeats,
)
from neuralls.platform.reporting.figure_formats import figure_files
from neuralls.platform.reporting.figure_metadata import (
    CARD_PROFILE,
    FigureMetadata,
    FigureTable,
    GroupFigureMetadata,
    MethodFigureMetadata,
    NoSizeReference,
    NoTable,
    PowerLawReference,
    ReferenceSelectionKind,
    ReferenceUnavailableCauseKind,
    ScalingFigureMetadata,
    SharedTable,
    SiblingTable,
    SizeReference,
)
from neuralls.platform.reporting.figure_planning import table_of
from neuralls.platform.storage.facts_codec import (
    encode_figure_scope,
    encode_method_presentation,
    encode_recipe,
)
from neuralls.shared.rhs_recipe import RhsRecipe, recipe_key
from neuralls.shared.runtime_environment import (
    MachineEnvironment,
    encode_machine,
    encode_revision,
)
from neuralls.shared.scientific_description.catalog import SEED
from neuralls.shared.scientific_description.models import IntegerFact
from neuralls.shared.scientific_description.policy import NotationPolicy, RenderTarget
from neuralls.shared.types import DatasetId

CARD_SUFFIX = ".toml"
"""A card shares its figure's stem and directory; only the suffix differs."""


@dataclass(frozen=True, slots=True)
class FigureCard:
    """Everything recorded about one figure, validated at construction.

    Attributes:
        stem: File stem shared by the figure's files, one per figure format.
        title: The figure's fixed editorial title.
        scope_display: What the figure covers, as plain text: the scope of an experiment's
            figure, the analysis and its sizes of a scaling figure.
        metadata: The scientific context the figure was drawn with; its ``sources`` (or, for
            a scaling figure, its ``points``) name what the figure was computed from, by path
            and digest.
        environment: The device, CPU, threads and library build every method of the figure
            was timed on.
    """

    stem: str
    title: str
    scope_display: str
    metadata: FigureMetadata
    environment: MachineEnvironment

    def __post_init__(self) -> None:
        """Require a file stem."""
        if not self.stem or Path(self.stem).name != self.stem:
            raise ValueError("figure card must name its files by a stem without directories")

    @property
    def files(self) -> tuple[str, ...]:
        """The figure's files, one per figure format."""
        return figure_files(self.stem)

    @property
    def table(self) -> FigureTable:
        """The plotted table beside the figure, decided by the figure's kind alone."""
        return table_of(self.stem, self.metadata.kind)


def build_figure_card(
    stem: str,
    title: str,
    metadata: FigureMetadata,
    *,
    environment: MachineEnvironment,
    notation: NotationPolicy,
) -> FigureCard:
    """The card of the figure with file stem ``stem``, rendering its scope as plain text."""
    plain = replace(notation, target=RenderTarget.PLAIN)
    match metadata:
        case GroupFigureMetadata(scope=scope) | MethodFigureMetadata(scope=scope):
            scope_display = render_figure_scope(scope, CARD_PROFILE, plain).text
        case ScalingFigureMetadata(analysis=analysis, recipe=recipe, points=points):
            sizes = ", ".join(str(point.n_dofs) for point in points)
            rhs = render_recipe(recipe, CARD_PROFILE, plain)
            scope_display = f"scaling analysis '{analysis}' over n = {sizes}, RHS {rhs}"
        case unreachable:
            assert_never(unreachable)
    return FigureCard(
        stem=stem,
        title=title,
        scope_display=scope_display,
        metadata=metadata,
        environment=environment,
    )


def card_name(stem: str) -> str:
    """The file name of the card that sits beside the figure with file stem ``stem``."""
    return f"{stem}{CARD_SUFFIX}"


def _encode_solver_context(context: SolverTimingContext) -> dict[str, Any]:
    """One ``[[parameters]]`` table: the scalings become a TOML table and a string."""
    return {
        **asdict(context),
        "system_scaling": context.system_scaling.model_dump(mode="json"),
        "rhs_scaling": context.rhs_scaling.value,
    }


def _encode_reference(reference: ReferenceSelection) -> dict[str, Any]:
    match reference:
        case ConfiguredReference(name=name):
            return {"selection": ReferenceSelectionKind.CONFIGURED.value, "method_id": str(name)}
        case NoReferenceConfigured():
            return {"selection": ReferenceSelectionKind.NONE.value}
        case ReferenceUnavailable(name=name, cause=cause):
            return {
                "selection": ReferenceSelectionKind.UNAVAILABLE.value,
                "method_id": str(name),
                **_encode_unavailable_cause(cause),
            }
        case unreachable:
            assert_never(unreachable)


def _encode_unavailable_cause(cause: ReferenceUnavailableCause) -> dict[str, str]:
    """The cause's typed fields plus the sentence a reader of the card sees."""
    match cause:
        case ReferenceFailed(exception_type=exception_type, reason=reason):
            return {
                "cause": ReferenceUnavailableCauseKind.FAILED.value,
                "exception_type": exception_type,
                "reason": reason,
            }
        case ReferenceNotRun():
            return {
                "cause": ReferenceUnavailableCauseKind.NOT_RUN.value,
                "reason": (
                    "the reference has no completed result planning every system of the figure"
                ),
            }
        case unreachable:
            assert_never(unreachable)


class FigureIntervalKind(StrEnum):
    """The card's name for whether a figure draws intervals."""

    PER_METHOD = "per_method"
    PER_METHOD_PAIR = "per_method_pair"
    NOT_DRAWN_BY_KIND = "not_drawn_by_kind"


class MethodIntervalKind(StrEnum):
    """The card's name for one method's interval, or the reason it has none."""

    MATRIX_CLUSTER_BOOTSTRAP = BootstrapKind.MATRIX_CLUSTER.value
    TWO_LEVEL_BOOTSTRAP = BootstrapKind.TWO_LEVEL.value
    TOO_FEW_MATRICES = "too_few_matrices"


_REFERENCE_METHOD = "reference_method"
"""The compared method of a ``[[interval.pairs]]`` entry, beside a method entry's fields."""


def _encode_interval(interval: FigureInterval) -> dict[str, Any]:
    match interval:
        case NotDrawnByKind():
            return {"kind": FigureIntervalKind.NOT_DRAWN_BY_KIND.value}
        case PerMethodIntervals(methods=methods):
            return {
                "kind": FigureIntervalKind.PER_METHOD.value,
                "methods": [_encode_method_interval(entry) for entry in methods],
            }
        case PerPairIntervals(pairs=pairs):
            return {
                "kind": FigureIntervalKind.PER_METHOD_PAIR.value,
                "pairs": [
                    _encode_method_interval(MethodInterval(entry.method, entry.interval))
                    | {_REFERENCE_METHOD: entry.reference_method}
                    for entry in pairs
                ],
            }
        case unreachable:
            assert_never(unreachable)


def _encode_method_interval(entry: MethodInterval) -> dict[str, Any]:
    match entry.interval:
        case TooFewMatrices(matrices=matrices):
            return {
                "method": entry.method,
                "kind": MethodIntervalKind.TOO_FEW_MATRICES.value,
                "matrices": matrices,
                "minimum": MIN_INTERVAL_MATRICES,
            }
        case ClusterBootstrap(kind=kind, matrices=matrices, level=level, resamples=resamples):
            return {
                "method": entry.method,
                "kind": kind.value,
                "resampled": kind.description,
                "matrices": matrices,
                "level": level,
                "resamples": resamples,
            }
        case unreachable:
            assert_never(unreachable)


def _encode_cohort(
    cohort: Cohort, recipes: tuple[RhsRecipe, ...], dataset_ids: tuple[DatasetId, ...]
) -> dict[str, Any]:
    """A pooled figure names its mixture by its recipes' keys and matrix sets; a class needs none."""
    match cohort:
        case WholeGroup():
            return {}
        case MixtureCohort():
            return {"cohort": _mixture_label(recipes, dataset_ids)}
        case unreachable:
            assert_never(unreachable)


def _mixture_label(recipes: tuple[RhsRecipe, ...], dataset_ids: tuple[DatasetId, ...]) -> str:
    return mixture_label([recipe_key(recipe) for recipe in recipes], len(dataset_ids))


def _encode_setup_sharing(sharing: SetupSharing) -> dict[str, Any]:
    match sharing:
        case NoSharedSetup():
            return {}
        case SetupSharedOverRhs(rhs_counts=rhs_counts):
            return {"r_m": list(rhs_counts)}
        case unreachable:
            assert_never(unreachable)


def _encode_timing(timing: FigureTimingEvidence) -> dict[str, Any]:
    match timing:
        case NoTimingEvidence():
            return {}
        case TimingEvidence(spreads=spreads, repeats=repeats):
            table = {
                str(spread.method): {
                    "median_spread": spread.median_spread,
                    "n_diverged": spread.n_diverged,
                }
                for spread in spreads
            }
            match repeats:
                case TimingRepeats.REPEATED:
                    return {"timing_spread": table}
                case TimingRepeats.SINGLE:
                    return {"timing_spread": table, "timing_warning": SINGLE_REPEAT_WARNING}
                case unreachable:
                    assert_never(unreachable)
        case unreachable:
            assert_never(unreachable)


def _group_payload(metadata: GroupFigureMetadata) -> dict[str, Any]:
    """The fields only a group figure records: what it summarizes and the evidence under it."""
    return {
        "failure_treatment": metadata.failure_treatment.value,
        **_encode_cohort(metadata.cohort, metadata.recipes, metadata.dataset_ids),
        "metric": metadata.metric.value,
        "population": metadata.population.value,
        "statistic": metadata.statistic.value,
        "outcome_counts": {
            str(counts.method): {outcome.value: n for outcome, n in counts.counts.items()}
            for counts in metadata.outcome_counts
        },
        "interval": _encode_interval(metadata.interval),
        **_encode_setup_sharing(metadata.setup_sharing),
        **_encode_timing(metadata.timing),
        "excluded_zero_best": metadata.excluded_zero_best,
    }


class SizeReferenceKind(StrEnum):
    """The card's name for the reference line of a scaling figure."""

    NONE = "none"
    POWER_LAW = "power_law"


def _encode_size_reference(reference: SizeReference) -> dict[str, Any]:
    match reference:
        case NoSizeReference():
            return {"kind": SizeReferenceKind.NONE.value}
        case PowerLawReference(exponent=exponent):
            return {"kind": SizeReferenceKind.POWER_LAW.value, "exponent": exponent}
        case unreachable:
            assert_never(unreachable)


def _encode_slope(slope: SeriesSlope) -> dict[str, Any]:
    return {"metric": slope.metric.value, **slope_fields(slope.fit), "n_sizes": slope.n_sizes}


def _experiment_payload(
    card: FigureCard, metadata: GroupFigureMetadata | MethodFigureMetadata
) -> dict[str, Any]:
    """The card of a figure of one experiment's report: its scope, methods and result sources."""
    payload: dict[str, Any] = {
        "stem": card.stem,
        "files": list(card.files),
        "kind": metadata.kind.value,
        "title": card.title,
        "metric_definition": metadata.metric_definition,
        "level": metadata.report_level.value,
        "aggregation_rule": metadata.aggregation_rule.value,
        "timing_policy": metadata.timing_policy.value,
        "scope": {**encode_figure_scope(metadata.scope), "display": card.scope_display},
        "methods": [
            {
                "method_id": str(method.method_id),
                "config_digest": method.config_digest,
                "presentation": encode_method_presentation(method.presentation),
                **_setup_seed(method.presentation),
            }
            for method in metadata.methods
        ],
        "counts": {
            "n_matrices": metadata.n_matrices,
            "n_planned_rhs": metadata.n_planned_rhs,
            "dataset_ids": [str(dataset) for dataset in metadata.dataset_ids],
            "recipes": [encode_recipe(recipe) for recipe in metadata.recipes],
            "recipe_counts": list(metadata.recipe_counts),
            "recipe_weights": list(metadata.recipe_weights),
        },
        "reference": _encode_reference(metadata.reference_selection),
        "parameters": [_encode_solver_context(context) for context in metadata.solver_contexts],
        "source": {
            "environment": encode_machine(card.environment),
            "methods": {
                str(source.method): {
                    "path": source.result.path.as_posix(),
                    "digest": source.result.digest,
                    "artifact_paths": list(source.artifact_paths),
                }
                for source in metadata.sources
            },
            "revisions": {
                str(source.method): encode_revision(source.result.revision)
                for source in metadata.sources
            },
        },
    }
    match metadata:
        case GroupFigureMetadata():
            payload.update(_group_payload(metadata))
        case MethodFigureMetadata():
            pass
        case unreachable:
            assert_never(unreachable)
    return payload


def _scaling_payload(card: FigureCard, metadata: ScalingFigureMetadata) -> dict[str, Any]:
    """The card of a scaling figure: what it draws, and the evidence and reports under it.

    Each series carries its fitted exponents, or why it has none, and the points that hold
    the class but no value of it, each with the reason; each point carries its matrix set and
    its system count of the figure's right-hand-side class, so sizes that planned different
    numbers of systems show; and each point's report is cited by its path and the digests of
    the files read.
    """
    return {
        "stem": card.stem,
        "files": list(card.files),
        "kind": metadata.kind.value,
        "title": card.title,
        "metric_definition": metadata.metric_definition,
        "level": metadata.report_level.value,
        "analysis": str(metadata.analysis),
        "recipe": encode_recipe(metadata.recipe),
        "metrics": [metric.value for metric in metadata.metrics],
        "statistic": metadata.statistic.value,
        "reference_line": _encode_size_reference(metadata.reference),
        "scope": {"display": card.scope_display},
        "series": [
            {
                "series": series.series,
                "presentation": encode_method_presentation(series.presentation),
                "missing_points": missing_point_fields(series.missing),
                "slopes": [
                    _encode_slope(slope)
                    for slope in metadata.slopes
                    if slope.series == series.series
                ],
            }
            for series in metadata.series
        ],
        "points": [
            {
                "point": index,
                "experiment": str(point.experiment),
                "matrix_set": str(point.matrix_set),
                "n_dofs": point.n_dofs,
                "n_systems": point.n_systems,
            }
            for index, point in enumerate(metadata.points)
        ],
        "source": {
            "environment": encode_machine(card.environment),
            "reports": {
                str(point.experiment): {
                    "path": point.report.as_posix(),
                    "files": {cited.name: cited.digest for cited in point.files},
                }
                for point in metadata.points
            },
        },
    }


def card_payload(card: FigureCard) -> dict[str, Any]:
    """The card as TOML-ready data: structure, typed values and the rendered scope text."""
    match card.metadata:
        case GroupFigureMetadata() | MethodFigureMetadata() as metadata:
            payload = _experiment_payload(card, metadata)
        case ScalingFigureMetadata() as metadata:
            payload = _scaling_payload(card, metadata)
        case unreachable:
            assert_never(unreachable)
    match card.table:
        case SiblingTable(name=name, kind=kind):
            payload["table"] = name
            payload["table_kind"] = kind.value
        case SharedTable(name=name):
            payload["table"] = name
        case NoTable():
            pass
        case unreachable:
            assert_never(unreachable)
    return payload


def _setup_seed(presentation: ConfiguredMethodPresentation) -> dict[str, str]:
    """How a seeded method's setups were seeded: per matrix, from its configured seed.

    The configured seed stays the method's identity and fact; each matrix's setup is built with
    a seed derived from it and the matrix (``setup_config_for_matrix``), which the card states so
    the fact is not read as the seed of every setup.
    """
    description = presentation.method
    for fact in (*description.facts, *description.context_facts):
        match fact:
            case IntegerFact(key=key, value=seed) if key == SEED:
                return {"setup_seed": f"derived per matrix from seed s = {seed}"}
            case _:
                continue
    return {}


def write_figure_card(path: Path, card: FigureCard) -> None:
    """Write ``card`` as TOML; the output is a deterministic function of the card."""
    path.write_bytes(tomli_w.dumps(card_payload(card)).encode("utf-8"))
