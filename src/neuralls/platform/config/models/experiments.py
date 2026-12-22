"""Pydantic models for the top-level case config."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import (
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    ValidationInfo,
    field_validator,
    model_validator,
)

from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceSetting,
)
from neuralls.platform.config.context import ConfigContext, expand_config_path
from neuralls.platform.config.models.comparison import ComparisonRhsSourceModel
from neuralls.platform.config.models.dataset_source import DatasetSourceField
from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.platform.config.models.id_generation import (
    _infer_assignment_id,
    _infer_comparison_id,
)
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.config.models.presentation import ScientificLabelsConfig
from neuralls.shared.constants import DEFAULT_ATOL, DEFAULT_M_MAX, DEFAULT_RTOL
from neuralls.shared.scientific_description.models import ValidatedLabel
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling, SystemScaling
from neuralls.shared.timing import TimingRepeatPolicy
from neuralls.shared.types import FitDeviceSetting, PreconditionerName


class SharedTrackingSettings(BaseModel):
    """Shared dlkit-native tracking settings from configs/tracking.toml [tracking] section.

    The store is per machine (the profile's ``tracking_uri``), never in this shared file,
    so an unknown key such as a stale ``uri`` fails validation instead of being ignored.

    Attributes:
        backend: dlkit tracking backend identifier ("mlflow" or "none").
    """

    model_config = ConfigDict(extra="forbid")

    backend: str = "mlflow"


class RegistryEntry(BaseModel):
    """Single registry entry with an explicit config path.

    Attributes:
        id: Stable lookup id used by the case config registry.
        path: Relative or absolute config path.
    """

    id: str = Field(..., min_length=1)
    path: Path

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("path", mode="before")
    @classmethod
    def _expand_path(cls, v: object, info: ValidationInfo) -> object:
        """Expand ${NEURALLS_*} placeholders and resolve to absolute path.

        Args:
            v: Raw value from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Anchored path string, or original value if not a string.
        """
        if info.context is None or not isinstance(v, str):
            return v

        return expand_config_path(v, ConfigContext.from_pydantic_context(info.context))


class DatasetEntry(BaseModel):
    """One ``[[datasets]]`` entry: where its dataset config is read from, under that config's id.

    The TOML names the source with ``path = ...`` or ``sweep = ..., value = ...``; the case
    loader parses those keys into ``source`` and fills ``id`` from the dataset config the
    source names, so the model holds only ``id`` and ``source``.

    Attributes:
        id: The ``id`` the dataset config declares; the case's lookup key for the dataset.
        source: The dataset config file, or the sweep spec member.
    """

    id: str = Field(..., min_length=1)
    source: DatasetSourceField

    model_config = ConfigDict(extra="forbid", frozen=True)


class JobEntry(RegistryEntry):
    """A job registry entry; ``architecture`` is its model name.

    Attributes:
        architecture: Short plain name of the network this job trains (e.g. ``"Graph Net"``),
            shown in comparison labels; a free-text training title belongs to the
            assignment's ``display_name``. Required only when the job feeds a neural comparison.
    """

    architecture: str | None = None

    @model_validator(mode="after")
    def _check_architecture_is_a_plain_name(self) -> JobEntry:
        """Reject an architecture that could not be shown in every render target."""
        if self.architecture is not None:
            try:
                ValidatedLabel(self.architecture)
            except ValueError as exc:
                raise ValueError(f"Job '{self.id}' architecture: {exc}") from exc
        return self

    @property
    def architecture_label(self) -> ValidatedLabel | None:
        """The architecture parsed into its validated form."""
        return None if self.architecture is None else ValidatedLabel(self.architecture)


class AssignmentEntry(BaseModel):
    """Single assignment entry from the ``[[assignments]]`` case table.

    An assignment pairs one job with one dataset — the intent "run this job
    on this dataset." Not to be confused with an MLflow Experiment (a bucket
    grouping many runs), which is named by the case config's path.

    Attributes:
        id: Stable assignment identifier.
        dataset_id: Dataset registry id.
        job_id: Job registry id.
        display_name: Optional human-facing label.
    """

    id: str = Field(..., min_length=1)
    dataset_id: str = Field(..., alias="dataset")
    job_id: str = Field(..., alias="job")
    display_name: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class CompareSettings(BaseModel):
    """What ``neuralls compare`` solves and times: the compare part of ``[comparison_baseline]``.

    Every field carries its own source-code default (``DEFAULT_RTOL`` and friends), so a case
    states only the fields it wants to diverge from the source default.

    Attributes:
        rtol: Relative convergence tolerance.
        atol: Absolute convergence tolerance.
        max_iterations: Maximum solver iterations.
        stopping_criterion: Convergence check strategy; only ``residual_norm`` (the
            solver's tolerance test) exists, so any other value is rejected at load.
        m_max: FCG orthogonalization window.
        system_scaling: How each test system is scaled; must equal the scaling a stored
            matrix dataset was generated with.
        rhs_scaling: Per-system RHS scaling applied after ``system_scaling``
            (``unit`` divides the RHS by its 2-norm).
        preconditioners: Classical preconditioner list (neural preconditioners are
            auto-generated from case assignments at runtime).
        timing: How often each preconditioner build and each solve is timed
            (``repeats``, ``warmup``, ``statistic``). Defaults to one discarded
            warm-up and the median of three timed runs (``TimingRepeatPolicy``);
            a case that needs cheap runs sets ``repeats = 1`` and ``warmup = 0``.
            Capped by ``MAX_TIMING_REPEATS``.
        fit_device: Device a POD basis is fitted and timed on (``auto``, ``cpu`` or ``cuda``);
            defaults to ``auto``: CUDA when a GPU is visible, else CPU. ``cuda`` fails at fit time when no GPU is visible.
    """

    rtol: float = Field(default=DEFAULT_RTOL, gt=0.0)
    atol: float = Field(default=DEFAULT_ATOL, ge=0.0)
    max_iterations: int = Field(default=100, ge=1)
    stopping_criterion: Literal["residual_norm"] = "residual_norm"
    m_max: int = Field(default=DEFAULT_M_MAX, ge=-1)
    system_scaling: SystemScaling = Field(default_factory=GershgorinScaling)
    rhs_scaling: RhsScaling = RhsScaling.NONE
    preconditioners: list[PreconditionerConfig] = Field(default_factory=list)
    timing: TimingRepeatPolicy = Field(default_factory=TimingRepeatPolicy)
    fit_device: FitDeviceSetting = FitDeviceSetting.AUTO
    model_config = ConfigDict(extra="forbid", frozen=True)


def _parse_reference(value: object) -> ReferenceSetting:
    """A method name, parsed once into the configured reference; absence is no reference."""
    match value:
        case ConfiguredReference() | NoReferenceConfigured():
            return value
        case None:
            return NoReferenceConfigured()
        case str() if value:
            return ConfiguredReference(PreconditionerName(value))
        case _:
            raise ValueError("reference_preconditioner must be a non-empty method name")


def _reference_name(setting: ReferenceSetting) -> str | None:
    match setting:
        case ConfiguredReference(name=name):
            return str(name)
        case NoReferenceConfigured():
            return None


ReferenceSettingField = Annotated[
    ReferenceSetting,
    PlainValidator(_parse_reference),
    PlainSerializer(_reference_name, return_type=str | None),
]
"""The report's reference: written as a method name, read as ``ReferenceSetting``."""


class ReportSettings(BaseModel):
    """How ``neuralls report`` reads a finished session: the report part of ``[comparison_baseline]``.

    Compare never reads it, so editing it never changes what compare solves or times.

    Attributes:
        reference_preconditioner: The method the paired views compare against, a non-empty
            method name; omitted means no paired reference report. It must name one of the
            case's methods, which the render and the report stage check before anything
            runs (``ReferenceNotAMethodError``). The report resolves it per system: on a system that no
            FINISHED method run of it planned, it is ``ReferenceUnavailable``; a reference
            whose setup failed or whose solve diverged on a system stays configured there
            and its pairs are censored.
        figure_style: Report figure layout (``label_rotation_deg`` of x-axis method
            labels; ``min_box_samples`` and ``min_violin_samples``, the sample sizes
            from which a distribution column gains a box and a violin). Complete defaults, so no case needs a
            ``[comparison_baseline.figure_style]`` table at all.
    """

    reference_preconditioner: ReferenceSettingField = Field(default_factory=NoReferenceConfigured)
    figure_style: FigureStyleConfig = Field(default_factory=FigureStyleConfig)
    model_config = ConfigDict(extra="forbid", frozen=True)


COMPARISON_BASELINE_TABLE = "comparison_baseline"
"""The case TOML table that holds the compare settings, the report settings and the notation."""
_COMPARE_PART = "compare"
_REPORT_PART = "report"
_PRESENTATION_KEY = "presentation"


class ComparisonBaselineNotATableError(ValueError):
    """``comparison_baseline`` is given as a value, not as a TOML table."""

    def __init__(self) -> None:
        super().__init__(f"[{COMPARISON_BASELINE_TABLE}] must be a table")


class UnknownComparisonBaselineKeysError(ValueError):
    """``[comparison_baseline]`` holds keys that are no compare, report or notation setting."""

    def __init__(self, unknown: list[str], valid: list[str]) -> None:
        self.unknown = unknown
        self.valid = valid
        super().__init__(
            f"[{COMPARISON_BASELINE_TABLE}] has unknown keys {unknown}; valid keys are {valid}"
        )


def _split_comparison_baseline(table: dict[str, object]) -> dict[str, object]:
    """Group the flat ``[comparison_baseline]`` keys into its compare, report and notation parts.

    Raises:
        UnknownComparisonBaselineKeysError: A key is no field of any part.
    """
    compare_keys = CompareSettings.model_fields.keys()
    report_keys = ReportSettings.model_fields.keys()
    unknown = sorted(table.keys() - compare_keys - report_keys - {_PRESENTATION_KEY})
    if unknown:
        raise UnknownComparisonBaselineKeysError(
            unknown, sorted({*compare_keys, *report_keys, _PRESENTATION_KEY})
        )
    parts: dict[str, object] = {
        _COMPARE_PART: {key: value for key, value in table.items() if key in compare_keys},
        _REPORT_PART: {key: value for key, value in table.items() if key in report_keys},
    }
    if _PRESENTATION_KEY in table:
        parts[_PRESENTATION_KEY] = table[_PRESENTATION_KEY]
    return parts


class ComparisonBaselineKeyClashError(ValueError):
    """Two parts of ``[comparison_baseline]`` would write the same key of the flat table.

    The table is flat, so one key can hold only one part's value: the other would be lost.

    Attributes:
        keys: The shared keys, sorted.
    """

    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        super().__init__(
            f"[{COMPARISON_BASELINE_TABLE}] parts share the keys {keys}; each key belongs to one"
        )


def comparison_baseline_table[V](
    compare: Mapping[str, V], report: Mapping[str, V], presentation: V
) -> dict[str, V]:
    """The flat ``[comparison_baseline]`` table that `_split_comparison_baseline` reads back.

    ``compare`` and ``report`` are the TOML forms of the two settings parts, ``presentation``
    the TOML form of the notation, written as the table's one sub-table.

    Raises:
        ComparisonBaselineKeyClashError: ``compare`` and ``report`` share a key, or either
            holds the notation's key.
    """
    shared = sorted((compare.keys() & report.keys()) | ({*compare, *report} & {_PRESENTATION_KEY}))
    if shared:
        raise ComparisonBaselineKeyClashError(shared)
    return {**compare, **report, _PRESENTATION_KEY: presentation}


class ComparisonDataBinding(BaseModel):
    """Fields shared by every comparison data-binding entry, sweep or not.

    Both ``ComparisonRegistryEntry`` (single-matrix dataset) and
    ``ComparisonSweepEntry`` (multi-matrix dataset) describe the same data binding — which
    matrix dataset and which RHS source. Sharing this base keeps those fields from drifting
    apart between the two shapes.

    Attributes:
        matrix_dataset: Dataset id (from ``[[datasets]]``) used as the test matrix.
        rhs_source: RHS source specification (`gaussian`, `sinusoidal`, raw file, or `dataset`), each optionally masked.
        rhs_count: How many RHS draws to solve per matrix.
        require_non_residual_rhs: Reject RHS rows flagged as solver-internal residuals.
        seed: Optional base seed; each planned system derives its own RHS seed from it.
        display_name: Optional human-facing label.
    """

    matrix_dataset: str
    rhs_source: ComparisonRhsSourceModel
    rhs_count: int = Field(default=1, ge=1)
    require_non_residual_rhs: bool = True
    seed: int | None = None
    display_name: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class ComparisonRegistryEntry(ComparisonDataBinding):
    """Comparison registry entry: one data binding under a stable id.

    The test matrix and RHS are identified by dataset IDs from the case
    ``[[datasets]]`` registry; solver parameters and preconditioners come from
    ``[comparison_baseline]``. The dataset must hold a single matrix (see
    ``ComparisonSweepEntry`` for multi-matrix datasets).

    Attributes:
        id: Stable comparison identifier.
    """

    id: str = Field(..., min_length=1)


class FractionSelector(BaseModel):
    """Randomly sample a fraction of a dataset's held-out matrices.

    ``p = 1.0`` selects every held-out matrix.
    """

    kind: Literal["fraction"] = "fraction"
    p: float = Field(..., gt=0.0, le=1.0)
    seed: int

    model_config = ConfigDict(extra="forbid", frozen=True)


class FirstNSelector(BaseModel):
    """Select the first ``n`` held-out matrices of a dataset, in ascending matrix-id order."""

    kind: Literal["first_n"] = "first_n"
    n: int = Field(..., gt=0)

    model_config = ConfigDict(extra="forbid", frozen=True)


type TestSetSelector = Annotated[
    FractionSelector | FirstNSelector,
    Field(discriminator="kind"),
]


class ComparisonSweepEntry(ComparisonDataBinding):
    """One sweep over a multi-matrix dataset's held-out matrices.

    A sweep entry never names a matrix itself — ``selector`` chooses among the
    matrices of whichever dataset's pinned test fold ``matrix_dataset``
    identifies, and the planner expands the entry into one system per
    (selected matrix, RHS draw).

    Attributes:
        selector: Which held-out matrices this sweep covers.
        id_prefix: Stem used to build each planned system's id, as
            ``f"{id_prefix}-{matrix_id}"`` (plus ``-{k}`` when ``rhs_count > 1``).
    """

    selector: TestSetSelector
    id_prefix: str = Field(..., min_length=1)


def _dedupe_ids(
    kind: str, entries: Sequence[RegistryEntry | DatasetEntry | ComparisonRegistryEntry]
) -> None:
    """Reject duplicate registry ids with a focused error."""
    counts = Counter(entry.id for entry in entries)
    duplicates = sorted(id_ for id_, count in counts.items() if count > 1)
    if duplicates:
        joined = ", ".join(duplicates)
        raise ValueError(f"Duplicate {kind} ids in case config: {joined}.")


def _dedupe_assignment_ids(entries: list[AssignmentEntry]) -> None:
    """Reject duplicate assignment ids with a focused error."""
    counts = Counter(entry.id for entry in entries)
    duplicates = sorted(id_ for id_, count in counts.items() if count > 1)
    if duplicates:
        joined = ", ".join(duplicates)
        raise ValueError(f"Duplicate assignment ids in case config: {joined}.")


def _registry_ids(entries: Sequence[RegistryEntry | DatasetEntry]) -> set[str]:
    """Return registry ids for fast membership checks."""
    return {entry.id for entry in entries}


class RegistryRef(StrEnum):
    """Which kind of entry names a registry id, and which registry the id must be in."""

    COMPARISON_DATASET = "comparison_dataset"
    SWEEP_DATASET = "sweep_dataset"
    ASSIGNMENT_DATASET = "assignment_dataset"
    ASSIGNMENT_JOB = "assignment_job"


class UndefinedRegistryRefError(ValueError):
    """An entry names a ``[[datasets]]`` or ``[[jobs]]`` id the case does not define.

    Attributes:
        reason: The kind of entry and the registry it names.
        entry: The naming entry's id (a sweep's ``id_prefix``).
        target: The undefined id.
    """

    def __init__(self, reason: RegistryRef, entry: str, target: str) -> None:
        self.reason = reason
        self.entry = entry
        self.target = target
        super().__init__(
            f"{_REF_OWNERS[reason]} '{entry}' references '{target}', but "
            f"{_REF_REGISTRIES[reason]} does not define it."
        )


_REF_OWNERS: Mapping[RegistryRef, str] = {
    RegistryRef.COMPARISON_DATASET: "Comparison",
    RegistryRef.SWEEP_DATASET: "Comparison sweep",
    RegistryRef.ASSIGNMENT_DATASET: "Assignment",
    RegistryRef.ASSIGNMENT_JOB: "Assignment",
}
_REF_REGISTRIES: Mapping[RegistryRef, str] = {
    RegistryRef.COMPARISON_DATASET: "[[datasets]]",
    RegistryRef.SWEEP_DATASET: "[[datasets]]",
    RegistryRef.ASSIGNMENT_DATASET: "[[datasets]]",
    RegistryRef.ASSIGNMENT_JOB: "[[jobs]]",
}


def _registry_refs(case: CaseConfig) -> Iterator[tuple[RegistryRef, str, str]]:
    """Every registry id the case's entries name: ``(reason, naming entry, named id)``."""
    for comparison in case.comparisons:
        yield RegistryRef.COMPARISON_DATASET, comparison.id, comparison.matrix_dataset
    for sweep in case.comparison_sweeps:
        yield RegistryRef.SWEEP_DATASET, sweep.id_prefix, sweep.matrix_dataset
    for assignment in case.assignments:
        yield RegistryRef.ASSIGNMENT_DATASET, assignment.id, assignment.dataset_id
        yield RegistryRef.ASSIGNMENT_JOB, assignment.id, assignment.job_id


def _validate_registry_refs(case: CaseConfig) -> None:
    """Reject an entry that names a dataset or job id the case does not define.

    Raises:
        UndefinedRegistryRefError: The first such reference.
    """
    defined = {
        RegistryRef.COMPARISON_DATASET: _registry_ids(case.datasets),
        RegistryRef.SWEEP_DATASET: _registry_ids(case.datasets),
        RegistryRef.ASSIGNMENT_DATASET: _registry_ids(case.datasets),
        RegistryRef.ASSIGNMENT_JOB: _registry_ids(case.jobs),
    }
    for reason, entry, target in _registry_refs(case):
        if target not in defined[reason]:
            raise UndefinedRegistryRefError(reason, entry, target)


class CaseConfig(BaseModel):
    """Top-level case configuration.

    Attributes:
        datasets: Dataset registry entries (training data + comparison reference data).
        jobs: Job registry entries.
        comparisons: Comparison registry entries with data binding.
        comparison_sweeps: Sweep entries, each expanded at batch time into
            many ``ComparisonRegistryEntry`` objects via a ``TestSetSelector``.
        assignments: Assignment entries referencing registry ids.
        compare: What compare solves and times, from ``[comparison_baseline]``; source
            defaults when the case has no such table.
        report: The report's reference and figure layout, from ``[comparison_baseline]``.
        presentation: Scientific-label notation (target: plain/mathtext/latex, symbol
            overrides) of every name and label the case's train, eval, compare and report
            render, from ``[comparison_baseline.presentation]``. Complete defaults, so no
            case needs the table.
    """

    datasets: list[DatasetEntry] = Field(default_factory=list)
    jobs: list[JobEntry] = Field(default_factory=list)
    comparisons: list[ComparisonRegistryEntry] = Field(default_factory=list)
    comparison_sweeps: list[ComparisonSweepEntry] = Field(default_factory=list)
    assignments: list[AssignmentEntry] = Field(default_factory=list)
    compare: CompareSettings = Field(
        default_factory=CompareSettings,
        validation_alias=AliasPath(COMPARISON_BASELINE_TABLE, _COMPARE_PART),
    )
    report: ReportSettings = Field(
        default_factory=ReportSettings,
        validation_alias=AliasPath(COMPARISON_BASELINE_TABLE, _REPORT_PART),
    )
    presentation: ScientificLabelsConfig = Field(
        default_factory=ScientificLabelsConfig,
        validation_alias=AliasPath(COMPARISON_BASELINE_TABLE, _PRESENTATION_KEY),
    )

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _group_comparison_baseline(cls, data: object) -> object:
        """Group the flat ``[comparison_baseline]`` table into the parts its fields read.

        The fields read only from that table, so it stays the one TOML spelling of them.

        Raises:
            ComparisonBaselineNotATableError: ``comparison_baseline`` is not a table.
            UnknownComparisonBaselineKeysError: The table holds a key no part reads.
        """
        if not isinstance(data, dict):
            return data
        raw = cast("dict[str, object]", data)
        if COMPARISON_BASELINE_TABLE not in raw:
            return data
        table = raw[COMPARISON_BASELINE_TABLE]
        if not isinstance(table, dict):
            raise ComparisonBaselineNotATableError
        return {
            **raw,
            COMPARISON_BASELINE_TABLE: _split_comparison_baseline(cast("dict[str, object]", table)),
        }

    @model_validator(mode="before")
    @classmethod
    def _auto_fill_ids_and_display_names(cls, data: object) -> object:
        """Auto-generate missing ids before child validation.

        A missing ``display_name`` stays absent: it is an explicit editorial title or
        nothing, never a label rebuilt from registry ids.

        Args:
            data: Raw input dict (or other type, passed through unchanged).

        Returns:
            The mutated dict with any missing id fields filled in,
            or the original data if it is not a dict.

        Raises:
            ValueError: If any inferred or user-supplied id contains invalid characters,
                or if a display_name cannot be slugified into a valid id.
        """
        if not isinstance(data, dict):
            return data
        raw = cast("dict[str, object]", data)

        assignments: list[object] = cast("list[object]", raw.get("assignments", []))
        comparisons: list[object] = cast("list[object]", raw.get("comparisons", []))

        for assignment in assignments:
            if not isinstance(assignment, dict):
                continue
            assignment_dict = cast("dict[str, object]", assignment)
            dataset_id = str(assignment_dict.get("dataset") or "")
            job_id = str(assignment_dict.get("job") or "")
            raw_id = assignment_dict.get("id")
            raw_dn = assignment_dict.get("display_name")
            user_id = str(raw_id).strip() if isinstance(raw_id, str) else None
            user_id = user_id or None
            user_dn = str(raw_dn).strip() if isinstance(raw_dn, str) else None
            user_dn = user_dn or None

            assignment_dict["id"] = _infer_assignment_id(dataset_id, job_id, user_id, user_dn)

        for comp in comparisons:
            if not isinstance(comp, dict):
                continue
            comp_dict = cast("dict[str, object]", comp)
            matrix_id = str(comp_dict.get("matrix_dataset") or "")
            rhs_source = comp_dict.get("rhs_source")
            rhs_kind = rhs_source.get("kind") if isinstance(rhs_source, dict) else None
            rhs_id = str(rhs_kind or "")
            # A masked source is a different problem from the unmasked one of the
            # same kind, so entries declaring both must not collide on one id.
            mask = rhs_source.get("mask") if isinstance(rhs_source, dict) else None
            if isinstance(mask, dict) and mask.get("kind") != "none":
                rhs_id = f"{rhs_id}-masked"
            raw_id = comp_dict.get("id")
            raw_dn = comp_dict.get("display_name")
            user_id = str(raw_id).strip() if isinstance(raw_id, str) else None
            user_id = user_id or None
            user_dn = str(raw_dn).strip() if isinstance(raw_dn, str) else None
            user_dn = user_dn or None

            comp_dict["id"] = _infer_comparison_id(matrix_id, rhs_id, user_id, user_dn)

        return data

    @model_validator(mode="after")
    def validate_unique_ids(self) -> CaseConfig:
        """Reject duplicate ids and validate all cross-registry references."""
        _dedupe_ids("dataset registry", self.datasets)
        _dedupe_ids("job registry", self.jobs)
        _dedupe_ids("comparison registry", self.comparisons)
        _dedupe_assignment_ids(self.assignments)
        _validate_registry_refs(self)
        return self
