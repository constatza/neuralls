"""Pydantic models for data configuration validation.

This module provides Pydantic models for validating data config TOML structure.
These models validate the structure of data generation/collection configuration files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from neuralls.domain.generation.plan import (
    GenerationPlan,
    StrategySpec,
    canonicalize_strategy_kind,
    plan_from_specs,
)
from neuralls.domain.generation.source_streams import EnumerateBy
from neuralls.domain.generation.strategy_configs import (
    EIGENVECTOR_STRATEGY_NAMES,
    require_which_supported_by_format,
)
from neuralls.platform.config.context import ConfigContext, expand_config_glob, expand_config_path
from neuralls.shared.constants import (
    DEFAULT_SPLIT_SEED,
    DEFAULT_SPLIT_TEST_RATIO,
    DEFAULT_SPLIT_VAL_RATIO,
    DEFAULT_WRITE_BATCH_SIZE,
)
from neuralls.shared.scientific_description.models import ValidatedLabel
from neuralls.shared.system_scaling import GershgorinScaling, SystemScaling
from neuralls.shared.types import (
    DatasetFormat,
    EigenvectorSelection,
    MatrixFormat,
    MatrixReplication,
    SparsityPattern,
)


class SourceConfig(BaseModel):
    """Validates [source] section from data config.

    Specifies source data locations for matrix and solution vectors.
    """

    type: Literal["rhs_archive", "generated", "solution_archive"] | None = Field(
        default=None,
        description="Source data type",
    )
    case_path: str | None = Field(
        default=None,
        description="Path to case directory",
    )
    matrix_file: str | None = Field(
        default=None,
        description="Matrix filename (relative to case_path)",
    )
    matrix_path: str | None = Field(
        default=None,
        description=(
            "Full path to one matrix file, or a glob pattern matching many. The glob may "
            "span multiple path segments and use '**' for recursive matching, e.g. "
            "'<raw_root>/*/K_ff.mtx' for a directory-per-sample layout with a constant "
            "leaf filename — the sample id is then derived from the matched directory "
            "name instead of the filename (see sample_id_regex)."
        ),
    )
    problem: str | None = Field(
        default=None,
        description=(
            "Short human-readable name of the problem the matrices come from, e.g. "
            "'Spectral 3D field'. Recorded in the dataset's scientific provenance and shown "
            "in labels; never derived from paths. Letters, digits, spaces, and hyphens only."
        ),
    )
    rhs_path: str | None = Field(
        default=None,
        description=(
            "Path to RHS vector files, or a glob pattern (same multi-segment/recursive "
            "support as matrix_path)."
        ),
    )
    rhs_pattern: str | None = Field(
        default=None,
        description="Glob pattern for RHS files",
    )
    solutions_path: str | None = Field(
        default=None,
        description="Path or glob pattern for solution vectors",
    )
    solution_path: str | None = Field(
        default=None,
        description=(
            "Path or glob pattern for per-matrix solution vectors used for solution binding "
            "(same multi-segment/recursive glob support as matrix_path). Each file is paired "
            "with its matrix by the same sample_id_regex/enumerate_by strategy. Distinct from "
            "solutions_path (which feeds the solution_archive strategy glob)."
        ),
    )
    sample_id_regex: str | None = Field(
        default=None,
        description=(
            "Regex used to extract sample IDs for source pairing. Matched against the "
            "filename stem, unless the glob's leaf (filename) segment is a constant literal "
            "(e.g. 'K_ff.mtx' in '*/K_ff.mtx') — then it is matched against the matched "
            "directory's name instead, since that is where the id-bearing wildcard is."
        ),
    )
    enumerate_by: EnumerateBy | None = Field(
        default=None,
        description=(
            "Sort glob-matched files by this criterion and assign sequential IDs (0, 1, 2, …). "
            "Use when filenames (or, for a directory-per-sample layout, directory names) carry "
            "no natural integer ID. NAME sorts lexicographically, which does not match numeric "
            "order past single digits ('10' < '2') — prefer sample_id_regex for numerically "
            "named directories/files. "
            "Mutually exclusive with sample_id_regex."
        ),
    )
    parameters_paths: tuple[str, ...] = Field(
        default=(),
        max_length=2,
        description=(
            "Glob patterns for per-matrix parameters files (max 2). "
            "Each path is paired with its matrix by the same sample_id_regex/enumerate_by strategy. "
            "Written to the dataset as parameters_0.zarr, parameters_1.zarr, …"
        ),
    )
    include_indices: tuple[int, ...] | None = Field(
        default=None,
        description=(
            "Restrict glob-matched matrix/parameters samples to exactly these sample IDs "
            "(as assigned by sample_id_regex/enumerate_by). Mutually exclusive with "
            "exclude_indices. Use to build a comparison/holdout dataset from a subset of a "
            "parametric matrix family."
        ),
    )
    exclude_indices: tuple[int, ...] = Field(
        default=(),
        description=(
            "Drop these sample IDs from glob-matched matrix/parameters samples before "
            "generation. Use to keep a parametric matrix family's held-out members out of "
            "training/POD-snapshot datasets. Mutually exclusive with include_indices."
        ),
    )

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("problem")
    @classmethod
    def _validate_problem_name(cls, value: str | None) -> str | None:
        """Reject a problem name that is not a plain human-readable label."""
        if value is not None:
            ValidatedLabel(value)
        return value

    @model_validator(mode="after")
    def _check_id_strategy_exclusivity(self) -> SourceConfig:
        """Raise when both sample_id_regex and enumerate_by are set."""
        if self.sample_id_regex is not None and self.enumerate_by is not None:
            raise ValueError(
                "sample_id_regex and enumerate_by are mutually exclusive: "
                "use one or the other, not both."
            )
        return self

    @model_validator(mode="after")
    def _check_index_filter_exclusivity(self) -> SourceConfig:
        """Raise when both include_indices and exclude_indices are set."""
        if self.include_indices is not None and self.exclude_indices:
            raise ValueError(
                "include_indices and exclude_indices are mutually exclusive: "
                "use one or the other, not both."
            )
        return self

    @field_validator("case_path", mode="before")
    @classmethod
    def _expand_plain_paths(cls, v: str | None, info: ValidationInfo) -> str | None:
        """Expand plain path placeholders and resolve to absolute paths.

        Args:
            v: Raw string value from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Anchored path string, or None if v is None.
        """
        if v is None or info.context is None:
            return v
        return expand_config_path(v, ConfigContext.from_pydantic_context(info.context))

    @field_validator(
        "rhs_path", "solutions_path", "rhs_pattern", "matrix_path", "solution_path", mode="before"
    )
    @classmethod
    def _expand_glob_paths(cls, v: str | None, info: ValidationInfo) -> str | None:
        """Expand glob path placeholders, preserving wildcard characters.

        Also handles plain paths without wildcards via fallback to expand_config_path.

        Args:
            v: Raw string value or glob expression from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Anchored path or glob expression, or None if v is None.
        """
        if v is None or info.context is None:
            return v
        return expand_config_glob(v, ConfigContext.from_pydantic_context(info.context))

    @field_validator("parameters_paths", mode="before")
    @classmethod
    def _expand_parameters_paths(cls, v: object, info: ValidationInfo) -> tuple[str, ...]:
        """Expand glob placeholders in each parameters path, preserving wildcards.

        Args:
            v: Raw sequence of path strings from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Tuple of resolved glob expressions.
        """
        items: tuple[str, ...] = tuple(str(p) for p in v) if isinstance(v, (list, tuple)) else ()
        if not items or info.context is None:
            return items
        ctx = ConfigContext.from_pydantic_context(info.context)
        return tuple(expand_config_glob(p, ctx) for p in items)


class StrategyConfig(BaseModel):
    """Validates [[generation.strategy]] entry from data config.

    Each strategy defines a data generation approach (e.g., residual_traces, solution_archive).
    """

    name: str = Field(
        ...,
        description="Strategy name (residuals, cg_errors, jacobi_probes, solution_archive, etc.)",
    )
    samples: int = Field(
        default=0,
        description="Number of samples to generate (-1 for all available)",
    )
    krylov_iters: int | None = Field(
        default=None,
        description="Number of Krylov iterations for krylov-based strategies",
        ge=1,
    )
    residual_iters: int | None = Field(
        default=None,
        description="Number of residual iterations for residual-based strategies",
        ge=1,
    )
    solutions_glob: str | None = Field(
        default=None,
        description="Glob pattern for solution vector files",
    )
    rhs_glob: str | None = Field(
        default=None,
        description="Glob pattern for RHS vector files",
    )

    model_config = ConfigDict(extra="allow", frozen=True)  # Allow strategy-specific parameters

    @field_validator("solutions_glob", "rhs_glob", mode="before")
    @classmethod
    def _expand_globs(cls, v: str | None, info: ValidationInfo) -> str | None:
        """Expand glob path placeholders, preserving wildcard characters.

        Args:
            v: Raw glob expression from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Glob expression with prefix resolved to absolute path, or None if v is None.
        """
        if v is None or info.context is None:
            return v
        return expand_config_glob(v, ConfigContext.from_pydantic_context(info.context))

    @model_validator(mode="before")
    @classmethod
    def _expand_extra_archive_paths(cls, data: object, info: ValidationInfo) -> object:
        """Expand extra rhs_path / solutions_path keys when strategy extras use them."""
        if not isinstance(data, dict) or info.context is None:
            return data
        expanded = dict(data)
        ctx = ConfigContext.from_pydantic_context(info.context)
        for key in ("rhs_path", "solutions_path"):
            value = expanded.get(key)
            if isinstance(value, str):
                expanded[key] = expand_config_glob(value, ctx)
        return expanded


class GenerationConfig(BaseModel):
    """Validates [generation] section from data config.

    Controls data generation/collection behavior and system scaling.
    """

    scaling: SystemScaling = Field(
        default_factory=GershgorinScaling,
        description="How each matrix and its archived RHS are scaled before generation.",
    )
    shuffle: bool = Field(
        default=True,
        description=(
            "Deprecated, no effect. Stored order is always generation order because "
            "dlkit shuffles the training loader every epoch. Setting true logs a warning."
        ),
    )
    seed: int = Field(
        default=42,
        description="Random seed for reproducibility",
    )
    replacement: bool = Field(
        default=False,
        description=(
            "Must be false. Multi-matrix generation overloads each matrix uniformly and "
            "archive strategies never reuse files, so replacement = true is rejected."
        ),
    )
    num_samples: int | None = Field(
        default=None,
        description="Total number of samples (legacy, use strategy.samples)",
        ge=1,
    )
    rhs_archive_glob: str | None = Field(
        default=None,
        description="Optional generation-level RHS archive glob",
    )
    cg_tolerance: float | None = Field(
        default=None,
        description="Optional generation-level CG tolerance override",
        gt=0.0,
    )
    cg_max_iters: int | None = Field(
        default=None,
        description="Optional generation-level CG iteration override",
        ge=1,
    )
    write_batch_size: int = Field(
        default=DEFAULT_WRITE_BATCH_SIZE,
        description="Rows generated and written per batch; bounds memory, never changes output",
        ge=1,
    )
    strategy: list[StrategyConfig] = Field(
        default_factory=list,
        description="List of generation strategies",
    )

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("replacement")
    @classmethod
    def _reject_replacement(cls, v: bool) -> bool:
        """Reject replacement = true: the uniform allocation rule replaces it."""
        if v:
            raise ValueError(
                "replacement = true is not supported: multi-matrix strategies are allocated "
                "uniformly across matrices and bindings, and archive strategies never reuse "
                "files. Remove the replacement setting."
            )
        return v

    @field_validator("rhs_archive_glob", mode="before")
    @classmethod
    def _expand_rhs_archive_glob(cls, v: str | None, info: ValidationInfo) -> str | None:
        """Expand generation-level RHS archive globs."""
        if v is None or info.context is None:
            return v
        return expand_config_glob(v, ConfigContext.from_pydantic_context(info.context))

    def plan(self) -> GenerationPlan:
        """The generation plan the ``[[generation.strategy]]`` entries declare.

        Each entry becomes a `StrategySpec` whose options are its fields other than ``name``
        and ``samples``, its own extra options included.

        Raises:
            ValueError: No strategy entry is declared.
        """
        if not self.strategy:
            raise ValueError(
                "Missing '[[generation.strategy]]' entries in config. "
                "Add at least one strategy with 'name' and 'samples' fields."
            )
        return plan_from_specs(
            [
                StrategySpec(
                    raw_name=entry.name,
                    kind=canonicalize_strategy_kind(entry.name),
                    samples=entry.samples,
                    options=entry.model_dump(
                        mode="python", exclude={"name", "samples"}, exclude_none=True
                    ),
                )
                for entry in self.strategy
            ]
        )


class OutputConfig(BaseModel):
    """Validates [output] section from data config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_dir: Path | None = Field(
        default=None,
        description="Output directory for generated data",
    )
    dataset_format: DatasetFormat = Field(
        default="hdf5",
        description="Dataset storage format ('zarr', 'npy', or 'hdf5')",
    )
    matrix_format: MatrixFormat = Field(
        default=MatrixFormat.CSR,
        description="System matrix storage format ('csr' or 'dense'); one format per dataset",
    )
    sparsity_pattern: SparsityPattern = Field(
        default=SparsityPattern.RAGGED,
        description=(
            "CSR sparsity pattern ('ragged' or 'shared'). 'shared' stores one pattern and data "
            "of shape (N, nnz), and rejects any matrix whose pattern differs from the first. "
            "'ragged' stores each matrix's own pattern."
        ),
    )
    matrix_replication: MatrixReplication = Field(
        default=MatrixReplication.ONE_PER_BINDING,
        description=(
            "Stored CSR matrix copies ('one_per_binding' or 'duplicate_per_sample'). "
            "'one_per_binding' stores each distinct matrix id once and the rows reference it "
            "through matrix_sample_index; 'duplicate_per_sample' stores one copy per row. CSR "
            "only, like sparsity_pattern: dense matrices stay one per row, because DLKit's dense "
            "matrix feature reads them row-aligned with the RHS."
        ),
    )
    # TODO: float32 unsupported at the generation level: the dtype is pinned to
    # "float64" here and in `domain/generation/sample_writer.py` (`FLOAT_DTYPE`) and the
    # generation strategies/providers. Widening it needs a dataset-identity change
    # (the dtype is part of what a generated dataset is), a matching reader path,
    # and agreement with the comparison and preconditioner precision settings.
    dtype: Literal["float64"] = Field(
        default="float64",
        description="Numeric dtype for persisted arrays",
    )

    def with_data_dir(self, data_dir: Path) -> OutputConfig:
        """Return a copy of this config with data_dir replaced.

        Args:
            data_dir: Absolute path to use as the new output directory.

        Returns:
            A new frozen OutputConfig with only data_dir replaced.
        """
        return self.model_copy(update={"data_dir": data_dir})

    @field_validator("data_dir", mode="before")
    @classmethod
    def _expand_data_dir(cls, v: object, info: ValidationInfo) -> object:
        """Expand data_dir placeholder and resolve to absolute path.

        Args:
            v: Raw value from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Anchored path string, or original value if not a string.
        """
        if v is None or info.context is None:
            return v
        if not isinstance(v, str):
            return v
        return expand_config_path(v, ConfigContext.from_pydantic_context(info.context))


class DataTestConfig(BaseModel):
    """Validates [test] section from data config.

    Optional section specifying test data locations.
    """

    solutions_path: str | None = Field(
        default=None,
        description="Path or glob pattern for test solution vectors",
    )
    rhs_path: str | None = Field(
        default=None,
        description="Path or glob pattern for test RHS vectors",
    )

    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("solutions_path", "rhs_path", mode="before")
    @classmethod
    def _expand_glob_paths(cls, v: str | None, info: ValidationInfo) -> str | None:
        """Expand glob path placeholders, preserving wildcard characters.

        Args:
            v: Raw glob expression from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Glob expression with prefix resolved to absolute path, or None if v is None.
        """
        if v is None or info.context is None:
            return v
        return expand_config_glob(v, ConfigContext.from_pydantic_context(info.context))


class SplitConfig(BaseModel):
    """Validates [split] section: the dataset's pinned train/validation/test partition.

    A multi-matrix dataset is split by matrix, so every row of a matrix lands in
    one fold; a single-matrix dataset is split by row. Ratios are fractions of
    matrices or rows respectively. Generation owns this decision: training and
    comparison only read the resulting `split.json`.
    """

    test_ratio: float = Field(default=DEFAULT_SPLIT_TEST_RATIO, ge=0.0, le=1.0)
    val_ratio: float = Field(default=DEFAULT_SPLIT_VAL_RATIO, ge=0.0, le=1.0)
    seed: int = DEFAULT_SPLIT_SEED

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _check_ratios_fit(self) -> SplitConfig:
        if self.test_ratio + self.val_ratio > 1.0:
            raise ValueError(
                f"test_ratio + val_ratio must be <= 1.0, got {self.test_ratio + self.val_ratio}."
            )
        return self


class DataConfigFile(BaseModel):
    """Complete data config TOML structure with validation.

    This model validates the top-level sections of a data configuration file
    used for data generation and collection workflows.
    """

    id: str = Field(
        ..., min_length=1, description="Stable dataset identifier (label, not identity)"
    )
    source: SourceConfig = Field(
        default_factory=SourceConfig,
        description="Source data locations",
    )
    generation: GenerationConfig = Field(
        default_factory=GenerationConfig,
        description="Data generation configuration",
    )
    output: OutputConfig = Field(
        default_factory=OutputConfig,
        description="Output paths configuration",
    )
    test: DataTestConfig = Field(
        default_factory=DataTestConfig,
        description="Test data configuration",
    )
    split: SplitConfig = Field(
        default_factory=SplitConfig,
        description=(
            "Pinned train/validation/test partition. It changes no generated byte; "
            "downstream stages key on the resulting split file."
        ),
    )

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _check_eigenvector_which_matches_format(self) -> DataConfigFile:
        """Reject eigenvector strategies whose selection the matrix format cannot serve.

        Checked here because the strategy `which` lives in `[[generation.strategy]]`
        while `matrix_format` lives in `[output]` of the same file.
        """
        which_adapter = TypeAdapter(EigenvectorSelection)
        for strategy in self.generation.strategy:
            if strategy.name not in EIGENVECTOR_STRATEGY_NAMES:
                continue
            extras = strategy.model_extra or {}
            which = which_adapter.validate_python(
                extras.get("which", EigenvectorSelection.SMALLEST)
            )
            require_which_supported_by_format(which, self.output.matrix_format)
        return self
