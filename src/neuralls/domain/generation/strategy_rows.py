"""One strategy's generated training rows for one system, with row-kind classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import ValidationError

import neuralls.domain.generation.strategies  # noqa: F401  (registers every strategy)
from neuralls.shared.enum_codecs import encode_row_kind_array
from neuralls.shared.types import GenerationStrategyKind, SystemMatrix

from .batch_plan import ALL_SAMPLES
from .counts import resolve_strategy_counts
from .interfaces import (
    ArchiveData,
    ErrorTraceRows,
    GeneratedSamples,
    ResidualTraceRows,
    SolvedRows,
)
from .notices import SolveNotice
from .ports import ArchiveSource
from .runner import registered_config_type, run_generation
from .seeds import derive_strategy_seed
from .semantics import classify_strategy_row_kind
from .specs import MixtureSpec, SourceSpec
from .strategy_properties import _is_solution_archive


@dataclass(frozen=True, slots=True)
class _StrategyRows:
    """One strategy's training pairs on one system, in generation order.

    Attributes:
        rhs: Feature rows (the RHS, or the trace residuals), shape (rows, n).
        solutions: Target rows (the solutions, or the trace errors), shape (rows, n).
        row_kind_codes: Per-row ``RowKind`` codes, shape (rows,).
        notices: Outcomes the strategy reported while producing the rows.
    """

    rhs: np.ndarray
    solutions: np.ndarray
    row_kind_codes: np.ndarray
    notices: tuple[SolveNotice, ...] = ()


def _row_kind_codes(strategy_name: str, row_count: int) -> np.ndarray:
    """Classify each emitted row by the strategy that produced it."""
    if row_count == 0:
        return encode_row_kind_array([])
    base_kind = classify_strategy_row_kind(GenerationStrategyKind(strategy_name))
    return encode_row_kind_array([base_kind] * row_count)


def _rows_of(strategy_name: str, generated: GeneratedSamples) -> _StrategyRows:
    """The training pairs of one strategy result, whatever its row shape."""
    row_kind_codes = _row_kind_codes(strategy_name, generated.row_count)
    match generated:
        case ErrorTraceRows(error_traces=traces):
            return _StrategyRows(
                rhs=traces.residuals,  # r_k
                solutions=traces.errors,  # e_k = x_true - x_k
                row_kind_codes=row_kind_codes,
            )
        case ResidualTraceRows(residual_traces=traces):
            return _StrategyRows(
                rhs=traces.residuals,  # A e_k
                solutions=traces.solutions,  # e_k
                row_kind_codes=row_kind_codes,
            )
        case SolvedRows(rhs=rhs, solutions=solutions, notices=notices):
            return _StrategyRows(
                rhs=rhs, solutions=solutions, row_kind_codes=row_kind_codes, notices=notices
            )


def _strategy_options(mixture: MixtureSpec, strategy_name: str, count: int) -> dict[str, Any]:
    """The options ``strategy_name`` is validated and run with."""
    options = dict((mixture.strategy_overrides or {}).get(strategy_name, {}))
    options.setdefault("seed", derive_strategy_seed(mixture.seed, strategy_name))
    options["samples"] = count
    return options


def _invalid_options(strategy_name: str, error: ValidationError) -> ValueError:
    return ValueError(f"Invalid configuration for strategy '{strategy_name}': {error}")


def require_valid_options(source: SourceSpec, mixture: MixtureSpec) -> None:
    """Refuse a mixture whose strategies would refuse their options once they run.

    A solution archive strategy fed from the source's own solution file reads no options, so
    its missing glob is no error. An open-ended count is sized from files later
    (`binding_allocation.require_sized_counts` refuses one that cannot be), so any valid count
    stands in for it.

    Raises:
        ValueError: No strategy is active, or an active one's options are unknown, missing or
            out of range.
    """
    counts = resolve_strategy_counts(mixture.counts, mixture.mix, mixture.total)
    for name, count in counts.items():
        if source.solution_path is not None and _is_solution_archive(name):
            continue
        options = _strategy_options(mixture, name, 1 if count == ALL_SAMPLES else count)
        try:
            registered_config_type(name).model_validate(options)
        except ValidationError as error:
            raise _invalid_options(name, error) from error


def _generate_strategy_rows(
    A: SystemMatrix,
    mixture: MixtureSpec,
    strategy_name: str,
    count: int,
    *,
    archive_solutions: np.ndarray | None = None,
    archive_rhs: np.ndarray | None = None,
    single_rhs: np.ndarray | None = None,
    single_solution: np.ndarray | None = None,
    archive_source: ArchiveSource | None = None,
) -> _StrategyRows:
    """Run one strategy for ``count`` samples and return its pairs and row kinds.

    Args:
        A: System matrix the strategy solves against, shape (n, n).
        mixture: Strategy overrides, solver overrides and the seed the strategy seed derives from.
        strategy_name: Registered strategy to run.
        count: Sample budget passed to the strategy as its ``samples`` option.
        archive_solutions: Pre-computed solutions for archive-based generation.
        archive_rhs: Pre-computed RHS vectors for archive-based generation.
        single_rhs: Single RHS vector for single-RHS (trace) strategies.
        single_solution: Single pre-computed solution used as a one-row archive.
        archive_source: Lists and loads the archive files of archive-backed strategies.

    Returns:
        The strategy's rows and the notices it reported.

    Raises:
        ValueError: If the strategy configuration is invalid.
    """
    cfg = _strategy_options(mixture, strategy_name, count)

    effective_archive_solutions = archive_solutions
    if single_solution is not None and archive_solutions is None:
        effective_archive_solutions = single_solution.reshape(1, -1)

    archive_data: ArchiveData | None = None
    if effective_archive_solutions is not None:
        archive_data = ArchiveData(lhs=effective_archive_solutions, rhs=archive_rhs)

    # Pydantic (extra="forbid") will raise ValidationError on unknown keys — fail fast.
    try:
        generated = run_generation(
            strategy_name,
            A,
            cfg=cfg,
            solver=(
                mixture.solver_overrides.get(strategy_name) if mixture.solver_overrides else None
            ),
            archive_source=archive_source,
            archive=archive_data,
            single_rhs=single_rhs,
        )
    except ValidationError as e:
        raise _invalid_options(strategy_name, e) from e

    return _rows_of(strategy_name, generated)
