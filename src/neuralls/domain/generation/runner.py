"""Registry and dispatcher for generation strategies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast, overload

import numpy as np

from neuralls.shared.types import SystemMatrix

from .interfaces import (
    ArchiveData,
    ArchiveGenerationStrategy,
    FinalIterateSolverCallable,
    GeneratedSamples,
    MatrixGenerationStrategy,
    SingleRhsGenerationStrategy,
)
from .ports import ArchiveSource
from .strategy_configs import BaseStrategyConfig


@dataclass(frozen=True, slots=True)
class MatrixStrategyRegistration:
    """Registered strategy entry for matrix-only generators."""

    strategy: MatrixGenerationStrategy
    supports_single_rhs: Literal[False] = False


@dataclass(frozen=True, slots=True)
class ArchiveStrategyRegistration:
    """Registered strategy entry for generators that read archive files."""

    strategy: ArchiveGenerationStrategy
    supports_single_rhs: Literal[False] = False


@dataclass(frozen=True, slots=True)
class SingleRhsStrategyRegistration:
    """Registered strategy entry for single-RHS-capable generators."""

    strategy: SingleRhsGenerationStrategy
    supports_single_rhs: Literal[True] = True


StrategyRegistration = (
    MatrixStrategyRegistration | ArchiveStrategyRegistration | SingleRhsStrategyRegistration
)


class StrategyRegistry:
    """In-memory registry for generation strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, StrategyRegistration] = {}

    def register_matrix(self, strategy: MatrixGenerationStrategy) -> None:
        self._strategies[strategy.name] = MatrixStrategyRegistration(strategy)

    def register_archive(self, strategy: ArchiveGenerationStrategy) -> None:
        self._strategies[strategy.name] = ArchiveStrategyRegistration(strategy)

    def register_single_rhs(self, strategy: SingleRhsGenerationStrategy) -> None:
        self._strategies[strategy.name] = SingleRhsStrategyRegistration(strategy)

    def names(self) -> tuple[str, ...]:
        return tuple(self._strategies)

    def get(self, name: str) -> StrategyRegistration:
        if name not in self._strategies:
            raise KeyError(f"Unknown generation strategy '{name}'")
        return self._strategies[name]


_registry = StrategyRegistry()


@overload
def register_strategy[StrategyClass](
    strategy_cls: type[StrategyClass],
) -> type[StrategyClass]: ...


@overload
def register_strategy[StrategyClass](
    strategy_cls: None = None,
) -> Callable[[type[StrategyClass]], type[StrategyClass]]: ...


def register_strategy[StrategyClass](
    strategy_cls: type[StrategyClass] | None = None,
) -> type[StrategyClass] | Callable[[type[StrategyClass]], type[StrategyClass]]:
    """Register a matrix-only generation strategy (see ``register_single_rhs_strategy``)."""

    def _decorate(cls: type[StrategyClass]) -> type[StrategyClass]:
        _registry.register_matrix(cast(MatrixGenerationStrategy, cls()))
        return cls

    if strategy_cls is None:
        return _decorate
    return _decorate(strategy_cls)


def register_archive_strategy[StrategyClass](
    strategy_cls: type[StrategyClass] | None = None,
) -> type[StrategyClass] | Any:
    """Register a generation strategy that reads archive files through an ``ArchiveSource``."""

    def _decorate(cls: type[StrategyClass]) -> type[StrategyClass]:
        _registry.register_archive(cast(ArchiveGenerationStrategy, cls()))
        return cls

    if strategy_cls is None:
        return _decorate
    return _decorate(strategy_cls)


def register_single_rhs_strategy[StrategyClass](
    strategy_cls: type[StrategyClass] | None = None,
) -> type[StrategyClass] | Any:
    """Register a generation strategy that supports shared RHS dispatch."""

    def _decorate(cls: type[StrategyClass]) -> type[StrategyClass]:
        _registry.register_single_rhs(cast(SingleRhsGenerationStrategy, cls()))
        return cls

    if strategy_cls is None:
        return _decorate
    return _decorate(strategy_cls)


def registered_strategy_names() -> tuple[str, ...]:
    """Return every registered strategy name, aliases included."""
    return _registry.names()


def registered_config_type(strategy_name: str) -> type[BaseStrategyConfig]:
    """Return the validated config class a registered strategy parses its options with.

    Raises:
        KeyError: If the strategy name is unknown.
    """
    return cast(type[BaseStrategyConfig], _registry.get(strategy_name).strategy.ConfigType)


def _require_archive_source(
    strategy_name: str, archive_source: ArchiveSource | None
) -> ArchiveSource:
    """The injected archive source, or the error naming how to inject one."""
    if archive_source is None:
        raise ValueError(
            f"Strategy '{strategy_name}' requires an explicit archive source; neuralls "
            "does not construct a default one. Inject one via "
            "neuralls.composition.generation.default_services.FS_ARCHIVE_SOURCE."
        )
    return archive_source


def run_generation(
    strategy_name: str,
    matrix: SystemMatrix,
    *,
    cfg: dict[str, Any],
    solver: FinalIterateSolverCallable | None = None,
    archive_source: ArchiveSource | None = None,
    archive: ArchiveData | None = None,
    single_rhs: np.ndarray | None = None,
) -> GeneratedSamples:
    """Execute a specific generation strategy.

    Dispatches to the appropriate strategy type, passing single_rhs only to strategies that support it.

    Args:
        strategy_name: Name of the strategy to run (must be registered)
        matrix: System matrix, shape (n, n)
        cfg: Strategy configuration dictionary (validated by strategy)
        solver: Tracing solver callable. Required for single-RHS (trace) strategies;
            neuralls does not construct a default solver of its own — inject one via
            ``neuralls.composition.generation.default_services.make_solver``.
        archive_source: Lists and loads archive files. Required for archive-backed and
            single-RHS strategies; inject the real one from
            ``neuralls.composition.generation.default_services.FS_ARCHIVE_SOURCE``.
        archive: Optional pre-loaded archive data to pass to the strategy
        single_rhs: Optional single RHS vector, shape (n,). If provided to single-RHS strategies
            (trace strategies), all samples will solve the same system A @ x = single_rhs

    Returns:
        The strategy's rows, as the variant of ``GeneratedSamples`` its row shape takes

    Raises:
        KeyError: If strategy name is unknown
        ValueError: If a single-RHS strategy is run without an explicit solver, or an
            archive-backed or single-RHS strategy without an archive source
    """
    registration = _registry.get(strategy_name)
    match registration:
        case ArchiveStrategyRegistration(strategy=strategy):
            result = strategy.generate(
                matrix,
                cfg=cfg,
                archive_source=_require_archive_source(strategy_name, archive_source),
                archive=archive,
            )
        case SingleRhsStrategyRegistration(strategy=strategy):
            if solver is None:
                raise ValueError(
                    f"Strategy '{strategy_name}' requires an explicit solver; neuralls does not "
                    "construct a default one. Inject one via "
                    "neuralls.composition.generation.default_services.make_solver()."
                )
            result = strategy.generate(
                matrix,
                cfg=cfg,
                solver=solver,
                archive_source=_require_archive_source(strategy_name, archive_source),
                single_rhs=single_rhs,
                archive=archive,
            )
        case MatrixStrategyRegistration(strategy=strategy):
            result = strategy.generate(matrix, cfg=cfg, archive=archive)
    return result
