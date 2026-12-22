"""What a dataset stage reads besides its unit; a family stage reads nothing besides its unit.

The pipeline renderer declares a dataset stage's dependencies from this resolver, and the
stage reads its sources through the same resolver, so the declared and the read inputs cannot
drift. A glob is declared as its literal root (`split_glob_root`) and expanded under that
root only when the stage runs. Paths are absolute: under the sentinel roots when the config
was loaded symbolically for a render, the machine's own when a stage runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from neuralls.domain.generation.sample_ids import (
    FilePath,
    GlobPath,
    SourcePath,
    source_path,
    source_path_text,
)
from neuralls.platform.config.models.data_models import DataConfigFile

_RHS_ARCHIVE_KEYS = ("rhs_glob", "rhs_path")
"""A ``rhs_archive`` strategy's own keys naming its RHS files, in priority order."""
_SOLUTION_ARCHIVE_KEYS = ("solutions_glob", "solutions_path")
"""A ``solution_archive`` strategy's own keys naming its solution files, in priority order."""


class MissingMatrixSourceError(ValueError):
    """A dataset config names no ``[source] matrix_path``, so its stage reads no matrix.

    Attributes:
        dataset_id: The dataset config's id.
    """

    def __init__(self, dataset_id: str) -> None:
        self.dataset_id = dataset_id
        super().__init__(f"Dataset config '{dataset_id}' has no 'source.matrix_path'.")


class StrategyFileOption(StrEnum):
    """A synthetic strategy option naming files the strategy reads; its value is the key."""

    SOLUTIONS_GLOB = "solutions_glob"
    RHS_GLOB = "rhs_glob"


type StrategyFiles = Mapping[StrategyFileOption, SourcePath]
"""The files one synthetic strategy's own options name, by option."""


@dataclass(frozen=True, slots=True)
class DatasetInputs:
    """The source files a dataset stage reads besides its unit.

    Attributes:
        matrices: ``[source] matrix_path``: the system matrices.
        parameters: ``[source] parameters_paths``: per-matrix parameter files.
        solutions: ``[source] solution_path``: per-matrix solutions the systems are bound
            to; None when unset.
        rhs: ``[source] rhs_path``: the RHS stream of synthetic strategies; None when unset.
        rhs_archive: The RHS files the ``rhs_archive`` strategy draws from; None when the
            plan has no such strategy or nothing names its files.
        solution_archive: The solution files the ``solution_archive`` strategy draws from;
            None when the plan has no such strategy or nothing names its files.
        strategy_files: The files each synthetic strategy's own options name, by strategy
            name; a strategy whose options name no file has no entry.
    """

    matrices: SourcePath
    parameters: tuple[SourcePath, ...]
    solutions: SourcePath | None
    rhs: SourcePath | None
    rhs_archive: SourcePath | None
    solution_archive: SourcePath | None
    strategy_files: Mapping[str, StrategyFiles]

    @property
    def sources(self) -> tuple[SourcePath, ...]:
        """Every set source, in source order, each strategy's files after the archives."""
        sources = (
            self.matrices,
            *self.parameters,
            self.solutions,
            self.rhs,
            self.rhs_archive,
            self.solution_archive,
            *(path for files in self.strategy_files.values() for path in files.values()),
        )
        return tuple(source for source in sources if source is not None)

    def strategy_options(self, name: str, options: Mapping[str, Any]) -> dict[str, Any]:
        """The options synthetic strategy ``name`` runs with: its file options from here.

        A file option is dropped from ``options`` and set from ``strategy_files``, so the
        strategy reads only files the stage declares.
        """
        own = {key: value for key, value in options.items() if key not in _FILE_OPTION_KEYS}
        files = self.strategy_files.get(name, {})
        return own | {option.value: source_path_text(path) for option, path in files.items()}


_FILE_OPTION_KEYS: Final = frozenset(option.value for option in StrategyFileOption)


def dataset_inputs(config: DataConfigFile) -> DatasetInputs:
    """What the dataset stage of ``config`` reads besides its unit.

    An archive strategy reads the files its own glob names, else the generation-level or
    ``[source]`` fallback, the first set one in that order. A synthetic strategy reads the
    files its own ``solutions_glob`` and ``rhs_glob`` name.

    Raises:
        MissingMatrixSourceError: The config names no matrix source.
        ValueError: The config declares no generation strategy.
    """
    source = config.source
    if source.matrix_path is None:
        raise MissingMatrixSourceError(config.id)
    plan = config.generation.plan()
    rhs_archive = (
        None
        if plan.rhs_archive is None
        else _first_set(
            *_options(plan.rhs_archive.options, _RHS_ARCHIVE_KEYS),
            config.generation.rhs_archive_glob,
            source.rhs_path,
        )
    )
    solution_archive = (
        None
        if plan.solution_archive is None
        else _first_set(
            *_options(plan.solution_archive.options, _SOLUTION_ARCHIVE_KEYS),
            source.solutions_path,
        )
    )
    strategy_files = {
        name: files
        for name, spec in plan.synthetic.items()
        if (files := _strategy_files(spec.options))
    }
    return DatasetInputs(
        matrices=source_path(source.matrix_path),
        parameters=tuple(source_path(path) for path in source.parameters_paths),
        solutions=_first_set(source.solution_path),
        rhs=_first_set(source.rhs_path),
        rhs_archive=rhs_archive,
        solution_archive=solution_archive,
        strategy_files=strategy_files,
    )


def _strategy_files(options: Mapping[str, Any]) -> StrategyFiles:
    """The files a synthetic strategy's own options name, by option, in option order."""
    return {
        option: path
        for option in StrategyFileOption
        if (path := _first_set(options.get(option.value))) is not None
    }


def _options(options: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[object, ...]:
    """The values a strategy's options hold under ``keys``, None where unset."""
    return tuple(options.get(key) for key in keys)


def _first_set(*candidates: object) -> SourcePath | None:
    """The first candidate that is a non-empty path expression, classified; None if none."""
    for candidate in candidates:
        if isinstance(candidate, str) and candidate:
            return source_path(candidate)
    return None


def source_dependency(source: SourcePath) -> Path:
    """The path a stage depends on for ``source``: the file, or the glob's literal root."""
    match source:
        case GlobPath():
            return source.root
        case FilePath(path=path):
            return path
