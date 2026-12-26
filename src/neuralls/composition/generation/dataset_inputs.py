"""What a dataset stage reads besides its unit; a family stage reads nothing besides its unit.

The pipeline renderer declares a dataset stage's dependencies from this resolver, and the
stage reads its sources through the same resolver, so the declared and the read inputs cannot
drift. A glob is declared as its literal root (`split_glob_root`) and expanded under that
root only when the stage runs. Paths are absolute: under the sentinel roots when the config
was loaded symbolically for a render, the machine's own when a stage runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuralls.domain.generation.plan import StrategySpec
from neuralls.domain.generation.sample_ids import (
    FilePath,
    GlobPath,
    SourcePath,
    source_path,
    source_path_text,
)
from neuralls.platform.config.models.data_models import DataConfigFile


class MissingMatrixSourceError(ValueError):
    """A dataset config names no ``[source] matrix_path``, so its stage reads no matrix.

    Attributes:
        dataset_id: The dataset config's id.
    """

    def __init__(self, dataset_id: str) -> None:
        self.dataset_id = dataset_id
        super().__init__(f"Dataset config '{dataset_id}' has no 'source.matrix_path'.")


class StrategyFileOptions(BaseModel):
    """The options of a generation strategy that name files it reads; its other ones are left out.

    Attributes:
        solutions_glob: Solution files.
        rhs_glob: RHS files.
        solutions_path: An archive strategy's solution files when ``solutions_glob`` is unset.
        rhs_path: An archive strategy's RHS files when ``rhs_glob`` is unset.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    solutions_glob: str | None = None
    rhs_glob: str | None = None
    solutions_path: str | None = None
    rhs_path: str | None = None

    @classmethod
    def of(cls, spec: StrategySpec) -> StrategyFileOptions:
        """The file options of ``spec``."""
        return cls.model_validate(dict(spec.options))


@dataclass(frozen=True, slots=True)
class StrategyFiles:
    """The files one synthetic strategy's own options name.

    Attributes:
        solutions: Its ``solutions_glob``; None when unset.
        rhs: Its ``rhs_glob``; None when unset.
    """

    solutions: SourcePath | None = None
    rhs: SourcePath | None = None

    @property
    def sources(self) -> tuple[SourcePath, ...]:
        """Every file it names."""
        return tuple(path for path in (self.solutions, self.rhs) if path is not None)

    def options(self) -> dict[str, str]:
        """The files as the options the strategy runs with."""
        named = {"solutions_glob": self.solutions, "rhs_glob": self.rhs}
        return {key: source_path_text(path) for key, path in named.items() if path is not None}


_NO_FILES = StrategyFiles()
_FILE_OPTIONS = frozenset({"solutions_glob", "rhs_glob"})
"""The options `StrategyFiles.options` writes."""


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
            *(path for files in self.strategy_files.values() for path in files.sources),
        )
        return tuple(source for source in sources if source is not None)

    def with_declared_files(self, name: str, spec: StrategySpec) -> StrategySpec:
        """``spec``, the synthetic strategy ``name``, reading only files the stage declares.

        A file option is dropped from its options and set from ``strategy_files``.
        """
        own = {key: value for key, value in spec.options.items() if key not in _FILE_OPTIONS}
        files = self.strategy_files.get(name, _NO_FILES)
        return replace(spec, options=own | files.options())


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
        else _rhs_archive(
            StrategyFileOptions.of(plan.rhs_archive),
            config.generation.rhs_archive_glob,
            source.rhs_path,
        )
    )
    solution_archive = (
        None
        if plan.solution_archive is None
        else _solution_archive(StrategyFileOptions.of(plan.solution_archive), source.solutions_path)
    )
    strategy_files = {
        name: files
        for name, spec in plan.synthetic.items()
        if (files := _strategy_files(StrategyFileOptions.of(spec))).sources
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


def _rhs_archive(options: StrategyFileOptions, *fallbacks: str | None) -> SourcePath | None:
    """The RHS files of an ``rhs_archive`` strategy: its glob, its path, then ``fallbacks``."""
    return _first_set(options.rhs_glob, options.rhs_path, *fallbacks)


def _solution_archive(options: StrategyFileOptions, *fallbacks: str | None) -> SourcePath | None:
    """The files of a ``solution_archive`` strategy: its glob, its path, then ``fallbacks``."""
    return _first_set(options.solutions_glob, options.solutions_path, *fallbacks)


def _strategy_files(options: StrategyFileOptions) -> StrategyFiles:
    """The files a synthetic strategy's own options name."""
    return StrategyFiles(
        solutions=_first_set(options.solutions_glob), rhs=_first_set(options.rhs_glob)
    )


def _first_set(*candidates: str | None) -> SourcePath | None:
    """The first non-empty candidate, classified; None if none."""
    return next((source_path(candidate) for candidate in candidates if candidate), None)


def source_dependency(source: SourcePath) -> Path:
    """The path a stage depends on for ``source``: the file, or the glob's literal root."""
    match source:
        case GlobPath():
            return source.root
        case FilePath(path=path):
            return path
