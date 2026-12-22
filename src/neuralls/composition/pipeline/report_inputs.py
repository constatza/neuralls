"""What a report stage reads besides its unit: the one resolver the renderer and the runner share.

The renderer declares a ``report-*`` stage's deps from `report_inputs`, and the report reads
exactly what it lists, so the declared and the read inputs cannot drift. Paths are absolute:
under the sentinel roots and the checkout when the unit was loaded symbolically for a render,
the machine's own when the report runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from neuralls.composition.comparison.config_assembler import resolve_dataset_dir
from neuralls.composition.comparison.method_data_origin import MethodDataOrigin, dataset_id_of
from neuralls.composition.pipeline.compare_inputs import (
    fit_dataset_dirs,
    method_origins,
    unique,
    unit_configs,
)
from neuralls.composition.pipeline.layout import (
    TOML_SUFFIX,
    UNITS_DIR,
    UnitKind,
    UnitPathError,
    UnitPathRejection,
    unit_path,
)
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.report_sink import report_location
from neuralls.platform.reporting.result_directory import result_location
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.generation_timing import dataset_timing_location
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.types import PreconditionerName

DATASET_FILES_RECORDED = (HDF5_FILENAME, SPLIT_FILENAME)
"""The files the report reads from each dataset directory: the matrix of every row and the
pinned split, which together say which matrices each fold holds (``splits.toml``)."""


@dataclass(frozen=True, slots=True)
class ReportTarget:
    """The report of one case config.

    It names the stage's unit, ``pipeline/units/report/<case>/<config>.toml``, its report
    directory, ``reports/<case>/<config>``, and the result directory of each method,
    ``results/<case>/<config>/<method>``.

    Attributes:
        case: The case directory's name.
        config: The case config file's stem.
    """

    case: str
    config: str

    @property
    def unit(self) -> RepoPath:
        """The stage's unit file."""
        return unit_path(UnitKind.REPORT, f"{self.case}/{self.config}")

    @property
    def report(self) -> RepoPath:
        """The report directory, the stage's one out."""
        return RepoPath(report_location(self.case, self.config))

    def result(self, method: PreconditionerName) -> RepoPath:
        """The result directory of ``method``."""
        return RepoPath(result_location(self.case, self.config, method))

    @classmethod
    def of_unit(cls, path: RepoPath) -> ReportTarget:
        """The report whose unit is ``path``.

        Raises:
            UnitPathError: ``path`` is not ``pipeline/units/report/<case>/<config>.toml``.
        """
        kind_dir = UNITS_DIR.path / UnitKind.REPORT.value
        if not path.path.is_relative_to(kind_dir) or path.path.suffix != TOML_SUFFIX:
            raise UnitPathError(path, UnitPathRejection.NOT_A_REPORT_UNIT)
        match path.path.relative_to(kind_dir).parts:
            case (case, _):
                return cls(case, path.path.stem)
            case _:
                raise UnitPathError(path, UnitPathRejection.NOT_A_REPORT_UNIT)


@dataclass(frozen=True, slots=True)
class ReportedMethodInput:
    """One method of a report: where its result lies and what it fits.

    Attributes:
        name: The method's result identifier.
        result: Its result directory.
        origin: What it fits; a fitted method is charged its fit dataset's generation.
    """

    name: PreconditionerName
    result: Path
    origin: MethodDataOrigin


@dataclass(frozen=True, slots=True)
class ReportInputs:
    """The files a report stage reads besides its unit, each listed once.

    Attributes:
        configs: The repository configs the unit names: each dataset config or sweep spec,
            then each job config.
        methods: Every method of the case, in case order.
        dataset_dirs: Every dataset the report records a pinned split of: the unit's
            datasets, then each fit dataset not among them.
        timings: The generation timing file of every fit dataset.
    """

    configs: tuple[Path, ...]
    methods: tuple[ReportedMethodInput, ...]
    dataset_dirs: tuple[Path, ...]
    timings: tuple[Path, ...]

    @property
    def dataset_files(self) -> tuple[Path, ...]:
        """`DATASET_FILES_RECORDED` of every dataset directory."""
        return tuple(
            directory / file for directory in self.dataset_dirs for file in DATASET_FILES_RECORDED
        )

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input path, each once: configs, result directories, dataset files, timings."""
        return unique(
            (
                *self.configs,
                *(method.result for method in self.methods),
                *self.dataset_files,
                *self.timings,
            )
        )


def report_inputs(
    unit: CaseConfig,
    config_dir: Path,
    settings: NeurallsSettings,
    *,
    checkout: Path,
    target: ReportTarget,
) -> ReportInputs:
    """What the report stage of ``unit`` reads besides the unit itself.

    Args:
        unit: A report unit (`report_unit`).
        config_dir: Directory the unit's registry paths resolve relative to.
        settings: The roots its dataset configs are loaded with.
        checkout: The checkout root the result directories and timings lie in.
        target: The report's case config.
    """
    fit_dirs = fit_dataset_dirs(unit, config_dir, settings)
    dataset_dirs = unique(
        (
            *(resolve_dataset_dir(unit, config_dir, entry.id, settings) for entry in unit.datasets),
            *fit_dirs,
        )
    )
    origins = dict(method_origins(unit, config_dir, settings))
    return ReportInputs(
        configs=unit_configs(unit, config_dir),
        methods=tuple(
            ReportedMethodInput(name, _in_checkout(checkout, target.result(name)), origin)
            for name, origin in origins.items()
        ),
        dataset_dirs=dataset_dirs,
        timings=tuple(
            _in_checkout(checkout, RepoPath(dataset_timing_location(dataset_id_of(directory))))
            for directory in fit_dirs
        ),
    )


def _in_checkout(checkout: Path, path: RepoPath) -> Path:
    return checkout.joinpath(*PurePosixPath(path.path).parts)
