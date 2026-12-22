"""What a report stage reads besides its unit: the one resolver the renderer and the runner share.

The renderer declares a ``report-*`` stage's deps from `report_inputs`, and the report reads
exactly what it lists, so the declared and the read inputs cannot drift. Paths are absolute:
under the sentinel roots and the checkout when the unit was loaded symbolically for a render,
the machine's own when the report runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from neuralls.composition.assignments.compare_inputs import (
    DATASET_FILES_READ,
    fit_dataset_dirs,
    method_sources,
    trained_models,
    unique,
    unit_configs,
)
from neuralls.composition.comparison.config_assembler import resolve_dataset_dir
from neuralls.composition.comparison.method_data_origin import (
    MethodDataSource,
    dataset_id_of,
)
from neuralls.composition.comparison.trained_methods import RunnableMethod, resolve_method
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.report_sink import report_location
from neuralls.platform.reporting.result_directory import result_location
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.generation_timing import dataset_timing_location
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.types import PreconditionerName

COMPARE_STAGE_PREFIX = "compare"
"""First word of every compare stage's name: ``compare-<case>-<config>-<method>``."""

REPORT_STAGE_PREFIX = "report"
"""First word of every report stage's name: ``report-<case>-<config>``."""

DATASET_FILES_RECORDED = (HDF5_FILENAME, SPLIT_FILENAME)
"""The files the report reads from each dataset directory: the matrix of every row and the
pinned split, which together say which matrices each fold holds (``splits.toml``)."""


@dataclass(frozen=True, slots=True)
class ReportTarget:
    """The report of one case config.

    It names its report directory, ``reports/<case>/<config>``, and the result directory of
    each method, ``results/<case>/<config>/<method>``.

    Attributes:
        key: The case config.
    """

    key: CaseConfigKey

    @property
    def report(self) -> RepoPath:
        """The report directory, the stage's one out."""
        return RepoPath(report_location(self.key))

    def result(self, method: PreconditionerName) -> RepoPath:
        """The result directory of ``method``."""
        return RepoPath(result_location(self.key, method))

    def compare_stage(self, method: PreconditionerName) -> StageName:
        """The pipeline stage that writes the result directory of ``method``."""
        return StageName.sanitize(
            f"{COMPARE_STAGE_PREFIX}-{self.key.case}-{self.key.config}-{method}"
        )

    def report_stage(self) -> StageName:
        """The pipeline stage that writes the report directory."""
        return StageName.sanitize(f"{REPORT_STAGE_PREFIX}-{self.key.case}-{self.key.config}")


@dataclass(frozen=True, slots=True)
class ReportedMethodInput:
    """One method of a report: the configuration the case declares and where its result lies.

    Attributes:
        config: The method's configuration in the current case.
        source: What it is built from, its trained models' files not yet read.
        result: Its result directory.
    """

    config: PreconditionerConfig
    source: MethodDataSource
    result: Path

    @property
    def name(self) -> PreconditionerName:
        """The method's result identifier."""
        return PreconditionerName(self.config.name)

    def resolved(self) -> RunnableMethod:
        """The method as compare ran it, its trained models' fit records read.

        Its stored result must have run exactly this config (`StaleResultError` otherwise), and
        its origin is what it is charged for.

        Raises:
            Every error of `resolve_method`.
        """
        return resolve_method(self.config, self.source)


@dataclass(frozen=True, slots=True)
class ReportInputs:
    """The files a report stage reads besides its unit, each listed once.

    Attributes:
        configs: The repository configs the unit names: each dataset config or sweep spec,
            then each job config with the dlkit profile files it merges.
        methods: Every method of the case, in case order.
        dataset_dirs: Every dataset the report records a pinned split of: the unit's
            datasets, then each fit dataset not among them.
        fit_timings: The generation timing file of each dataset a method was fitted or
            trained on, whose generation share the method is charged. A fit dataset is read
            whole: its files are in its method's configuration digest.
        fit_records: The fit record of every trained model a method loads, which states the
            model's training wall time and the folds it read.
    """

    configs: tuple[Path, ...]
    methods: tuple[ReportedMethodInput, ...]
    dataset_dirs: tuple[Path, ...]
    fit_timings: Mapping[Path, Path]
    fit_records: tuple[Path, ...]

    @property
    def dataset_files(self) -> tuple[Path, ...]:
        """`DATASET_FILES_RECORDED` of every dataset, `DATASET_FILES_READ` of every fit one."""
        return unique(
            (
                *(
                    directory / file
                    for directory in self.dataset_dirs
                    for file in DATASET_FILES_RECORDED
                ),
                *(
                    directory / file
                    for directory in self.fit_timings
                    for file in DATASET_FILES_READ
                ),
            )
        )

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input path, each once: configs, results, dataset files, timings, fit records."""
        return unique(
            (
                *self.configs,
                *(method.result for method in self.methods),
                *self.dataset_files,
                *self.fit_timings.values(),
                *self.fit_records,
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

    Raises:
        DuplicateMethodNameError: Two methods share a result identifier.
        UnboundCheckpointError: A checkpoint ref names no assignment.
        UnknownAssignmentError: A checkpoint ref names an assignment the case does not declare.
    """
    sources = method_sources(
        unit, config_dir, settings, TrainedModels(target.key, settings.output_dir, checkout)
    )
    fit_dirs = fit_dataset_dirs(sources)
    trained = trained_models(sources)
    dataset_dirs = unique(
        (
            *(resolve_dataset_dir(unit, config_dir, entry.id, settings) for entry in unit.datasets),
            *fit_dirs,
        )
    )
    charged_dirs = unique((*fit_dirs, *(model.dataset_dir for model in trained)))
    return ReportInputs(
        configs=unit_configs(unit, config_dir),
        methods=tuple(
            ReportedMethodInput(
                spec.config, source, _in_checkout(checkout, target.result(spec.name))
            )
            for spec, source in sources
        ),
        dataset_dirs=dataset_dirs,
        fit_timings={
            directory: _in_checkout(
                checkout, RepoPath(dataset_timing_location(dataset_id_of(directory)))
            )
            for directory in charged_dirs
        },
        fit_records=unique(model.files.fit_record for model in trained),
    )


def _in_checkout(checkout: Path, path: RepoPath) -> Path:
    return checkout.joinpath(*PurePosixPath(path.path).parts)
