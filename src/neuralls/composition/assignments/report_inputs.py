"""What a report stage reads besides its unit: the one resolver the renderer and the runner share.

The renderer declares a ``report`` stage's deps from `report_inputs`, and the report reads
exactly what it lists, so the declared and the read inputs cannot drift. Paths are absolute:
under the sentinel roots and the checkout when the unit was loaded symbolically for a render,
the machine's own when the report runs.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import assert_never

from neuralls.composition.assignments.compare_inputs import (
    DATASET_FILES_READ,
    fit_dataset_dirs,
    method_sources,
    parameter_dataset_dirs,
    trained_models,
    unique,
)
from neuralls.composition.comparison.config_assembler import resolve_dataset_dir
from neuralls.composition.comparison.member_separation import member_dataset_dirs
from neuralls.composition.comparison.method_data_origin import MethodDataSource
from neuralls.composition.comparison.trained_methods import RunnableMethod, resolve_method
from neuralls.composition.stale_output import ExperimentStage
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceSetting,
)
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.report_layout import report_location
from neuralls.platform.reporting.result_envelope import result_location
from neuralls.platform.storage.generation_timing import dataset_timing_location
from neuralls.platform.storage.manifest import dataset_id_of
from neuralls.platform.storage.matrix_members import matrix_members_path
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import PreconditionerName


@dataclass(frozen=True, slots=True)
class ReportTarget:
    """The report of one case config.

    It names its report directory, ``reports/<case>/<config>``, and the result directory of
    each method (`result_location`).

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
        return RepoPath(result_location(self.key, COMPARE, method))

    def compare_stage(self, method: PreconditionerName) -> ExperimentStage:
        """The stage that writes the result directory of ``method``."""
        return ExperimentStage(self.key, COMPARE, method)


class ReferenceNotAMethodError(ValueError):
    """The configured reference names none of the report's methods.

    A misspelt or never-compared reference is a configuration error, not a per-system outcome,
    so the render refuses it before any stage runs.

    Attributes:
        reference: The configured reference.
        methods: The report's methods, sorted.
    """

    def __init__(self, reference: PreconditionerName, methods: list[PreconditionerName]) -> None:
        self.reference = reference
        self.methods = methods
        super().__init__(
            f"reference_preconditioner {reference!r} is not a method of the report; "
            f"its methods are {[str(method) for method in methods]}"
        )


def _require_reference_is_a_method(
    setting: ReferenceSetting, methods: Collection[PreconditionerName]
) -> None:
    """Refuse a configured reference that is none of ``methods``.

    Raises:
        ReferenceNotAMethodError: It is none of them.
    """
    match setting:
        case ConfiguredReference(name=name) if name not in methods:
            raise ReferenceNotAMethodError(name, sorted(methods))
        case ConfiguredReference() | NoReferenceConfigured():
            pass
        case unreachable:
            assert_never(unreachable)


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
    """The files a report stage reads besides its unit and the units that names.

    Attributes:
        methods: Every method of the case, in case order.
        dataset_dirs: Every dataset the report records a pinned split of: the unit's
            datasets, then each other dataset a method was fitted or trained on or reads its
            network's parameters from. The
            report holds them while it runs (`hold_datasets`).
        fit_timings: The generation timing file of each dataset a method was fitted or
            trained on, whose generation share the method is charged.
        fit_records: The fit record of every trained model a method loads, which states the
            model's training wall time and the folds it read.
        member_dataset_dirs: Every dataset whose members file may be read to check that no
            method was fitted on a matrix it was evaluated on. Which datasets a method was
            evaluated on is in its result, not in the unit, so this names every fit dataset
            against every other dataset of the unit.
    """

    methods: tuple[ReportedMethodInput, ...]
    dataset_dirs: tuple[Path, ...]
    fit_timings: Mapping[Path, Path]
    fit_records: tuple[Path, ...]
    member_dataset_dirs: tuple[Path, ...]

    @property
    def dataset_files(self) -> tuple[Path, ...]:
        """`DATASET_FILES_READ` of every dataset.

        The rows and the pinned split say which matrices each fold holds (``splits.toml``), the
        manifest that the dataset is finished and unchanged while the report is written.
        """
        return tuple(
            directory / file for directory in self.dataset_dirs for file in DATASET_FILES_READ
        )

    @property
    def files(self) -> tuple[Path, ...]:
        """Every input path, each once: results, dataset files, timings, fit records, members."""
        return unique(
            (
                *(method.result for method in self.methods),
                *self.dataset_files,
                *self.fit_timings.values(),
                *self.fit_records,
                *(matrix_members_path(directory) for directory in self.member_dataset_dirs),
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
        UnknownAssignmentError: A checkpoint ref names an assignment the case does not declare.
        ReferenceNotAMethodError: The configured reference is none of the report's methods.
    """
    sources = method_sources(
        unit, config_dir, settings, TrainedModels(target.key, settings.output_dir, checkout)
    )
    fit_dirs = fit_dataset_dirs(sources)
    trained = trained_models(sources)
    charged_dirs = unique((*fit_dirs, *(model.dataset_dir for model in trained)))
    dataset_dirs = unique(
        (
            *(resolve_dataset_dir(unit, config_dir, entry.id, settings) for entry in unit.datasets),
            *charged_dirs,
            *parameter_dataset_dirs(sources),
        )
    )
    methods = tuple(
        ReportedMethodInput(spec.config, source, _in_checkout(checkout, target.result(spec.name)))
        for spec, source in sources
    )
    _require_reference_is_a_method(
        unit.report.reference_preconditioner, [method.name for method in methods]
    )
    return ReportInputs(
        methods=methods,
        dataset_dirs=dataset_dirs,
        fit_timings={
            directory: _in_checkout(
                checkout, RepoPath(dataset_timing_location(dataset_id_of(directory)))
            )
            for directory in charged_dirs
        },
        fit_records=unique(model.files.fit_record for model in trained),
        member_dataset_dirs=member_dataset_dirs(
            ((method.config, method.source) for method in methods), dataset_dirs
        ),
    )


def _in_checkout(checkout: Path, path: RepoPath) -> Path:
    return checkout.joinpath(*PurePosixPath(path.path).parts)
