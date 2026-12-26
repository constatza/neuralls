"""A compare method's result directory: its workload artifacts, environment and outcome as files.

One method runs in one process and writes one directory, with no tracking store. A completed
method writes the ``MethodBenchmarkArtifacts`` set, ``environment.toml`` (the execution
environment and ``measured_at``, when its measurement started) and, last, ``outcome.toml``
holding ``[completed]``; a blocking failure writes ``outcome.toml`` holding
``[failed]``. Both write ``datasets.toml`` just before the outcome: the contents of each dataset
the method was solved or fitted on, a file of its own because a failure stores no other. Because the outcome is written last, a directory whose outcome reads
``[completed]`` holds every other artifact. The TOML files written here sort their keys, so
equal content gives equal bytes.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Final

import tomli_w

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.domain.solver.models.system_provenance import SystemProvenance
from neuralls.domain.solver.models.workload import MethodWorkload, MethodWorkloadSummary
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.benchmark_events import (
    method_config_digest,
    write_method_benchmark_artifacts,
)
from neuralls.platform.reporting.method_outcome import (
    MethodCompleted,
    MethodFailed,
    MethodOutcome,
    decode_outcome,
    encode_outcome,
)
from neuralls.platform.storage.manifest import DatasetVersion
from neuralls.platform.storage.text_files import write_checkout_text
from neuralls.shared.digest import Digest, Json, parse_digest
from neuralls.shared.runtime_environment import (
    CheckoutRevision,
    EnvironmentFieldsError,
    RuntimeEnvironment,
    Unreported,
    decode_environment,
    encode_environment,
)
from neuralls.shared.types import DatasetId, SystemId
from neuralls.shared.workflow_failures import ComparisonMatrixFailureContext

ENVIRONMENT_FILE = Path("environment.toml")
"""The execution environment the method was timed in."""

DATASETS_FILE = Path("datasets.toml")
"""The contents of each dataset the method used, whether it completed or failed."""

OUTCOME_FILE = Path("outcome.toml")
"""Whether the method completed or failed; written last."""

MEASURED_AT_FIELD: Final = "measured_at"
"""The ``environment.toml`` key, beside the environment's, of when the method was measured."""

RESULTS_DIRNAME: Final = "results"
"""The checkout directory every compare method's result directory lies under."""


def result_location(key: CaseConfigKey, method: str) -> PurePosixPath:
    """``results/<case>/<config>/<method>``, relative to the checkout root.

    Args:
        key: The case config.
        method: The method's result identifier.
    """
    return PurePosixPath(RESULTS_DIRNAME, key.case, key.config, method)


class NonUtcMomentError(ValueError):
    """A measurement time that is not a UTC instant: naive, or at a non-zero offset.

    Attributes:
        moment: The rejected time.
    """

    def __init__(self, moment: datetime) -> None:
        self.moment = moment
        super().__init__(f"measurement time {moment.isoformat()} is not in UTC")


class InvalidMeasuredAtError(ValueError):
    """A stored ``measured_at`` that is no ISO 8601 time.

    Attributes:
        text: The stored text.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        super().__init__(f"{MEASURED_AT_FIELD} {text!r} is no ISO 8601 time")


@dataclass(frozen=True, slots=True)
class MeasuredAt:
    """When a method's measurement started, a UTC instant.

    DVC's run cache can restore a result directory from an earlier run of the same deps, so a
    report may join methods measured months apart; this time, stored in ``environment.toml``,
    shows when each one was measured. The shell reads the clock; this type only carries it.

    Raises:
        NonUtcMomentError: ``moment`` is naive or not at offset zero.
    """

    moment: datetime

    def __post_init__(self) -> None:
        """Reject a naive or non-UTC ``moment``."""
        if self.moment.utcoffset() != timedelta(0):
            raise NonUtcMomentError(self.moment)

    def encode(self) -> str:
        """ISO 8601 with its ``+00:00`` offset, e.g. ``2026-12-22T14:05:09.123456+00:00``."""
        return self.moment.isoformat()

    @classmethod
    def decode(cls, text: str) -> MeasuredAt:
        """Read back what `encode` wrote.

        Raises:
            InvalidMeasuredAtError: ``text`` is no ISO 8601 time.
            NonUtcMomentError: ``text`` is not at offset zero.
        """
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as error:
            raise InvalidMeasuredAtError(text) from error
        return cls(moment)


def encode_result_environment(
    environment: RuntimeEnvironment, measured_at: MeasuredAt
) -> dict[str, str]:
    """The fields of ``environment.toml``: the environment's, plus ``measured_at``."""
    return {**encode_environment(environment), MEASURED_AT_FIELD: measured_at.encode()}


def decode_result_environment(
    fields: Mapping[str, str],
) -> tuple[RuntimeEnvironment, MeasuredAt]:
    """Read back what `encode_result_environment` wrote.

    Raises:
        EnvironmentFieldsError: ``measured_at`` is missing, or the other keys are not exactly
            the environment's.
        InvalidMeasuredAtError: ``measured_at`` is no ISO 8601 time.
        NonUtcMomentError: ``measured_at`` is not at offset zero.
    """
    if MEASURED_AT_FIELD not in fields:
        raise EnvironmentFieldsError(frozenset({MEASURED_AT_FIELD}), frozenset())
    environment = {key: value for key, value in fields.items() if key != MEASURED_AT_FIELD}
    return decode_environment(environment), MeasuredAt.decode(fields[MEASURED_AT_FIELD])


@dataclass(frozen=True, slots=True)
class ResultSource:
    """Where a report read one method's result, what it held, and the code that wrote it.

    Attributes:
        path: The result directory, relative to the checkout
            (``results/<case>/<config>/<method>``).
        digest: The `content_digest` of the directory as the report read it.
        revision: The neuralls revision the method ran at, from its ``environment.toml``.
    """

    path: PurePosixPath
    digest: Digest
    revision: CheckoutRevision | Unreported


def read_outcome(directory: Path) -> MethodOutcome:
    """The outcome recorded in the result directory ``directory``."""
    return decode_outcome(tomllib.loads((directory / OUTCOME_FILE).read_text(encoding="utf-8")))


class _DatasetKey(StrEnum):
    """The keys of ``datasets.toml``, shared by its encoder and decoder."""

    DATASETS = "datasets"
    DATASET = "dataset"
    DATA_DIGEST = "data_digest"
    SPLIT_DIGEST = "split_digest"


def read_result_datasets(directory: Path) -> tuple[DatasetVersion, ...]:
    """The datasets the result in ``directory`` was made from, as they were then.

    Raises:
        FileNotFoundError: The directory has no ``datasets.toml``.
        KeyError: A field is missing.
        MalformedDigestError: A stored digest is not one.
    """
    document = tomllib.loads((directory / DATASETS_FILE).read_text(encoding="utf-8"))
    return tuple(
        DatasetVersion(
            dataset=DatasetId(str(entry[_DatasetKey.DATASET])),
            data_digest=parse_digest(str(entry[_DatasetKey.DATA_DIGEST])),
            split_digest=parse_digest(str(entry[_DatasetKey.SPLIT_DIGEST])),
        )
        for entry in document[_DatasetKey.DATASETS]
    )


def _encode_datasets(datasets: Sequence[DatasetVersion]) -> dict[str, Json]:
    return {
        _DatasetKey.DATASETS.value: [
            {
                _DatasetKey.DATASET.value: str(version.dataset),
                _DatasetKey.DATA_DIGEST.value: str(version.data_digest),
                _DatasetKey.SPLIT_DIGEST.value: str(version.split_digest),
            }
            for version in datasets
        ]
    }


class ConfigDigestMismatchError(ValueError):
    """A method's recorded config digest is not the digest of its stored configuration.

    Attributes:
        directory: The method's result directory.
        recorded: The digest the workload or its ``summary.toml`` carries.
        recomputed: The digest of the configuration ``method_config.toml`` holds.
    """

    def __init__(self, directory: Path, recorded: Digest, recomputed: Digest) -> None:
        self.directory = directory
        self.recorded = recorded
        self.recomputed = recomputed
        super().__init__(
            f"config digest {recorded} of {directory} is not the digest {recomputed} "
            "of its method configuration"
        )


@dataclass(frozen=True, slots=True)
class FileBenchmarkMethodSink:
    """Write one reduced method workload into its result directory, ``directory``.

    ``datasets`` presents each dataset a workload ran on; ``solver_contexts`` give the
    settings each planned system was timed under; ``environment`` is the process's execution
    environment and ``measured_at`` when its measurement started; ``made_from`` is the contents
    of each dataset the method was solved or fitted on. The workload's config digest must be the digest of its method configuration,
    so a reader can check it against the stored ``method_config.toml``.
    """

    directory: Path
    datasets: Mapping[DatasetId, DatasetPresentation]
    solver_contexts: Mapping[SystemId, SolverTimingContext]
    environment: RuntimeEnvironment
    measured_at: MeasuredAt
    made_from: tuple[DatasetVersion, ...]

    def record_method(self, workload: MethodWorkload, summary: MethodWorkloadSummary) -> None:
        """Write the workload's artifacts and environment, then the ``[completed]`` outcome."""
        recomputed = method_config_digest(workload.method_config)
        if workload.config_digest != recomputed:
            raise ConfigDigestMismatchError(self.directory, workload.config_digest, recomputed)
        systems = [
            SystemProvenance(tag, self.solver_contexts[tag.system_id]) for tag in workload.planned
        ]
        write_method_benchmark_artifacts(
            workload, summary, self.directory, systems=systems, datasets=self.datasets
        )
        _write_sorted_toml(
            self.directory / ENVIRONMENT_FILE,
            dict(encode_result_environment(self.environment, self.measured_at)),
        )
        _write_outcome(self.directory, MethodCompleted(), self.made_from)


@dataclass(frozen=True, slots=True)
class FileWorkflowFailureSink:
    """Write a method's blocking failure as the ``[failed]`` outcome of its result directory.

    ``made_from`` is the contents of each dataset the method was solved or fitted on.
    """

    directory: Path
    made_from: tuple[DatasetVersion, ...]

    def record(self, context: ComparisonMatrixFailureContext, exc: Exception) -> None:
        """Write the failure's location, exception type and reason into ``outcome.toml``."""
        failure = MethodFailed(context, type(exc).__name__, str(exc))
        _write_outcome(self.directory, failure, self.made_from)


def _write_outcome(
    directory: Path, outcome: MethodOutcome, made_from: tuple[DatasetVersion, ...]
) -> None:
    """Write the datasets the outcome was reached on, then the outcome, last."""
    _write_sorted_toml(directory / DATASETS_FILE, _encode_datasets(made_from))
    _write_sorted_toml(directory / OUTCOME_FILE, encode_outcome(outcome))


def _write_sorted_toml(path: Path, payload: dict[str, Json]) -> None:
    write_checkout_text(path, tomli_w.dumps(_sorted(payload)))


def _sorted(payload: dict[str, Json]) -> dict[str, Json]:
    return {
        key: _sorted(value) if isinstance(value, dict) else value
        for key, value in sorted(payload.items())
    }
