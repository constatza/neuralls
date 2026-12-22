"""A compare method's result directory: its workload artifacts, environment and outcome as files.

One method runs in one process and writes one directory, with no tracking store. A completed
method writes the ``MethodBenchmarkArtifacts`` set, ``environment.toml`` and, last,
``outcome.toml`` holding ``[completed]``; a blocking failure writes ``outcome.toml`` holding
``[failed]``. Because the outcome is written last, a directory whose outcome reads
``[completed]`` holds every other artifact. The TOML files written here sort their keys, so
equal content gives equal bytes.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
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
from neuralls.shared.digest import Digest, Json
from neuralls.shared.runtime_environment import (
    CheckoutRevision,
    RuntimeEnvironment,
    Unreported,
    encode_environment,
)
from neuralls.shared.types import DatasetId, SystemId
from neuralls.shared.workflow_failures import ComparisonMatrixFailureContext

ENVIRONMENT_FILE = Path("environment.toml")
"""The execution environment the method was timed in."""

OUTCOME_FILE = Path("outcome.toml")
"""Whether the method completed or failed; written last."""

RESULTS_DIRNAME: Final = "results"
"""The checkout directory every compare method's result directory lies under."""


def result_location(key: CaseConfigKey, method: str) -> PurePosixPath:
    """``results/<case>/<config>/<method>``, relative to the checkout root.

    Args:
        key: The case config.
        method: The method's result identifier.
    """
    return PurePosixPath(RESULTS_DIRNAME, key.case, key.config, method)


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
    environment. The workload's config digest must be the digest of its method configuration,
    so a reader can check it against the stored ``method_config.toml``.
    """

    directory: Path
    datasets: Mapping[DatasetId, DatasetPresentation]
    solver_contexts: Mapping[SystemId, SolverTimingContext]
    environment: RuntimeEnvironment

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
            self.directory / ENVIRONMENT_FILE, dict(encode_environment(self.environment))
        )
        _write_outcome(self.directory, MethodCompleted())


@dataclass(frozen=True, slots=True)
class FileWorkflowFailureSink:
    """Write a method's blocking failure as the ``[failed]`` outcome of its result directory."""

    directory: Path

    def record(self, context: ComparisonMatrixFailureContext, exc: Exception) -> None:
        """Write the failure's location, exception type and reason into ``outcome.toml``."""
        _write_outcome(self.directory, MethodFailed(context, type(exc).__name__, str(exc)))


def _write_outcome(directory: Path, outcome: MethodOutcome) -> None:
    _write_sorted_toml(directory / OUTCOME_FILE, encode_outcome(outcome))


def _write_sorted_toml(path: Path, payload: dict[str, Json]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tomli_w.dumps(_sorted(payload)).encode("utf-8"))


def _sorted(payload: dict[str, Json]) -> dict[str, Json]:
    return {
        key: _sorted(value) if isinstance(value, dict) else value
        for key, value in sorted(payload.items())
    }
