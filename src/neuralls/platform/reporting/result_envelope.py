"""The envelope of a stage's result directory: what every operation writes beside its payload.

A stage that computes results writes them into ``results/<case>/<config>/<operation>/<subject>``.
Whatever its payload, the directory states the execution environment and when the measurement
started (``environment.toml``) and, last, how the stage ended (``outcome.toml``). Because the
outcome is written last, a directory whose outcome reads ``[completed]`` holds every other file.
An operation's own failure is an outcome it records, not an error of its stage.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

import tomli_w

from neuralls.domain.pipeline.operation import OperationName, subject_segment
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.storage.text_files import write_checkout_text
from neuralls.shared.digest import Json
from neuralls.shared.runtime_environment import (
    EnvironmentFieldsError,
    RuntimeEnvironment,
    decode_environment,
    encode_environment,
)

ENVIRONMENT_FILE = Path("environment.toml")
"""The execution environment the results were measured in."""

OUTCOME_FILE = Path("outcome.toml")
"""Whether the stage's work completed or failed; written last."""

MEASURED_AT_FIELD: Final = "measured_at"
"""The ``environment.toml`` key, beside the environment's, of when the measurement started."""

RESULTS_DIRNAME: Final = "results"
"""The checkout directory every result directory lies under."""


def result_location(key: CaseConfigKey, operation: OperationName, subject: str) -> PurePosixPath:
    """``results/<case>/<config>/<operation>/<subject>``, relative to the checkout root.

    Args:
        key: The experiment.
        operation: The operation that writes it.
        subject: The subject's full name; the directory is its `subject_segment`.
    """
    return PurePosixPath(
        RESULTS_DIRNAME, key.case, key.config, operation.value, subject_segment(subject)
    )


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
    """When a measurement started, a UTC instant.

    DVC's run cache can restore a result directory from an earlier run of the same deps, so a
    report may join results measured months apart; this time, stored in ``environment.toml``,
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


type ContextValue = str | int
"""A value locating a failure: a name or a number."""


@dataclass(frozen=True, slots=True)
class Completed:
    """The stage's work ran to the end; its result directory holds its whole payload."""


@dataclass(frozen=True, slots=True)
class Failed:
    """The stage's work stopped at a blocking failure of its own.

    Attributes:
        exception_type: The class name of the exception that stopped it.
        reason: The exception's message.
        context: Where it failed, in the operation's own terms.
    """

    exception_type: str
    reason: str
    context: Mapping[str, ContextValue]


type StageOutcome = Completed | Failed
"""How the work of a result directory ended."""


class OutcomeTable(StrEnum):
    """The table ``outcome.toml`` holds; ``methods.toml`` names a read result's outcome by it."""

    COMPLETED = "completed"
    FAILED = "failed"


class _FailedKey(StrEnum):
    """The keys of ``[failed]``."""

    EXCEPTION_TYPE = "exception_type"
    REASON = "reason"
    CONTEXT = "context"


def encode_outcome(outcome: StageOutcome) -> dict[str, Json]:
    """The ``outcome.toml`` payload of ``outcome``."""
    match outcome:
        case Completed():
            return {OutcomeTable.COMPLETED.value: {}}
        case Failed(exception_type=exception_type, reason=reason, context=context):
            return {
                OutcomeTable.FAILED.value: {
                    _FailedKey.EXCEPTION_TYPE.value: exception_type,
                    _FailedKey.REASON.value: reason,
                    _FailedKey.CONTEXT.value: dict(context),
                }
            }
        case unreachable:
            assert_never(unreachable)


def decode_outcome(payload: Mapping[str, object]) -> StageOutcome:
    """Rebuild an outcome from its ``outcome.toml`` payload.

    Raises:
        ValueError: The payload is not one ``[completed]`` or ``[failed]`` table with its keys.
        TypeError: A value has another type.
    """
    match payload:
        case {OutcomeTable.COMPLETED.value: dict() as completed} if (
            len(payload) == 1 and not completed
        ):
            return Completed()
        case {OutcomeTable.FAILED.value: dict() as failed} if len(payload) == 1:
            return _decode_failed(failed)
        case _:
            raise ValueError(
                f"an outcome is one [completed] or [failed] table, got {sorted(payload)}"
            )


def _decode_failed(failed: Mapping[str, object]) -> Failed:
    if set(failed) != set(_FailedKey):
        raise ValueError(f"a [failed] outcome has the fields {sorted(_FailedKey)}")
    context = failed[_FailedKey.CONTEXT]
    if not isinstance(context, dict):
        raise TypeError("[failed.context] must be a TOML table")
    return Failed(
        exception_type=_text(failed, _FailedKey.EXCEPTION_TYPE),
        reason=_text(failed, _FailedKey.REASON),
        context={str(key): _context_value(str(key), value) for key, value in context.items()},
    )


def _text(table: Mapping[str, object], key: str) -> str:
    value = table[key]
    if not isinstance(value, str):
        raise TypeError(f"outcome field {key} must be a string")
    return value


def _context_value(key: str, value: object) -> ContextValue:
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise TypeError(f"outcome context {key} must be a string or an integer")
    return value


def write_environment(
    directory: Path, environment: RuntimeEnvironment, measured_at: MeasuredAt
) -> None:
    """Write ``environment.toml`` of the result directory ``directory``."""
    write_sorted_toml(
        directory / ENVIRONMENT_FILE, dict(encode_result_environment(environment, measured_at))
    )


def read_environment(directory: Path) -> tuple[RuntimeEnvironment, MeasuredAt]:
    """The environment the results in ``directory`` were measured in, and when.

    Raises:
        TypeError: A field is not text.
        Every error of `decode_result_environment`.
    """
    payload = tomllib.loads((directory / ENVIRONMENT_FILE).read_text(encoding="utf-8"))
    if not all(isinstance(value, str) for value in payload.values()):
        raise TypeError(f"every field of {directory / ENVIRONMENT_FILE} must be a string")
    return decode_result_environment({key: str(value) for key, value in payload.items()})


def write_outcome(directory: Path, outcome: StageOutcome) -> None:
    """Write ``outcome.toml`` of the result directory ``directory``, its last file."""
    write_sorted_toml(directory / OUTCOME_FILE, encode_outcome(outcome))


def read_outcome(directory: Path) -> StageOutcome:
    """How the work of the result directory ``directory`` ended.

    Raises:
        FileNotFoundError: It has no ``outcome.toml``: the stage that wrote it did not finish.
    """
    return decode_outcome(tomllib.loads((directory / OUTCOME_FILE).read_text(encoding="utf-8")))


def write_sorted_toml(path: Path, payload: dict[str, Json]) -> None:
    """Write ``payload`` with sorted keys, so equal content gives equal bytes."""
    write_checkout_text(path, tomli_w.dumps(_sorted(payload)))


def _sorted(payload: dict[str, Json]) -> dict[str, Json]:
    return {
        key: _sorted(value) if isinstance(value, dict) else value
        for key, value in sorted(payload.items())
    }
