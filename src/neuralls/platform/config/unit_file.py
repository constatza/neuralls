"""The unit file of a pipeline stage: which operation runs it, on what, and the config it reads.

``neuralls stage <unit>`` learns everything from the file, never from where it lies. Its first
keys are the header: ``operation``, then for a stage of an experiment ``experiment``
(``<case>/<config>``), then for one of several stages of its operation ``subject``. Every other
key is the config the operation reads, at the document's top level::

    operation = "compare"
    experiment = "ani-64k/default"
    subject = "sa"

    [comparison_baseline]
    ...
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, assert_never

from neuralls.domain.pipeline.operation import OperationName, OperationNameError
from neuralls.platform.config.case_path import CaseConfigKey

type TomlValue = str | int | float | bool | list[TomlValue] | dict[str, TomlValue]
"""A value TOML can write: no null."""


@dataclass(frozen=True, slots=True)
class SharedUnit:
    """A unit of no experiment: its stage writes data every experiment may read."""


@dataclass(frozen=True, slots=True)
class ExperimentUnit:
    """The unit of the one stage of its operation in an experiment.

    Attributes:
        key: The experiment.
    """

    key: CaseConfigKey


@dataclass(frozen=True, slots=True)
class SubjectUnit:
    """The unit of one of several stages of its operation in an experiment.

    Attributes:
        key: The experiment.
        subject: The subject's full name; paths hold its `subject_segment`.
    """

    key: CaseConfigKey
    subject: str


type UnitScope = SharedUnit | ExperimentUnit | SubjectUnit
"""What a unit's stage works for: every experiment, one experiment, or one subject of it."""


@dataclass(frozen=True, slots=True)
class UnitFile:
    """A unit file read from disk, its config not yet validated.

    Attributes:
        operation: The operation that runs it.
        scope: What it runs on.
        config: The TOML mapping of the config, without the header.
    """

    operation: OperationName
    scope: UnitScope
    config: Mapping[str, object]


class UnitRejection(StrEnum):
    """Why a file is no unit, or not the unit an operation reads."""

    NO_OPERATION = "it names no `operation`"
    MALFORMED_OPERATION = "its `operation` is no operation name"
    MALFORMED_EXPERIMENT = "its `experiment` is not `<case>/<config>`"
    MALFORMED_SUBJECT = "its `subject` is no non-empty text of an experiment's unit"
    OTHER_SCOPE = "it is of another scope than its operation reads"


class InvalidUnitError(ValueError):
    """A file ``neuralls stage`` cannot run.

    Attributes:
        path: The file.
        reason: What is wrong with it.
    """

    def __init__(self, path: Path, reason: UnitRejection) -> None:
        super().__init__(f"'{path}' is not a pipeline unit: {reason.value}.")
        self.path = path
        self.reason = reason


class _Key(StrEnum):
    """The header's keys, shared by its writer and reader."""

    OPERATION = "operation"
    EXPERIMENT = "experiment"
    SUBJECT = "subject"


_HEADER: Final = frozenset(_Key)
_KEY_SEPARATOR: Final = "/"


def unit_document(
    operation: OperationName, scope: UnitScope, config: Mapping[str, TomlValue]
) -> dict[str, TomlValue]:
    """The unit file's TOML mapping: the header, then ``config``."""
    header: dict[str, TomlValue] = {_Key.OPERATION.value: operation.value}
    match scope:
        case SharedUnit():
            pass
        case ExperimentUnit(key=key):
            header[_Key.EXPERIMENT.value] = str(key)
        case SubjectUnit(key=key, subject=subject):
            header[_Key.EXPERIMENT.value] = str(key)
            header[_Key.SUBJECT.value] = subject
        case unreachable:
            assert_never(unreachable)
    return {**header, **config}


def read_unit(path: Path) -> UnitFile:
    """Read the unit file at ``path``.

    Raises:
        InvalidUnitError: A header key is missing or malformed.
        tomllib.TOMLDecodeError: The file is no TOML.
    """
    return parse_unit(path, tomllib.loads(path.read_text(encoding="utf-8")))


def parse_unit(path: Path, document: Mapping[str, object]) -> UnitFile:
    """The unit whose file ``path`` holds ``document``.

    Raises:
        InvalidUnitError: A header key is missing or malformed.
    """
    return UnitFile(
        operation=_operation(path, document),
        scope=_scope(path, document),
        config={key: value for key, value in document.items() if key not in _HEADER},
    )


def _operation(path: Path, document: Mapping[str, object]) -> OperationName:
    match document.get(_Key.OPERATION):
        case None:
            raise InvalidUnitError(path, UnitRejection.NO_OPERATION)
        case str() as text:
            try:
                return OperationName(text)
            except OperationNameError as error:
                raise InvalidUnitError(path, UnitRejection.MALFORMED_OPERATION) from error
        case _:
            raise InvalidUnitError(path, UnitRejection.MALFORMED_OPERATION)


def _scope(path: Path, document: Mapping[str, object]) -> UnitScope:
    match document.get(_Key.EXPERIMENT), document.get(_Key.SUBJECT):
        case None, None:
            return SharedUnit()
        case str() as experiment, None:
            return ExperimentUnit(_experiment(path, experiment))
        case str() as experiment, str() as subject if subject:
            return SubjectUnit(_experiment(path, experiment), subject)
        case str() | None, _:
            raise InvalidUnitError(path, UnitRejection.MALFORMED_SUBJECT)
        case _:
            raise InvalidUnitError(path, UnitRejection.MALFORMED_EXPERIMENT)


def _experiment(path: Path, text: str) -> CaseConfigKey:
    case, _, config = text.partition(_KEY_SEPARATOR)
    try:
        return CaseConfigKey(case, config)
    except ValueError as error:
        raise InvalidUnitError(path, UnitRejection.MALFORMED_EXPERIMENT) from error


def require_experiment_unit(path: Path, unit: UnitFile) -> ExperimentUnit:
    """The experiment ``unit`` is the one unit of its operation for.

    Raises:
        InvalidUnitError: It is of no experiment, or of one subject.
    """
    match unit.scope:
        case ExperimentUnit() as scope:
            return scope
        case SharedUnit() | SubjectUnit():
            raise InvalidUnitError(path, UnitRejection.OTHER_SCOPE)
        case unreachable:
            assert_never(unreachable)


def require_subject_unit(path: Path, unit: UnitFile) -> SubjectUnit:
    """The experiment and subject of ``unit``.

    Raises:
        InvalidUnitError: It names no subject.
    """
    match unit.scope:
        case SubjectUnit() as scope:
            return scope
        case SharedUnit() | ExperimentUnit():
            raise InvalidUnitError(path, UnitRejection.OTHER_SCOPE)
        case unreachable:
            assert_never(unreachable)
