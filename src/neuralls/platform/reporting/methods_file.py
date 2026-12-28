"""A report's ``methods.toml``: the machine and the result each method had, cited by path and digest.

The report writes it; publishing and every analysis over several reports read it back, so both
sides of the format live here.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

from neuralls.domain.presentation.methods import ConfiguredMethodPresentation
from neuralls.domain.solver.models.cost import OfflineStages, StageCost
from neuralls.platform.reporting.offline_cost_codec import decode_stage, encode_stage
from neuralls.platform.reporting.result_envelope import OutcomeTable
from neuralls.platform.reporting.stored_benchmark import (
    ReadCompleted,
    ReadFailed,
    ReadOutcome,
    ResultMissing,
)
from neuralls.platform.storage.facts_codec import (
    decode_method_presentation,
    encode_method_presentation,
)
from neuralls.shared.digest import Digest, parse_digest
from neuralls.shared.runtime_environment import MachineEnvironment, decode_machine, encode_machine
from neuralls.shared.types import PreconditionerName

METHODS_FILE: Final = "methods.toml"
"""The result each method of the report was read from."""


MISSING_OUTCOME: Final = "missing"
"""What ``methods.toml`` states for a method that has no result directory."""


GENERATION_FIELD: Final = "generation"
"""``methods.toml`` table of a completed method: the generation its fit read, charged once."""


OFFLINE_FIELD: Final = "offline"
"""``methods.toml`` table of a completed method: generation and fit together."""


FIT_FIELD: Final = "fit"
"""``methods.toml`` table of a completed method: its fit alone, as measured or recorded."""


PRESENTATION_FIELD: Final = "presentation"
"""``methods.toml`` table of a method with a result: its configured scientific presentation."""


MACHINE_FIELD: Final = "machine"
"""``methods.toml`` root table: the machine every completed method was timed on."""


def methods_payload(
    machine: MachineEnvironment, reads: Sequence[ReadOutcome]
) -> dict[str, dict[str, object]]:
    """``methods.toml`` as TOML-ready data: the machine, then each method's result.

    A method is listed with its result path, digest and outcome, and with its configured
    presentation whenever it has a result, so a reader matches methods across reports by their
    facts and never by their names. A completed method also states its charged generation, its
    fit and its whole offline cost, each a stage table whose status says whether it applies, is
    known or is unavailable, so an unknown cost is stated, never a zero. A method without a
    result directory is listed with its path and the ``missing`` outcome.
    """
    return {
        MACHINE_FIELD: dict(encode_machine(machine)),
        "methods": {str(read.method): _method_entry(read) for read in reads},
    }


def _method_entry(read: ReadOutcome) -> dict[str, object]:
    match read:
        case ReadCompleted(path=path, digest=digest, generation=generation, result=result):
            offline = OfflineStages(generation=generation, fit=result.method.fit)
            return {
                "path": path.as_posix(),
                "digest": digest,
                "outcome": OutcomeTable.COMPLETED.value,
                GENERATION_FIELD: encode_stage(offline.charged_generation()),
                FIT_FIELD: encode_stage(offline.fit_stage()),
                OFFLINE_FIELD: encode_stage(offline.combined()),
                PRESENTATION_FIELD: encode_method_presentation(
                    result.method.presentation.prepared.configured
                ),
            }
        case ReadFailed(path=path, digest=digest, presentation=presentation):
            return {
                "path": path.as_posix(),
                "digest": digest,
                "outcome": OutcomeTable.FAILED.value,
                PRESENTATION_FIELD: encode_method_presentation(presentation.configured),
            }
        case ResultMissing(path=path):
            return {"path": path.as_posix(), "outcome": MISSING_OUTCOME}
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class ListedCompleted:
    """A completed method's result directory as ``methods.toml`` lists it.

    Attributes:
        method: The method.
        path: The result directory, relative to the checkout.
        digest: The `content_digest` of the directory when the report read it.
        generation: The generation its fit read, as the report charged it.
        fit: Its fit alone.
        offline: Generation and fit together.
        presentation: The method as configured, by its scientific facts.
    """

    method: PreconditionerName
    path: PurePosixPath
    digest: Digest
    generation: StageCost
    fit: StageCost
    offline: StageCost
    presentation: ConfiguredMethodPresentation


@dataclass(frozen=True, slots=True)
class ListedFailed:
    """A failed method's result directory as ``methods.toml`` lists it.

    Attributes:
        method: The method.
        path: The result directory, relative to the checkout.
        digest: The `content_digest` of the directory when the report read it.
        presentation: The method as configured, by its scientific facts.
    """

    method: PreconditionerName
    path: PurePosixPath
    digest: Digest
    presentation: ConfiguredMethodPresentation


@dataclass(frozen=True, slots=True)
class ListedMissing:
    """A method ``methods.toml`` lists without a result directory."""

    method: PreconditionerName
    path: PurePosixPath


type ListedResult = ListedCompleted | ListedFailed
"""A method ``methods.toml`` lists with a result directory the report read."""


type ListedMethod = ListedResult | ListedMissing
"""One method of a report as its ``methods.toml`` lists it."""


@dataclass(frozen=True, slots=True)
class MethodsFile:
    """A report's ``methods.toml`` read back.

    Attributes:
        machine: The machine every completed method of the report was timed on.
        methods: Every method the report lists, in file order.
    """

    machine: MachineEnvironment
    methods: tuple[ListedMethod, ...]


def read_methods_file(path: Path) -> MethodsFile:
    """The machine and every method ``methods.toml`` at ``path`` lists.

    Raises:
        KeyError: The file lacks a root table, or an entry a field its outcome requires.
        TypeError: A field has the wrong type.
        ValueError: An outcome is unknown, or a digest, a cost, a presentation or the machine
            malformed.
    """
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    return MethodsFile(
        machine=decode_machine(document[MACHINE_FIELD]),
        methods=tuple(
            _listed(PreconditionerName(name), entry) for name, entry in document["methods"].items()
        ),
    )


def _listed(method: PreconditionerName, entry: Mapping[str, object]) -> ListedMethod:
    location = PurePosixPath(_text(entry, "path"))
    outcome = _text(entry, "outcome")
    if outcome == MISSING_OUTCOME:
        return ListedMissing(method, location)
    digest = parse_digest(_text(entry, "digest"))
    match OutcomeTable(outcome):
        case OutcomeTable.COMPLETED:
            return ListedCompleted(
                method,
                location,
                digest,
                generation=decode_stage(entry[GENERATION_FIELD], GENERATION_FIELD),
                fit=decode_stage(entry[FIT_FIELD], FIT_FIELD),
                offline=decode_stage(entry[OFFLINE_FIELD], OFFLINE_FIELD),
                presentation=_presentation(entry),
            )
        case OutcomeTable.FAILED:
            return ListedFailed(method, location, digest, _presentation(entry))
        case unreachable:
            assert_never(unreachable)


def _presentation(entry: Mapping[str, object]) -> ConfiguredMethodPresentation:
    payload = entry[PRESENTATION_FIELD]
    if not isinstance(payload, dict):
        raise TypeError(f"methods.toml field {PRESENTATION_FIELD} must be a table")
    return decode_method_presentation(payload)


def _text(entry: Mapping[str, object], key: str) -> str:
    value = entry[key]
    if not isinstance(value, str):
        raise TypeError(f"methods.toml field {key} must be a string")
    return value
