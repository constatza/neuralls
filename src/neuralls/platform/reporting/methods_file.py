"""A report's ``methods.toml``: the result each method had, cited by path and digest.

The report writes it and publishing reads it back, so both sides of the format live here.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

from neuralls.domain.solver.models.cost import OfflineStages, StageCost
from neuralls.platform.reporting.offline_cost_codec import decode_stage, encode_stage
from neuralls.platform.reporting.result_envelope import OutcomeTable
from neuralls.platform.reporting.stored_benchmark import (
    ReadCompleted,
    ReadFailed,
    ReadOutcome,
    ResultMissing,
)
from neuralls.shared.digest import Digest, parse_digest
from neuralls.shared.types import PreconditionerName

METHODS_FILE: Final = "methods.toml"
"""The result each method of the report was read from."""


MISSING_OUTCOME: Final = "missing"
"""What ``methods.toml`` states for a method that has no result directory."""


GENERATION_FIELD: Final = "generation"
"""``methods.toml`` table of a completed method: the generation its fit read, charged once."""


OFFLINE_FIELD: Final = "offline"
"""``methods.toml`` table of a completed method: generation and fit together."""


def methods_payload(reads: Sequence[ReadOutcome]) -> dict[str, dict[str, dict[str, object]]]:
    """``methods.toml`` as TOML-ready data: each method's result path, digest and outcome.

    A completed method also states its charged generation and its whole offline cost, each a
    stage table whose status says whether it applies, is known or is unavailable, so an
    unknown cost is stated, never a zero. A method without a result directory is listed with
    its path and the ``missing`` outcome.
    """
    return {"methods": {str(read.method): _method_entry(read) for read in reads}}


def _method_entry(read: ReadOutcome) -> dict[str, object]:
    match read:
        case ReadCompleted(path=path, digest=digest, generation=generation, result=result):
            offline = OfflineStages(generation=generation, fit=result.method.fit)
            return {
                "path": path.as_posix(),
                "digest": digest,
                "outcome": OutcomeTable.COMPLETED.value,
                GENERATION_FIELD: encode_stage(offline.charged_generation()),
                OFFLINE_FIELD: encode_stage(offline.combined()),
            }
        case ReadFailed(path=path, digest=digest):
            return {"path": path.as_posix(), "digest": digest, "outcome": OutcomeTable.FAILED.value}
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
        offline: Generation and fit together.
    """

    method: PreconditionerName
    path: PurePosixPath
    digest: Digest
    generation: StageCost
    offline: StageCost


@dataclass(frozen=True, slots=True)
class ListedFailed:
    """A failed method's result directory as ``methods.toml`` lists it.

    Attributes:
        method: The method.
        path: The result directory, relative to the checkout.
        digest: The `content_digest` of the directory when the report read it.
    """

    method: PreconditionerName
    path: PurePosixPath
    digest: Digest


@dataclass(frozen=True, slots=True)
class ListedMissing:
    """A method ``methods.toml`` lists without a result directory."""

    method: PreconditionerName
    path: PurePosixPath


type ListedResult = ListedCompleted | ListedFailed
"""A method ``methods.toml`` lists with a result directory the report read."""


type ListedMethod = ListedResult | ListedMissing
"""One method of a report as its ``methods.toml`` lists it."""


def read_methods_file(path: Path) -> tuple[ListedMethod, ...]:
    """Every method ``methods.toml`` at ``path`` lists, in file order.

    Raises:
        KeyError: An entry lacks a field its outcome requires.
        TypeError: A field has the wrong type.
        ValueError: An outcome is unknown, or a digest or a cost malformed.
    """
    entries = tomllib.loads(path.read_text(encoding="utf-8"))["methods"]
    return tuple(_listed(PreconditionerName(name), entry) for name, entry in entries.items())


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
                offline=decode_stage(entry[OFFLINE_FIELD], OFFLINE_FIELD),
            )
        case OutcomeTable.FAILED:
            return ListedFailed(method, location, digest)
        case unreachable:
            assert_never(unreachable)


def _text(entry: Mapping[str, object], key: str) -> str:
    value = entry[key]
    if not isinstance(value, str):
        raise TypeError(f"methods.toml field {key} must be a string")
    return value
