"""``run_names.toml``: the scientific text that names each run a report is published as.

A run name renders typed presentations under the case's notation, which only the report reads,
so the report renders every name once and publishing reads them back instead of the case
config. The file holds the session's title, the name of each method with a result (completed
or failed) keyed by its result identifier, and each scope below the root with the identity
that places it in the tree. Reading it back checks every value is text, every scope's
ancestors below the root are named too, and every method a publish logs has a name.
"""

from __future__ import annotations

import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, assert_never

import tomli_w

from neuralls.domain.solver.models.report_scope import (
    AllMatrixSets,
    MatrixSet,
    MatrixSetRhsType,
    ReportScope,
    parent_scope,
)
from neuralls.platform.storage.facts_codec import decode_recipe, encode_recipe
from neuralls.shared.types import DatasetId, PreconditionerName

RUN_NAMES_FILE: Final = "run_names.toml"
"""The report root's file of run names."""


@dataclass(frozen=True, slots=True)
class RunNames:
    """What a published report names its runs.

    Attributes:
        session: The rendered title of the compare session.
        methods: The rendered name of each completed or failed method's run.
        scopes: The rendered name of the run of each scope below the root, ancestors included.
    """

    session: str
    methods: Mapping[PreconditionerName, str]
    scopes: Mapping[ReportScope, str]


def write_run_names(path: Path, names: RunNames) -> None:
    """Write ``names`` to ``path``."""
    payload = {
        "session": names.session,
        "methods": {str(method): name for method, name in sorted(names.methods.items())},
        "scopes": [_encode_scope(scope, name) for scope, name in names.scopes.items()],
    }
    path.write_bytes(tomli_w.dumps(payload).encode("utf-8"))


class MalformedRunNamesError(ValueError):
    """A ``run_names.toml`` value is not of the form the report writes.

    Attributes:
        path: The file.
        field: The field that is malformed.
    """

    def __init__(self, path: Path, field: str) -> None:
        self.path = path
        self.field = field
        super().__init__(f"'{path}' holds a malformed {field}; re-run the report")


class IncompleteRunNamesError(ValueError):
    """A ``run_names.toml`` names neither some methods a publish logs nor some scopes' parents.

    Attributes:
        path: The file.
        methods: The methods it does not name.
        scopes: The ancestor scopes it does not name.
    """

    def __init__(
        self,
        path: Path,
        methods: tuple[PreconditionerName, ...],
        scopes: tuple[ReportScope, ...],
    ) -> None:
        self.path = path
        self.methods = methods
        self.scopes = scopes
        super().__init__(
            f"'{path}' names no run for the methods {list(methods)} and the scopes "
            f"{list(scopes)}; re-run the report"
        )


def read_run_names(path: Path, methods: Collection[PreconditionerName]) -> RunNames:
    """Read the run names a report wrote, requiring a name for each of ``methods``.

    Raises:
        MalformedRunNamesError: A value is missing or not of the form the report writes.
        IncompleteRunNamesError: A method of ``methods``, or a named scope's ancestor below
            the root, has no name.
    """
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    names = RunNames(
        session=_text(payload.get("session"), path, "session"),
        methods={
            PreconditionerName(method): _text(name, path, f"name of method {method!r}")
            for method, name in _table(payload.get("methods"), path, "methods").items()
        },
        scopes=dict(
            _decode_scope(entry, path) for entry in _list(payload.get("scopes"), path, "scopes")
        ),
    )
    missing_methods = tuple(method for method in methods if method not in names.methods)
    missing_scopes = tuple(
        dict.fromkeys(
            ancestor
            for scope in names.scopes
            for ancestor in _ancestors(scope)
            if ancestor not in names.scopes
        )
    )
    if missing_methods or missing_scopes:
        raise IncompleteRunNamesError(path, missing_methods, missing_scopes)
    return names


def _ancestors(scope: ReportScope) -> tuple[ReportScope, ...]:
    """The scopes containing ``scope``, below the root."""
    parent = parent_scope(scope)
    match parent:
        case None | AllMatrixSets():
            return ()
        case MatrixSet() | MatrixSetRhsType():
            return (parent, *_ancestors(parent))
        case unreachable:
            assert_never(unreachable)


def _text(value: object, path: Path, field: str) -> str:
    if not isinstance(value, str):
        raise MalformedRunNamesError(path, field)
    return value


def _table(value: object, path: Path, field: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise MalformedRunNamesError(path, field)
    return value


def _list(value: object, path: Path, field: str) -> list[object]:
    if not isinstance(value, list):
        raise MalformedRunNamesError(path, field)
    return value


def _encode_scope(scope: ReportScope, name: str) -> dict[str, Any]:
    match scope:
        case AllMatrixSets():
            raise ValueError("the root scope's run is named by its session, not by the report")
        case MatrixSet(dataset=dataset):
            return {"name": name, "dataset": str(dataset)}
        case MatrixSetRhsType(dataset=dataset, recipe=recipe):
            return {"name": name, "dataset": str(dataset), "recipe": encode_recipe(recipe)}
        case unreachable:
            assert_never(unreachable)


def _decode_scope(value: object, path: Path) -> tuple[ReportScope, str]:
    entry = _table(value, path, "scope entry")
    name = _text(entry.get("name"), path, "scope name")
    dataset = DatasetId(_text(entry.get("dataset"), path, "scope dataset"))
    match set(entry):
        case fields if fields == {"name", "dataset"}:
            return MatrixSet(dataset), name
        case fields if fields == {"name", "dataset", "recipe"}:
            recipe = _table(entry["recipe"], path, "scope recipe")
            return MatrixSetRhsType(dataset, decode_recipe(recipe)), name
        case _:
            raise MalformedRunNamesError(path, "scope entry")
