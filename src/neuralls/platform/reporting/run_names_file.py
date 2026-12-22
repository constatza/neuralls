"""``run_names.toml``: the scientific text that names each run a report is published as.

A run name renders typed presentations under the case's notation, which only the report reads,
so the report renders every name once and publishing reads them back instead of the case
config. The file holds the session's title, each completed method's name keyed by its result
identifier, and each scope below the root with the identity that places it in the tree.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, assert_never

import tomli_w

from neuralls.domain.solver.models.report_scope import (
    AllMatrixSets,
    MatrixSet,
    MatrixSetRhsType,
    ReportScope,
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
        methods: The rendered name of each completed method's run.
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


def read_run_names(path: Path) -> RunNames:
    """Read the run names a report wrote; a malformed file raises ``KeyError`` or ``ValueError``."""
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    return RunNames(
        session=str(payload["session"]),
        methods={
            PreconditionerName(method): str(name) for method, name in payload["methods"].items()
        },
        scopes=dict(_decode_scope(entry) for entry in payload["scopes"]),
    )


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


def _decode_scope(entry: Mapping[str, Any]) -> tuple[ReportScope, str]:
    dataset = DatasetId(str(entry["dataset"]))
    match set(entry):
        case fields if fields == {"name", "dataset"}:
            return MatrixSet(dataset), str(entry["name"])
        case fields if fields == {"name", "dataset", "recipe"}:
            return MatrixSetRhsType(dataset, decode_recipe(entry["recipe"])), str(entry["name"])
        case fields:
            raise ValueError(f"a scope entry holds name, dataset and an optional recipe: {fields}")
