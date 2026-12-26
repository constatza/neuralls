"""The id of an assignment or comparison entry that sets none, made from what it names."""

from __future__ import annotations

from collections.abc import Mapping

ID_PATTERN = r"^[\w\-]+$"
"""What an assignment or comparison id may hold: it names stages and directories."""

_MASKED_SUFFIX = "-masked"


def with_assignment_id(entry: Mapping[str, object]) -> Mapping[str, object]:
    """``entry`` with the id ``<job>-<dataset>`` unless it sets one."""
    if "id" in entry:
        return entry
    return {**entry, "id": f"{entry.get('job', '')}-{entry.get('dataset', '')}"}


def with_comparison_id(entry: Mapping[str, object]) -> Mapping[str, object]:
    """``entry`` with the id ``<matrix dataset>-<RHS kind>[-masked]`` unless it sets one.

    A masked source is a different problem from the unmasked one of the same kind, so a case
    declaring both gets two ids.
    """
    if "id" in entry:
        return entry
    return {**entry, "id": f"{entry.get('matrix_dataset', '')}-{_rhs_name(entry)}"}


def _rhs_name(entry: Mapping[str, object]) -> str:
    source = entry.get("rhs_source")
    if not isinstance(source, Mapping):
        return ""
    mask = source.get("mask")
    masked = isinstance(mask, Mapping) and mask.get("kind") != "none"
    return f"{source.get('kind', '')}{_MASKED_SUFFIX if masked else ''}"
