"""Render one member of a ``*.sweep.toml`` spec as a dataset config mapping, in memory.

A sweep spec is an ordinary dataset config except that exactly one field of its single
``[[generation.strategy]]`` table is a list of values, and an optional top-level
``id_template`` names each member (``{value}`` stands for the member's value; without it
a member's id is ``<spec id>-<value>``). A member is the spec with that field set to one of
its values and the id rendered; every other section is copied as written.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from neuralls.platform.config.models.dataset_source import SweepValue

ID_TEMPLATE_KEY = "id_template"


class SweepValueNotListed(ValueError):
    """A sweep member names a value its spec's swept field does not list."""

    def __init__(self, value: SweepValue, field: str, listed: tuple[object, ...]) -> None:
        super().__init__(
            f"Sweep value {value!r} is not one of the spec's {field} values {list(listed)}."
        )
        self.value = value
        self.field = field
        self.listed = listed


def _strategy(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """The spec's single ``[[generation.strategy]]`` table."""
    generation = spec.get("generation")
    strategies = generation.get("strategy") if isinstance(generation, Mapping) else None
    match strategies:
        case [Mapping() as strategy]:
            return strategy
        case _:
            raise ValueError("A sweep spec declares exactly one [[generation.strategy]] table.")


def swept_field(spec: Mapping[str, Any]) -> tuple[str, tuple[object, ...]]:
    """The name and values of the one list-valued field of the spec's strategy."""
    lists = [(key, value) for key, value in _strategy(spec).items() if isinstance(value, list)]
    if len(lists) != 1:
        names = ", ".join(key for key, _ in lists) or "none"
        raise ValueError(
            f"A sweep spec's strategy has exactly one list-valued field, found: {names}."
        )
    field, values = lists[0]
    if not values:
        raise ValueError(f"A sweep spec's swept field '{field}' lists no values.")
    return field, tuple(values)


def sweep_member_raw(spec: Mapping[str, Any], value: SweepValue) -> dict[str, Any]:
    """The dataset config mapping of the spec's member at ``value``.

    Raises:
        SweepValueNotListed: ``value`` is not one of the swept field's values.
        ValueError: The spec is not a sweep spec.
    """
    field, listed = swept_field(spec)
    if value not in listed:
        raise SweepValueNotListed(value, field, listed)
    member = copy.deepcopy(dict(spec))
    id_template = member.pop(ID_TEMPLATE_KEY, f"{spec.get('id')}-{{value}}")
    member["id"] = str(id_template).format(value=value)
    member["generation"]["strategy"][0][field] = value
    return member
