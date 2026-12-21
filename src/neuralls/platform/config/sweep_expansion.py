"""Render one member of a ``*.sweep.toml`` spec as a dataset config mapping, in memory.

A sweep spec is an ordinary dataset config except that exactly one field of its single
``[[generation.strategy]]`` table is a list of values, and it names its members either by a
top-level ``id_template`` (``{value}`` stands for the member's value) or, without one, by a
non-blank ``id`` (a member's id is ``<spec id>-<value>``). A member is the spec with that field
set to one of its values and the id rendered; every other section is copied as written.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

type SweepValue = int | float | str
"""One value of a sweep spec's swept field, as TOML writes it."""

ID_TEMPLATE_KEY = "id_template"
VALUE_PLACEHOLDER = "{value}"


class SweepValueNotListed(ValueError):
    """A sweep member names a value its spec's swept field does not list."""

    def __init__(self, value: SweepValue, field: str, listed: tuple[SweepValue, ...]) -> None:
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


def _listed_value(value: object, field: str) -> SweepValue:
    """One element of the swept list: an integer, float or string, never a bool."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError(
            f"A sweep spec's swept field '{field}' lists integers, floats or strings, "
            f"got {value!r}."
        )
    return value


def swept_field(spec: Mapping[str, Any]) -> tuple[str, tuple[SweepValue, ...]]:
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
    return field, tuple(_listed_value(value, field) for value in values)


def _id_template(spec: Mapping[str, Any]) -> str:
    """The template a member's id is rendered from: ``id_template``, else ``<id>-{value}``."""
    template = spec.get(ID_TEMPLATE_KEY)
    if template is not None:
        if not isinstance(template, str) or VALUE_PLACEHOLDER not in template:
            raise ValueError(
                f"A sweep spec's '{ID_TEMPLATE_KEY}' must be a string holding "
                f"'{VALUE_PLACEHOLDER}', got {template!r}."
            )
        return template
    spec_id = spec.get("id")
    if not isinstance(spec_id, str) or not spec_id.strip():
        raise ValueError(
            f"A sweep spec names its members by a non-blank 'id' or an '{ID_TEMPLATE_KEY}'."
        )
    return f"{spec_id}-{VALUE_PLACEHOLDER}"


def sweep_member_raw(spec: Mapping[str, Any], value: SweepValue) -> dict[str, Any]:
    """The dataset config mapping of the spec's member at ``value``.

    ``value`` matches a listed element of the same type and value (``1120`` does not match
    ``1120.0``), and the member is built from that listed element.

    Raises:
        SweepValueNotListed: ``value`` is not one of the swept field's values.
        TypeError: The swept field lists a bool, table or list.
        ValueError: The spec is not a sweep spec, or names its members by neither id form.
    """
    field, listed = swept_field(spec)
    template = _id_template(spec)
    matches = [item for item in listed if type(item) is type(value) and item == value]
    if not matches:
        raise SweepValueNotListed(value, field, listed)
    member_value = matches[0]
    member = copy.deepcopy(dict(spec))
    member.pop(ID_TEMPLATE_KEY, None)
    member["id"] = template.replace(VALUE_PLACEHOLDER, str(member_value))
    member["generation"]["strategy"][0][field] = member_value
    return member
