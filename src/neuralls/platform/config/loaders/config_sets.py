"""Expand the shared right-hand-side and method sets a case config names.

A case names a set by its path (``rhs_set`` on a ``[[comparisons]]`` or
``[[comparison_sweeps]]`` entry, ``method_set`` in ``[comparison_baseline]``) and is read as
if it had written the set's entries itself, so nothing after the loader knows about sets.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ValidationError

from neuralls.platform.config.context import ConfigContext, anchor
from neuralls.platform.config.loaders.toml_file import ConfigSyntaxError, RawConfigReader
from neuralls.platform.config.models.config_sets import MethodSet, RhsSet, SharedRhsRecipe
from neuralls.platform.config.models.experiments import COMPARISON_BASELINE_TABLE

_RHS_SET: Final = "rhs_set"
_METHOD_SET: Final = "method_set"
_PRECONDITIONERS: Final = "preconditioners"
_ID_KEYS: Final[Mapping[str, str]] = {"comparisons": "id", "comparison_sweeps": "id_prefix"}
"""The tables whose entries may name a set, and the key a recipe's ``id`` becomes in each."""


class ConfigSetNotFoundError(ValueError):
    """A case names a set file that does not exist.

    Attributes:
        case: The case config.
        set_file: The missing file.
    """

    def __init__(self, case: Path, set_file: Path) -> None:
        self.case = case
        self.set_file = set_file
        super().__init__(f"The case '{case}' names the set '{set_file}', which does not exist.")


class ConfigSetNotAPathError(ValueError):
    """A case names a set by something other than the path of a file.

    Attributes:
        case: The case config.
        key: The key that names the set, ``rhs_set`` or ``method_set``.
        value: What the case gives it.
    """

    def __init__(self, case: Path, key: str, value: object) -> None:
        self.case = case
        self.key = key
        self.value = value
        super().__init__(
            f"The case '{case}' sets {key} = {value!r}; it must be the path of a set file."
        )


class InvalidConfigSetError(ValueError):
    """A set file a case names is no TOML or does not hold what its kind holds.

    Attributes:
        case: The case config.
        set_file: The set.
    """

    def __init__(self, case: Path, set_file: Path, detail: ValueError) -> None:
        self.case = case
        self.set_file = set_file
        super().__init__(f"The set '{set_file}', which the case '{case}' names, is wrong: {detail}")


class RhsSetOverrideError(ValueError):
    """An entry names a right-hand-side set and also sets a key the set's recipes own.

    Attributes:
        case: The case config.
        set_file: The set.
        keys: The keys of the entry that belong to the recipes, sorted.
    """

    def __init__(self, case: Path, set_file: Path, keys: tuple[str, ...]) -> None:
        self.case = case
        self.set_file = set_file
        self.keys = keys
        super().__init__(
            f"The case '{case}' names the set '{set_file}' in an entry that also sets "
            f"{list(keys)}; write a recipe that differs from the set as an entry of its own."
        )


def expand_config_sets(
    raw: Mapping[str, Any], ctx: ConfigContext, read_config: RawConfigReader
) -> dict[str, Any]:
    """``raw`` with every named set replaced by the entries it holds.

    A right-hand-side set's entries take the place of the entry naming it; a method set's
    methods come before the case's own.

    Raises:
        ConfigSetNotAPathError: ``rhs_set`` or ``method_set`` is not text.
        ConfigSetNotFoundError: A named set does not exist.
        InvalidConfigSetError: A set file is no TOML or does not hold what its kind holds.
        RhsSetOverrideError: An entry sets a key its set's recipes own.
    """
    expanded = dict(raw)
    for table, id_key in _ID_KEYS.items():
        entries = raw.get(table)
        if isinstance(entries, list):
            expanded[table] = [
                solved
                for entry in entries
                for solved in _rhs_entries(entry, id_key, ctx, read_config)
            ]
    baseline = raw.get(COMPARISON_BASELINE_TABLE)
    if isinstance(baseline, dict) and _METHOD_SET in baseline:
        expanded[COMPARISON_BASELINE_TABLE] = _with_method_set(baseline, ctx, read_config)
    return expanded


def config_set_files(raw: Mapping[str, Any], ctx: ConfigContext) -> tuple[Path, ...]:
    """The set files a raw case config names, each once."""
    return tuple(dict.fromkeys(anchor(name, ctx) for name in _set_names(raw)))


def _set_names(raw: Mapping[str, Any]) -> Iterator[str]:
    for table in _ID_KEYS:
        for entry in raw.get(table, []):
            if _RHS_SET in entry:
                yield entry[_RHS_SET]
    baseline = raw.get(COMPARISON_BASELINE_TABLE, {})
    if _METHOD_SET in baseline:
        yield baseline[_METHOD_SET]


def _rhs_entries(
    entry: object, id_key: str, ctx: ConfigContext, read_config: RawConfigReader
) -> list[object]:
    """The entries one entry stands for: itself, or one per recipe of the set it names."""
    if not isinstance(entry, dict) or _RHS_SET not in entry:
        return [entry]
    set_file, table = _read_set(entry[_RHS_SET], _RHS_SET, RhsSet, ctx, read_config)
    binding = {key: value for key, value in entry.items() if key != _RHS_SET}
    recipe_keys = {id_key if key == "id" else key for key in SharedRhsRecipe.model_fields}
    if clash := tuple(sorted(recipe_keys & binding.keys())):
        raise RhsSetOverrideError(ctx.config_path, set_file, clash)
    return [
        {
            **binding,
            **{id_key if key == "id" else key: value for key, value in recipe.items()},
        }
        for recipe in table["recipes"]
    ]


def _with_method_set(
    baseline: Mapping[str, Any], ctx: ConfigContext, read_config: RawConfigReader
) -> dict[str, Any]:
    """The ``[comparison_baseline]`` table listing its set's methods, then its own."""
    _, table = _read_set(baseline[_METHOD_SET], _METHOD_SET, MethodSet, ctx, read_config)
    methods = [*table[_PRECONDITIONERS]]
    own = baseline.get(_PRECONDITIONERS, [])
    if isinstance(own, list):
        methods.extend(own)
    rest = {key: value for key, value in baseline.items() if key != _METHOD_SET}
    return {**rest, _PRECONDITIONERS: methods}


def _read_set(
    name: object, key: str, kind: type[BaseModel], ctx: ConfigContext, read_config: RawConfigReader
) -> tuple[Path, Mapping[str, Any]]:
    """The file and raw table of the set ``name`` points at, checked to be one of its ``kind``."""
    if not isinstance(name, str):
        raise ConfigSetNotAPathError(ctx.config_path, key, name)
    set_file = anchor(name, ctx)
    try:
        table = read_config(set_file)
        kind.model_validate(table, context=ctx.as_pydantic_context())
    except FileNotFoundError as missing:
        raise ConfigSetNotFoundError(ctx.config_path, set_file) from missing
    except (ConfigSyntaxError, ValidationError) as error:
        raise InvalidConfigSetError(ctx.config_path, set_file, error) from error
    return set_file, table
