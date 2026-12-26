"""The files under ``configs/rhs`` and ``configs/method_sets`` that several cases share.

A set holds only what its cases have in common. What a case decides itself (the matrix
dataset, the number of draws, the matrices of a sweep) stays in the case, so no key can be
set in both places. The recipe and method tables are kept raw here: they are validated as
part of the case they expand into.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SharedRhsRecipe(BaseModel):
    """One right-hand side of a set.

    Attributes:
        id: The entry's ``id`` in ``[[comparisons]]`` and its ``id_prefix`` in
            ``[[comparison_sweeps]]``; a comparison without one gets the id the case fills in.
        rhs_source: The source table of the entry.
        seed: The entry's base seed.
    """

    id: str | None = Field(default=None, min_length=1)
    rhs_source: dict[str, object]
    seed: int | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class RhsSet(BaseModel):
    """A ``configs/rhs/<set>.toml`` file: ``[[recipes]]``, in the order a case solves them."""

    recipes: tuple[SharedRhsRecipe, ...] = Field(min_length=1)

    model_config = ConfigDict(extra="forbid", frozen=True)


class MethodSet(BaseModel):
    """A ``configs/method_sets/<set>.toml`` file: ``[[preconditioners]]``, as a case lists them."""

    preconditioners: tuple[dict[str, object], ...] = Field(min_length=1)

    model_config = ConfigDict(extra="forbid", frozen=True)
