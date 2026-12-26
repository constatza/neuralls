"""Comparison configuration dataclasses and strict parser models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from neuralls.domain.solver.models.config import (
    ComparisonGeneral,
)
from neuralls.platform.config.context import ConfigContext, expand_config_path
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
)
from neuralls.shared.constants import (
    DEFAULT_RHS_MASK_DENSITY,
    MAX_RHS_MASK_DENSITY,
)
from neuralls.shared.digest import InputData
from neuralls.shared.types import (
    ComparisonRhsSourceKind,
    RowKind,
)


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """Runtime domain model for comparison config."""

    general: ComparisonGeneral
    preconditioners: tuple[PreconditionerConfig, ...]


class NoMask(BaseModel):
    """Keep every entry of the RHS."""

    kind: Literal["none"] = "none"
    model_config = ConfigDict(extra="forbid", frozen=True)

    @property
    def seeded(self) -> bool:
        return False


class RandomMask(BaseModel):
    """Zero all but a random subset of the RHS entries.

    ``density`` is the fraction of entries kept. It is capped at one half so a
    "sparse" system stays sparse, and is strictly positive because an all-zero
    RHS has the trivial solution.
    """

    kind: Literal["random"] = "random"
    density: float = Field(default=DEFAULT_RHS_MASK_DENSITY, gt=0.0, le=MAX_RHS_MASK_DENSITY)
    model_config = ConfigDict(extra="forbid", frozen=True)

    @property
    def seeded(self) -> bool:
        return True


type RhsMask = Annotated[NoMask | RandomMask, Field(discriminator="kind")]


class RhsSourceModelBase(BaseModel):
    """Common shape of every comparison RHS source.

    The three class-level traits are the single place a kind's behaviour is
    declared, so the planner, the scaling step and the report tables read
    them instead of keeping their own lists of kinds. A new source needs one
    model (declaring its traits) and one handler.
    """

    generated: ClassVar[bool]
    """The vector is synthesized from the source's parameters, so it is never
    rescaled by a matrix-derived scale factor."""
    seeded: ClassVar[bool]
    """The vector consumes the per-system derived seed, so each of the
    ``rhs_count`` draws needs its own."""
    single_draw: ClassVar[bool]
    """The source yields one fixed vector, so ``rhs_count`` must be 1."""

    mask: RhsMask = NoMask()
    """Applied to the RHS after the source produced it, uniformly for every kind."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    @property
    def needs_own_seed(self) -> bool:
        """Whether each of the ``rhs_count`` draws needs its own derived seed.

        A random mask consumes the seed even for sources that do not, so
        the draws of a masked dataset source get different supports.
        """
        return self.seeded or self.mask.seeded


class GaussianRhsSourceModel(RhsSourceModelBase):
    """Direct Gaussian RHS source for comparison workflows."""

    generated: ClassVar[bool] = True
    seeded: ClassVar[bool] = True
    single_draw: ClassVar[bool] = False

    kind: Literal["gaussian"] = "gaussian"
    mean: float = 0.0
    std: float = Field(default=1.0, gt=0.0)


class SinusoidalRhsSourceModel(RhsSourceModelBase):
    """Direct sinusoidal RHS source for comparison workflows: sin(omega/n * i + phi).

    omega is normalized by the vector length n (see
    domain/generation/strategies/sinusoidal_field.py), so it reads as "total
    radians swept across the vector" (e.g. 2*pi*k for k full cycles)
    independent of the system size.
    """

    generated: ClassVar[bool] = True
    seeded: ClassVar[bool] = True
    single_draw: ClassVar[bool] = False

    kind: Literal["sinusoidal"] = "sinusoidal"
    omega: float = Field(gt=0.0)


def _parse_row_kind(value: object) -> RowKind:
    """Parse row-kind config values from enum, integer code, or lowercase name."""
    if isinstance(value, RowKind):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        for kind in RowKind:
            if normalized in {kind.name.lower(), str(kind.value)}:
                return kind
    if isinstance(value, int):
        return RowKind(value)
    raise ValueError(f"Unsupported row_kind value: {value!r}")


class RawVectorSourceBase(RhsSourceModelBase):
    """Shared fields for concrete raw vector comparison sources."""

    generated: ClassVar[bool] = False
    seeded: ClassVar[bool] = False
    single_draw: ClassVar[bool] = True

    path: Annotated[Path, InputData()]
    sample_index: int = Field(default=0, ge=0)
    row_kind: RowKind
    """What the vector is; it must say ``standard``, never a solver's internal residual."""
    scale: float = 1.0

    @field_validator("path", mode="before")
    @classmethod
    def _expand_path(cls, v: object, info: ValidationInfo) -> object:
        if not isinstance(v, str) or info.context is None:
            return v

        return expand_config_path(v, ConfigContext.from_pydantic_context(info.context))

    @field_validator("row_kind", mode="before")
    @classmethod
    def _parse_row_kind(cls, v: object) -> RowKind:
        kind = _parse_row_kind(v)
        if kind is RowKind.CG_INTERNAL:
            raise ValueError(
                "row_kind 'cg_internal' marks a solver's internal residual, which is never a "
                "comparison's right-hand side."
            )
        return kind


class RawLhsSourceModel(RawVectorSourceBase):
    """Load a raw solution-side vector and convert it to RHS with A @ vector."""

    kind: Literal["raw_lhs"] = "raw_lhs"


class RawRhsSourceModel(RawVectorSourceBase):
    """Load a raw vector that is already an RHS."""

    kind: Literal["raw_rhs"] = "raw_rhs"


class DatasetRhsSourceModel(RhsSourceModelBase):
    """Use rows of the comparison entry's own ``matrix_dataset`` as the RHS.

    Carries no path or row: the planner binds each system to the first
    ``rhs_count`` held-out rows of its matrix.
    """

    generated: ClassVar[bool] = False
    seeded: ClassVar[bool] = False
    single_draw: ClassVar[bool] = False

    kind: Literal["dataset"] = "dataset"


type ComparisonRhsSourceModel = Annotated[
    GaussianRhsSourceModel
    | SinusoidalRhsSourceModel
    | RawLhsSourceModel
    | RawRhsSourceModel
    | DatasetRhsSourceModel,
    Field(discriminator="kind"),
]


def _rhs_source_model_types() -> Mapping[ComparisonRhsSourceKind, type[RhsSourceModelBase]]:
    """Index the union's members by kind, so the union stays the one list of kinds."""
    union, _discriminator = get_args(ComparisonRhsSourceModel.__value__)
    return {
        ComparisonRhsSourceKind(member.model_fields["kind"].default): member
        for member in get_args(union)
    }


RHS_SOURCE_MODEL_BY_KIND: Mapping[ComparisonRhsSourceKind, type[RhsSourceModelBase]] = (
    _rhs_source_model_types()
)
"""Source model class per kind, for callers that only hold the kind enum and
need one of its class-level traits."""
