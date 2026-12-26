"""Pydantic model of a family config: a parametric matrix family and its member seeds.

A family config is the input of ``neuralls generate-family``, which writes one matrix file
per member seed. Dataset configs then read those files through an ordinary
``matrix_path`` glob, so a family config never names a dataset and a dataset config never
names a family.

The ``[family]`` table only carries the boundary shape; its ranges and bounds are checked
by the domain family it converts to (``matrix_family``), which this model builds once at
validation so a bad value fails at load time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, assert_never

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from neuralls.domain.generation.family_parameters import (
    MatrixFamily,
    PlaneStrainDiscs,
    RotatedAnisotropy,
    UniformRange,
)
from neuralls.platform.config.context import expand_path_field

type Bounds = tuple[float, float]
"""``[low, high]`` as written in TOML."""

type SeedList = Annotated[tuple[NonNegativeInt, ...], Field(min_length=1)]


class RotatedAnisotropySection(BaseModel):
    """``[family]`` with ``kind = "rotated_anisotropy"``."""

    kind: Literal["rotated_anisotropy"]
    side: int = Field(description="Cells per side of the unit square.")
    eps: float = Field(description="Diffusion ratio across the principal direction.")
    angle_deg: Bounds = Field(description="Range a member draws its rotation from, degrees.")
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlaneStrainDiscsSection(BaseModel):
    """``[family]`` with ``kind = "plane_strain_discs"``."""

    kind: Literal["plane_strain_discs"]
    side: int = Field(description="Cells per side of the clamped square.")
    discs: int = Field(description="Number of stiff circular inclusions.")
    modulus_log10: Bounds = Field(
        description="Range a member draws each disc's log10 modulus from."
    )
    poisson_ratio: float
    layout_seed: int = Field(description="Seed of the disc layout every member shares.")
    radius_frac: float = Field(description="Disc radius as a fraction of the side.")
    model_config = ConfigDict(extra="forbid", frozen=True)


type FamilySection = Annotated[
    RotatedAnisotropySection | PlaneStrainDiscsSection, Field(discriminator="kind")
]


class MembersSection(BaseModel):
    """``[members]``: the seeds of the construction and the held-out members.

    Construction members feed training and POD fits; held-out members are only ever
    evaluated on, so the two seed lists must not share a seed.
    """

    construction_seeds: SeedList
    held_out_seeds: SeedList
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _distinct_seeds(self) -> MembersSection:
        for name, seeds in (
            ("construction_seeds", self.construction_seeds),
            ("held_out_seeds", self.held_out_seeds),
        ):
            if len(set(seeds)) != len(seeds):
                raise ValueError(f"{name} repeats a seed: {list(seeds)}")
        if shared := sorted(set(self.construction_seeds) & set(self.held_out_seeds)):
            raise ValueError(f"construction and held-out members share seeds {shared}")
        return self


class FamilyOutputSection(BaseModel):
    """``[output]``: the directory the member files are written under."""

    dir: Path
    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("dir", mode="before")
    @classmethod
    def _expand_dir(cls, v: object, info: ValidationInfo) -> object:
        """Expand ``${NEURALLS_*}`` placeholders and anchor the output directory."""
        return expand_path_field(v, info)


def _uniform(bounds: Bounds) -> UniformRange:
    low, high = bounds
    return UniformRange(low=low, high=high)


def _to_domain(section: RotatedAnisotropySection | PlaneStrainDiscsSection) -> MatrixFamily:
    match section:
        case RotatedAnisotropySection():
            return RotatedAnisotropy(
                side=section.side, eps=section.eps, angle_deg=_uniform(section.angle_deg)
            )
        case PlaneStrainDiscsSection():
            return PlaneStrainDiscs(
                side=section.side,
                discs=section.discs,
                modulus_log10=_uniform(section.modulus_log10),
                poisson_ratio=section.poisson_ratio,
                layout_seed=section.layout_seed,
                radius_frac=section.radius_frac,
            )
        case _ as unreachable:
            assert_never(unreachable)


class FamilyConfigFile(BaseModel):
    """One family config TOML: ``[family]``, ``[members]`` and ``[output]``."""

    family: FamilySection
    members: MembersSection
    output: FamilyOutputSection
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _valid_family(self) -> FamilyConfigFile:
        self.matrix_family()
        return self

    def matrix_family(self) -> MatrixFamily:
        """The domain family this config describes.

        Raises:
            ValueError: A field is out of the family's range.
        """
        return _to_domain(self.family)
