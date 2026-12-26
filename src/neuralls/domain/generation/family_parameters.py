"""Parametric matrix families: the recipe each member matrix is built from.

A family fixes the geometry and the law of its random coefficients; a member seed draws
one coefficient realization. Every field is checked once, at construction, so the
builders trust a family they are given.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MIN_SIDE = 2
"""Fewest cells per side: one cell leaves no interior vertex in the anisotropy family."""

MAX_POISSON_RATIO = 0.5
"""Plane-strain stiffness is singular at the incompressible limit ``nu = 1/2``."""

MAX_RADIUS_FRAC = 0.5
"""A disc of radius at least half the side cannot fit inside the square."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class UniformRange:
    """Closed interval ``[low, high]`` a member seed draws one value from uniformly."""

    low: float
    high: float

    def __post_init__(self) -> None:
        """Reject a field outside the family's range."""
        _require(
            math.isfinite(self.low) and math.isfinite(self.high),
            f"range bounds must be finite, got [{self.low}, {self.high}]",
        )
        _require(self.low <= self.high, f"range needs low <= high, got [{self.low}, {self.high}]")


@dataclass(frozen=True, slots=True)
class RotatedAnisotropy:
    """Q1 diffusion ``-div(K grad u)`` on the unit square, ``K = R diag(1, eps) R^T``.

    A member seed draws the rotation angle of ``R`` in degrees from ``angle_deg``. The
    mesh has ``side`` cells per side, and the matrix keeps the ``(side - 1)^2`` interior
    vertices (homogeneous Dirichlet boundary).
    """

    side: int
    eps: float
    angle_deg: UniformRange

    def __post_init__(self) -> None:
        """Reject a field outside the family's range."""
        _require(self.side >= MIN_SIDE, f"side must be >= {MIN_SIDE}, got {self.side}")
        _require(0.0 < self.eps <= 1.0, f"eps must lie in (0, 1], got {self.eps}")


@dataclass(frozen=True, slots=True)
class PlaneStrainDiscs:
    """Q1 plane-strain elasticity on a ``side x side`` grid of unit cells with stiff discs.

    ``discs`` disjoint discs sit at a layout fixed by ``layout_seed``; the background has
    unit modulus and a member seed draws each disc's modulus as ``10**U(modulus_log10)``.
    The edge ``x = 0`` is clamped and the free dofs are node-interleaved ``(u_x, u_y)``,
    ``2 side (side + 1)`` of them.
    """

    side: int
    discs: int
    modulus_log10: UniformRange
    poisson_ratio: float
    layout_seed: int
    radius_frac: float

    def __post_init__(self) -> None:
        """Reject a field outside the family's range."""
        _require(self.side >= MIN_SIDE, f"side must be >= {MIN_SIDE}, got {self.side}")
        _require(self.discs >= 1, f"discs must be >= 1, got {self.discs}")
        _require(
            0.0 < self.poisson_ratio < MAX_POISSON_RATIO,
            f"poisson_ratio must lie in (0, {MAX_POISSON_RATIO}), got {self.poisson_ratio}",
        )
        _require(self.layout_seed >= 0, f"layout_seed must be >= 0, got {self.layout_seed}")
        _require(
            0.0 < self.radius_frac < MAX_RADIUS_FRAC,
            f"radius_frac must lie in (0, {MAX_RADIUS_FRAC}), got {self.radius_frac}",
        )


type MatrixFamily = RotatedAnisotropy | PlaneStrainDiscs
"""Every parametric family a member matrix can be built from."""
