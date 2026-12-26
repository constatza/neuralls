"""Q1 plane-strain elasticity with stiff circular inclusions on a clamped square."""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from neuralls.domain.generation.families._csr import canonical_csr
from neuralls.domain.generation.family_parameters import UniformRange

DOFS_PER_NODE = 2
"""Displacement components per node, ``(u_x, u_y)``, interleaved in the dof order."""

MIN_DISC_RADIUS_CELLS = 2.0
"""Smallest disc radius in cells, so every disc covers several cell centres."""

DISC_EXCLUSION_FACTOR = 1.6
"""A new disc is rejected when a placed disc lies within this many radii of its centre."""

DISC_MARGIN_RADII = 2.0
"""Disc centres stay this many radii away from the boundary."""

MAX_PLACEMENT_TRIES = 200_000
"""Candidate centres drawn before a layout is declared impossible."""

BACKGROUND_MODULUS = 1.0
"""Young's modulus of every cell outside the discs."""

_QUAD_NODES = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_GAUSS = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
_ELEMENT_DOFS = DOFS_PER_NODE * len(_QUAD_NODES)


class DiscPlacementError(RuntimeError):
    """``discs`` disjoint discs do not fit on a ``side x side`` grid."""

    def __init__(self, side: int, discs: int) -> None:
        super().__init__(
            f"cannot place {discs} discs at side {side} in {MAX_PLACEMENT_TRIES} tries"
        )
        self.side = side
        self.discs = discs


def disc_labels(side: int, count: int, seed: int, radius_frac: float) -> np.ndarray:
    """Cell labels ``1..count`` of disjoint discs, 0 elsewhere, from a seeded layout.

    Raises:
        DiscPlacementError: No layout was found within ``MAX_PLACEMENT_TRIES`` draws.
    """
    rng = np.random.default_rng(seed)
    radius = max(MIN_DISC_RADIUS_CELLS, side * radius_frac)
    yy, xx = np.mgrid[0:side, 0:side] + 0.5
    labels = np.zeros((side, side), dtype=int)
    placed, tries = 0, 0
    while placed < count:
        tries += 1
        if tries > MAX_PLACEMENT_TRIES:
            raise DiscPlacementError(side, count)
        centre = rng.uniform(DISC_MARGIN_RADII * radius, side - DISC_MARGIN_RADII * radius, 2)
        d2 = (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2
        if (labels[d2 <= (DISC_EXCLUSION_FACTOR * radius) ** 2] > 0).any():
            continue
        placed += 1
        labels[d2 <= radius * radius] = placed
    return labels


def disc_moduli(labels: np.ndarray, log10_range: UniformRange, seed: int) -> np.ndarray:
    """Per-cell modulus: background 1, disc ``i`` gets ``10**U(low, high)`` from ``seed``."""
    rng = np.random.default_rng(seed)
    values = np.concatenate(
        [
            [BACKGROUND_MODULUS],
            10 ** rng.uniform(log10_range.low, log10_range.high, int(labels.max())),
        ]
    )
    return values[labels]


def plane_strain_element(poisson_ratio: float) -> np.ndarray:
    """``8 x 8`` plane-strain Q1 stiffness of a unit square at unit modulus."""
    nu = poisson_ratio
    constitutive = (
        1.0
        / ((1 + nu) * (1 - 2 * nu))
        * np.array([[1 - nu, nu, 0.0], [nu, 1 - nu, 0.0], [0.0, 0.0, (1 - 2 * nu) / 2]])
    )
    stiffness = np.zeros((_ELEMENT_DOFS, _ELEMENT_DOFS))
    for xi in _GAUSS:
        for et in _GAUSS:
            dx = 0.5 * _QUAD_NODES[:, 0] * (1.0 + et * _QUAD_NODES[:, 1])
            dy = 0.5 * _QUAD_NODES[:, 1] * (1.0 + xi * _QUAD_NODES[:, 0])
            strain = np.zeros((3, _ELEMENT_DOFS))
            strain[0, 0::2], strain[1, 1::2], strain[2, 0::2], strain[2, 1::2] = dx, dy, dy, dx
            stiffness += 0.25 * strain.T @ constitutive @ strain
    return stiffness


def plane_strain_discs_system(side: int, moduli: np.ndarray, poisson_ratio: float) -> sp.csr_array:
    """Stiffness of a ``side x side`` plane-strain grid clamped at ``x = 0``.

    Each cell's reference element is scaled by its modulus in ``moduli`` (row-major,
    ``side x side``); the dofs of the clamped nodes are dropped.
    """
    columns = side + 1
    reference = plane_strain_element(poisson_ratio)
    lower_left = (np.arange(side)[:, None] * columns + np.arange(side)).ravel()
    element_nodes = lower_left[:, None] + np.array([0, 1, columns + 1, columns])
    element_dofs = (DOFS_PER_NODE * element_nodes[:, :, None] + np.arange(DOFS_PER_NODE)).reshape(
        -1, _ELEMENT_DOFS
    )
    node_x = np.tile(np.arange(columns, dtype=np.float64), side + 1)
    free = np.repeat(node_x > 0, DOFS_PER_NODE)
    free_index = np.full(DOFS_PER_NODE * columns * (side + 1), -1)
    free_index[free] = np.arange(int(free.sum()))
    local = free_index[element_dofs]
    rows = np.repeat(local, _ELEMENT_DOFS, axis=1).ravel()
    cols = np.tile(local, (1, _ELEMENT_DOFS)).ravel()
    values = (moduli.ravel()[:, None] * reference.ravel()).ravel()
    kept = (rows >= 0) & (cols >= 0)
    count = int(free.sum())
    matrix = sp.coo_array((values[kept], (rows[kept], cols[kept])), shape=(count, count))
    return canonical_csr(matrix)
