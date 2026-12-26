"""Build one member matrix of a parametric family from its seed."""

from __future__ import annotations

from typing import assert_never

import numpy as np
import scipy.sparse as sp

from neuralls.domain.generation.families.anisotropy import q1_anisotropic
from neuralls.domain.generation.families.elasticity import (
    disc_labels,
    disc_moduli,
    plane_strain_discs_system,
)
from neuralls.domain.generation.family_parameters import (
    MatrixFamily,
    PlaneStrainDiscs,
    RotatedAnisotropy,
)


def build_member(family: MatrixFamily, seed: int) -> sp.csr_array:
    """The SPD matrix of the family member drawn by ``seed``, in canonical CSR.

    Deterministic: the same family and seed give the same matrix entry by entry. The
    anisotropy angle is the first draw of ``default_rng(seed)``; the disc moduli are the
    first ``discs`` draws of ``default_rng(seed)``, on a layout drawn from
    ``default_rng(layout_seed)`` alone, so every member shares the geometry.
    """
    match family:
        case RotatedAnisotropy(side=side, eps=eps, angle_deg=angle_deg):
            angle = np.deg2rad(np.random.default_rng(seed).uniform(angle_deg.low, angle_deg.high))
            return q1_anisotropic(side, eps, float(angle))
        case PlaneStrainDiscs():
            labels = disc_labels(family.side, family.discs, family.layout_seed, family.radius_frac)
            moduli = disc_moduli(labels, family.modulus_log10, seed)
            return plane_strain_discs_system(family.side, moduli, family.poisson_ratio)
        case _ as unreachable:
            assert_never(unreachable)
