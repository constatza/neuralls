"""Member matrices of the parametric families: size, SPD structure and seed determinism."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.sparse import csr_array

from neuralls.domain.generation.families.members import build_member
from neuralls.domain.generation.family_parameters import (
    MatrixFamily,
    PlaneStrainDiscs,
    RotatedAnisotropy,
    UniformRange,
)

ANISOTROPY_SIDE = 6
ELASTICITY_SIDE = 16
SEED = 3
OTHER_SEED = 4


@dataclass(frozen=True, slots=True)
class FamilyCase:
    family: MatrixFamily
    size: int


def _identical(a: csr_array, b: csr_array) -> bool:
    """Equal canonical CSR: same shape, row pointers, column indices and values."""
    return (
        a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


@pytest.fixture(
    params=[
        pytest.param(
            FamilyCase(
                RotatedAnisotropy(
                    side=ANISOTROPY_SIDE, eps=1e-3, angle_deg=UniformRange(20.0, 40.0)
                ),
                size=(ANISOTROPY_SIDE - 1) ** 2,
            ),
            id="rotated-anisotropy",
        ),
        pytest.param(
            FamilyCase(
                PlaneStrainDiscs(
                    side=ELASTICITY_SIDE,
                    discs=2,
                    modulus_log10=UniformRange(2.0, 3.0),
                    poisson_ratio=0.3,
                    layout_seed=7,
                    radius_frac=0.05,
                ),
                size=2 * ELASTICITY_SIDE * (ELASTICITY_SIDE + 1),
            ),
            id="plane-strain-discs",
        ),
    ]
)
def family_case(request: pytest.FixtureRequest) -> FamilyCase:
    return request.param


def test_member_is_spd_of_family_size_and_a_function_of_its_seed(family_case: FamilyCase) -> None:
    dense = build_member(family_case.family, SEED).toarray()

    assert dense.shape == (family_case.size, family_case.size)
    np.testing.assert_allclose(dense, dense.T, rtol=0.0, atol=1e-12 * np.abs(dense).max())
    assert (np.diag(dense) > 0).all()
    assert np.linalg.eigvalsh(dense)[0] > 0

    first = build_member(family_case.family, SEED)
    again = build_member(family_case.family, SEED)
    other = build_member(family_case.family, OTHER_SEED)

    assert _identical(first, again)
    assert not _identical(first, other)
