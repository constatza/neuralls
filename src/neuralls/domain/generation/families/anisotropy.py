"""Q1 finite elements for rotated anisotropic diffusion on the unit square."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from neuralls.domain.generation.families._csr import canonical_csr

Q1_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
"""Corner offsets of a Q1 cell, counter-clockwise from its lower-left vertex."""

_Q1_VERTICES = len(Q1_CORNERS)


def q1_anisotropic(side: int, eps: float, angle: float) -> sp.csr_array:
    """Q1 stiffness of ``-div(K grad u)`` on ``side^2`` cells, interior vertices only.

    ``K = R(angle) diag(1, eps) R(angle)^T``; the element matrix is integrated with
    2x2 Gauss points and scattered onto the ``(side + 1)^2`` vertex grid, whose boundary
    rows and columns are then dropped (homogeneous Dirichlet).

    Args:
        side: Cells per side of the unit square.
        eps: Diffusion ratio across the principal direction.
        angle: Rotation of the principal direction, in radians.
    """
    h = 1.0 / side
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    conductivity = rotation @ np.diag([1.0, eps]) @ rotation.T
    gauss = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    element = np.zeros((_Q1_VERTICES, _Q1_VERTICES))
    for xi in gauss:
        for et in gauss:
            grad = np.array(
                [
                    [xn * (1 + et * en) / 4, en * (1 + xi * xn) / 4]
                    for xn, en in ((2 * dx - 1, 2 * dy - 1) for dx, dy in Q1_CORNERS)
                ]
            ) * (2 / h)
            element += grad @ conductivity @ grad.T * (h / 2) ** 2
    nv = side + 1
    vid = np.arange(nv * nv).reshape(nv, nv)
    i, j = np.mgrid[0:side, 0:side]
    corners = np.stack([vid[i + dx, j + dy].ravel() for dx, dy in Q1_CORNERS], 1)
    rows = np.repeat(corners, _Q1_VERTICES, 1).ravel()
    cols = np.tile(corners, (1, _Q1_VERTICES)).ravel()
    vals = np.tile(element.ravel(), corners.shape[0])
    full = sp.coo_array((vals, (rows, cols)), shape=(nv * nv, nv * nv)).tocsr()
    interior = vid[1:-1, 1:-1].ravel()
    return canonical_csr(full[interior][:, interior])
