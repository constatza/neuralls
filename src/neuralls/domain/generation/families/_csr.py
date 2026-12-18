"""Canonical CSR form shared by the family builders."""

from __future__ import annotations

import scipy.sparse as sp


def canonical_csr(matrix: sp.coo_array | sp.csr_array) -> sp.csr_array:
    """CSR with duplicates summed and column indices sorted in every row.

    Assembly scatters element blocks into COO triplets with repeated coordinates;
    the canonical form makes equal matrices compare equal entry by entry.
    """
    csr = matrix.tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    return csr
