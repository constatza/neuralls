"""Representation tests for the dense/CSR solver boundary."""

from __future__ import annotations

import torch
from scipy.sparse import csr_array

from neuralls.composition.solvers.torchalg_runner import _to_torch_operator


def test_to_torch_operator_builds_csr_layout_for_csr_input(laplacian_csr: csr_array) -> None:
    """A CSR input becomes a sparse CSR tensor with the same nnz and shape."""
    operator = _to_torch_operator(laplacian_csr)

    assert operator.layout == torch.sparse_csr
    assert operator.dtype == torch.float64
    assert tuple(operator.shape) == laplacian_csr.shape
    assert operator._nnz() == laplacian_csr.nnz


def test_to_torch_operator_keeps_dense_input_dense(laplacian_csr: csr_array) -> None:
    """A dense input stays a dense float64 tensor."""
    operator = _to_torch_operator(laplacian_csr.toarray())

    assert operator.layout == torch.strided
    assert operator.dtype == torch.float64
