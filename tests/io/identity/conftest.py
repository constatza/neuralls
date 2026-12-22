"""Fixtures for identity tests: the matrix and snapshot files whose content is digested."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.domain.solver.models.config import ComparisonData, ComparisonGeneral, SolverParams
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.comparison import ComparisonConfig, NoMask, RhsMask
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    IC0PreconditionerConfig,
    StandardPreconditionerConfig,
)
from tests.solver_support import SINGLE_TIMED_RUN

type ComparisonFactory = Callable[..., ComparisonConfig]

_NO_MASK = NoMask()


@pytest.fixture
def snapshot_dir(tmp_path: Path) -> Path:
    """Generated-dataset directory feeding the POD coarsening config."""
    root = tmp_path / "snapshots"
    root.mkdir()
    (root / "solutions.bin").write_bytes(b"\x00\x01\x02")
    return root


@pytest.fixture
def matrix_file(tmp_path: Path) -> Path:
    """Matrix file location used by the comparison data spec."""
    path = tmp_path / "matrix.bin"
    path.write_bytes(b"matrix")
    return path


@pytest.fixture
def make_comparison(matrix_file: Path, snapshot_dir: Path) -> ComparisonFactory:
    """Build a ComparisonConfig, overriding selected fields."""

    def _make(
        *,
        rtol: float = 1e-8,
        max_iterations: int = 100,
        pod_rank: int = 4,
        rhs_std: float = 1.0,
        rhs_mask: RhsMask = _NO_MASK,
        jacobi_name: str = "jacobi",
        matrix_path: Path | None = None,
    ) -> ComparisonConfig:
        data = ComparisonData(
            matrix_path=matrix_path or matrix_file,
            rhs_path=None,
            rhs_source_kind=None,
            rhs_source_params={"kind": "gaussian", "std": rhs_std, "mask": rhs_mask.model_dump()},
        )
        params = SolverParams(
            rtol=rtol,
            atol=0.0,
            max_iterations=max_iterations,
            stopping_criterion="residual_norm",
            m_max=1,
            timing=SINGLE_TIMED_RUN,
        )
        return ComparisonConfig(
            general=ComparisonGeneral(params=params, data=data),
            preconditioners=(
                StandardPreconditionerConfig(type="jacobi", name=jacobi_name),
                IC0PreconditionerConfig(),
                AMGPreconditionerConfig(
                    coarsening=PODCoarseningConfig(dataset_dir=snapshot_dir, rank=pod_rank)
                ),
            ),
        )

    return _make
