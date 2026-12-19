"""A Matrix Market source file is parsed straight to CSR, never through a dense array."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import mmwrite
from scipy.sparse import csr_array

from neuralls.domain.generation.file_sources import MatrixReaders
from neuralls.domain.generation.ports import ArchiveSource
from neuralls.domain.generation.source_streams import open_matrix_stream
from neuralls.shared.types import MatrixFormat

_SEED = 20260610
_SIZE = 40
_DENSITY_THRESHOLD = 0.6


@pytest.fixture
def spd_dense() -> np.ndarray:
    """Seeded sparse-pattern symmetric positive-definite matrix, dense storage."""
    rng = np.random.default_rng(_SEED)
    raw = rng.standard_normal((_SIZE, _SIZE))
    sym = 0.5 * (raw + raw.T)
    sym[np.abs(sym) < _DENSITY_THRESHOLD] = 0.0
    return sym + _SIZE * np.eye(_SIZE)


@pytest.fixture
def mtx_source(tmp_path: Path, spd_dense: np.ndarray) -> Path:
    path = tmp_path / "system.mtx"
    mmwrite(str(path), csr_array(spd_dense))
    return path


def test_mtx_source_loads_csr_without_densifying(
    mtx_source: Path,
    spd_dense: np.ndarray,
    toarray_calls: list[int],
    archive_source: ArchiveSource,
    matrix_readers: MatrixReaders,
) -> None:
    stream = open_matrix_stream(
        str(mtx_source), readers=matrix_readers, archive_source=archive_source
    )
    loaded = stream.load_sample(0, MatrixFormat.CSR)

    assert isinstance(loaded, csr_array)
    assert toarray_calls == []
    np.testing.assert_array_equal(loaded.toarray(), spd_dense)
