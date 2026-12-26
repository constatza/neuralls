"""Characterization tests for `validate_comparison_sources`.

Pins exactly which concrete input artifacts each RHS source kind prevalidates
before any MLflow run is opened — the per-kind dispatch that must stay
identical once it is routed through the comparison source-handler registry.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from neuralls.composition.assignments.comparison_prepare import (
    validate_comparison_sources,
)
from neuralls.domain.solver.models.config import ComparisonData, ComparisonGeneral, SolverParams
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.shared.types import ComparisonRhsSourceKind, RowKind

type ConfigFactory = Callable[..., ComparisonConfig]


@pytest.fixture
def matrix_file(tmp_path: Path) -> Path:
    """An existing, loadable comparison matrix file."""
    path = tmp_path / "matrix.npy"
    np.save(path, np.eye(2, dtype=np.float64))
    return path


@pytest.fixture
def vector_file(tmp_path: Path) -> Path:
    """An existing, loadable comparison vector file usable as LHS or RHS."""
    path = tmp_path / "vector.npy"
    np.save(path, np.array([[1.0, 0.0]], dtype=np.float64))
    return path


@pytest.fixture
def missing_file(tmp_path: Path) -> Path:
    """A path that deliberately does not exist."""
    return tmp_path / "missing.npy"


@pytest.fixture
def make_config(solver_params: SolverParams) -> ConfigFactory:
    """Build a ComparisonConfig for one matrix path and RHS source."""

    def _build(
        *,
        matrix_path: Path,
        rhs_source_kind: ComparisonRhsSourceKind | None,
        rhs_source_params: dict[str, object] | None = None,
    ) -> ComparisonConfig:
        return ComparisonConfig(
            general=ComparisonGeneral(
                params=solver_params,
                data=ComparisonData(
                    matrix_path=matrix_path,
                    rhs_path=None,
                    rhs_source_kind=rhs_source_kind,
                    rhs_source_params=rhs_source_params,
                ),
            ),
            preconditioners=(),
        )

    return _build


GAUSSIAN_PARAMS: dict[str, object] = {"mean": 0.0, "std": 1.0}


def _source_params(
    request: pytest.FixtureRequest, path_fixture: str | None, params: dict[str, object]
) -> dict[str, object]:
    """The source parameters, with the `path` of a raw source taken from a file fixture."""
    if path_fixture is None:
        return params
    return {"path": request.getfixturevalue(path_fixture), **params}


@pytest.mark.parametrize(
    ("kind", "path_fixture", "params"),
    [
        (
            ComparisonRhsSourceKind.RAW_LHS,
            "vector_file",
            {"sample_index": 0, "row_kind": RowKind.STANDARD, "scale": 1.0},
        ),
        (ComparisonRhsSourceKind.DATASET, None, {"sample_index": 0}),
    ],
    ids=["raw-lhs", "dataset"],
)
def test_every_source_kind_accepts_its_existing_inputs(
    make_config: ConfigFactory,
    matrix_file: Path,
    request: pytest.FixtureRequest,
    kind: ComparisonRhsSourceKind,
    path_fixture: str | None,
    params: dict[str, object],
) -> None:
    """Generated and `dataset` sources check only the matrix (a `dataset` source has no path
    of its own: the matrix dataset is the source); raw sources also check their vector file."""
    validate_comparison_sources(
        make_config(
            matrix_path=matrix_file,
            rhs_source_kind=kind,
            rhs_source_params=_source_params(request, path_fixture, params),
        )
    )


@pytest.mark.parametrize(
    ("kind", "matrix_fixture", "path_fixture", "params"),
    [
        (ComparisonRhsSourceKind.RAW_LHS, "matrix_file", "missing_file", {"row_kind": "standard"}),
        (ComparisonRhsSourceKind.GAUSSIAN, "missing_file", None, GAUSSIAN_PARAMS),
    ],
    ids=["raw-lhs-missing-source", "gaussian-missing-matrix"],
)
def test_every_source_kind_rejects_a_missing_input_file(
    make_config: ConfigFactory,
    request: pytest.FixtureRequest,
    kind: ComparisonRhsSourceKind,
    matrix_fixture: str,
    path_fixture: str | None,
    params: dict[str, object],
) -> None:
    config = make_config(
        matrix_path=request.getfixturevalue(matrix_fixture),
        rhs_source_kind=kind,
        rhs_source_params=_source_params(request, path_fixture, params),
    )
    with pytest.raises(FileNotFoundError):
        validate_comparison_sources(config)


def test_an_external_vector_of_the_wrong_length_is_rejected(
    make_config: ConfigFactory, matrix_file: Path, tmp_path: Path
) -> None:
    kind = ComparisonRhsSourceKind.RAW_RHS
    too_long = tmp_path / "too-long.npy"
    np.save(too_long, np.ones(3))
    config = make_config(
        matrix_path=matrix_file,
        rhs_source_kind=kind,
        rhs_source_params={"path": too_long, "row_kind": "standard"},
    )

    with pytest.raises(ValueError):
        validate_comparison_sources(config)
