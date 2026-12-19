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
from tests.solver_support import SINGLE_TIMED_RUN

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")

type ConfigFactory = Callable[..., ComparisonConfig]


@pytest.fixture
def solver_params() -> SolverParams:
    """Minimal solver params; irrelevant to source validation but structurally required."""
    return SolverParams(
        rtol=1.0e-6,
        atol=1.0e-14,
        max_iterations=10,
        stopping_criterion="residual_norm",
        m_max=20,
        timing=SINGLE_TIMED_RUN,
    )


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


def test_missing_rhs_source_kind_is_rejected(make_config: ConfigFactory, matrix_file: Path) -> None:
    config = make_config(matrix_path=matrix_file, rhs_source_kind=None)
    with pytest.raises(ValueError):
        validate_comparison_sources(config)


GAUSSIAN_PARAMS: dict[str, object] = {"mean": 0.0, "std": 1.0}
SINUSOIDAL_PARAMS: dict[str, object] = {"omega": 6.28}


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
        (ComparisonRhsSourceKind.GAUSSIAN, None, GAUSSIAN_PARAMS),
        (ComparisonRhsSourceKind.SINUSOIDAL, None, SINUSOIDAL_PARAMS),
        (
            ComparisonRhsSourceKind.RAW_LHS,
            "vector_file",
            {"sample_index": 0, "row_kind": RowKind.STANDARD, "scale": 1.0},
        ),
        (ComparisonRhsSourceKind.RAW_RHS, "vector_file", {}),
        (ComparisonRhsSourceKind.DATASET, None, {"sample_index": 0}),
    ],
    ids=["gaussian", "sinusoidal", "raw-lhs", "raw-rhs", "dataset"],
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
        (ComparisonRhsSourceKind.GAUSSIAN, "missing_file", None, GAUSSIAN_PARAMS),
        (ComparisonRhsSourceKind.SINUSOIDAL, "missing_file", None, SINUSOIDAL_PARAMS),
        (ComparisonRhsSourceKind.RAW_LHS, "matrix_file", "missing_file", {}),
        (ComparisonRhsSourceKind.RAW_RHS, "missing_file", "vector_file", {}),
        (ComparisonRhsSourceKind.DATASET, "missing_file", None, {"sample_index": 0}),
    ],
    ids=[
        "gaussian-missing-matrix",
        "sinusoidal-missing-matrix",
        "raw-lhs-missing-source",
        "raw-rhs-missing-matrix",
        "dataset-missing-dataset",
    ],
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


def test_source_params_are_validated_against_the_kinds_schema(
    make_config: ConfigFactory, matrix_file: Path
) -> None:
    """A raw source with no `path` fails schema validation before any file check."""
    config = make_config(
        matrix_path=matrix_file,
        rhs_source_kind=ComparisonRhsSourceKind.RAW_RHS,
        rhs_source_params={},
    )
    with pytest.raises(ValueError):
        validate_comparison_sources(config)


@pytest.mark.parametrize("kind", [ComparisonRhsSourceKind.RAW_LHS, ComparisonRhsSourceKind.RAW_RHS])
def test_an_external_vector_of_the_wrong_length_is_rejected(
    make_config: ConfigFactory, matrix_file: Path, tmp_path: Path, kind: ComparisonRhsSourceKind
) -> None:
    too_long = tmp_path / "too-long.npy"
    np.save(too_long, np.ones(3))
    config = make_config(
        matrix_path=matrix_file, rhs_source_kind=kind, rhs_source_params={"path": too_long}
    )

    with pytest.raises(ValueError):
        validate_comparison_sources(config)


def test_an_external_sample_index_past_the_last_row_is_rejected(
    make_config: ConfigFactory, matrix_file: Path, vector_file: Path
) -> None:
    config = make_config(
        matrix_path=matrix_file,
        rhs_source_kind=ComparisonRhsSourceKind.RAW_RHS,
        rhs_source_params={"path": vector_file, "sample_index": 1},
    )

    with pytest.raises(ValueError):
        validate_comparison_sources(config)
