"""Preparing one planned system: its inputs are validated and bound, never solved."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from neuralls.composition.assignments.comparison_prepare import (
    prepare_comparison_entry,
)
from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonExecution,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
)
from neuralls.composition.comparison._input_resolution import resolve_comparison_input
from neuralls.composition.comparison.models import (
    PlannedSystem,
    ResolvedComparisonInput,
)
from neuralls.domain.solver.models.provenance import (
    HeldOutMatrix,
)
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.experiments import (
    ComparisonRegistryEntry,
)
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.system_scaling import NoScaling
from neuralls.shared.types import (
    ComparisonRhsSourceKind,
    MatrixId,
    RowKind,
)
from tests.comparison_support import (
    VIRTUAL_CASE_PATH,
    in_memory_case,
    mock_cfg,
    planned_system,
)
from tests.presentation_support import NO_DATASET_READS

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")


def _write_system_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal matrix/RHS arrays used by comparison preflight."""
    matrix_path = tmp_path / "matrix.npy"
    rhs_path = tmp_path / "rhs.npy"
    np.save(matrix_path, np.eye(2, dtype=np.float64))
    np.save(rhs_path, np.array([[1.0, 0.0]], dtype=np.float64))
    return matrix_path, rhs_path


@pytest.fixture(autouse=True)
def _scope(stub_matrix_scope: object) -> None:
    """These tests mock the case registry, so the matrix dataset's presentation is supplied."""


def _make_entry(comparison_id: str = "test") -> ComparisonRegistryEntry:
    """Build a minimal ComparisonRegistryEntry for direct preparation calls."""
    return ComparisonRegistryEntry(
        id=comparison_id,
        matrix_dataset="solutions",
        rhs_source={"kind": "gaussian"},
    )


def _build_split_pinned_dataset(root: Path) -> Path:
    """Single-matrix, 3-row dataset with a pinned split test fold of rows (1, 2)."""
    from dlkit.infrastructure.io.index import save_split_indices
    from dlkit.infrastructure.types.split import IndexSplit

    from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
    from tests.dataset_support import build_test_dataset

    root.mkdir(parents=True, exist_ok=True)
    matrix = np.array([[4.0, -1.0], [-1.0, 3.0]], dtype=np.float64)
    matrix_path = root / "matrix.npy"
    np.save(matrix_path, matrix)
    dataset_dir = root / "dataset"
    build_test_dataset(
        SourceSpec(matrix_path=str(matrix_path)),
        DatasetSpec(
            mixture=MixtureSpec(counts={"neutral_ones": 3}, seed=42),
            scaling=NoScaling(),
        ),
        str(dataset_dir),
        dataset_format="hdf5",
    )
    save_split_indices(
        IndexSplit(train=(0,), validation=(), test=(1, 2), predict=None),
        dataset_dir / "split.json",
    )
    return dataset_dir


def _resolved_input_of(prepared: PreparedComparisonExecution) -> ResolvedComparisonInput:
    """Resolve the input a prepared system will solve, from its own config and planned binding."""
    data = prepared.cfg.general.data
    return resolve_comparison_input(
        matrix_provenance=prepared.planned.provenance,
        matrix_path=Path(data.matrix_path),
        matrix_dataset_id=prepared.entry.matrix_dataset,
        matrix_index=data.matrix_index,
        require_non_residual_rhs=data.require_non_residual_rhs,
        seed=data.selection_seed,
        rhs_source_kind=data.rhs_source_kind,
        rhs_source_params=data.rhs_source_params,
    )


@pytest.fixture
def system_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Minimal matrix and RHS arrays on disk, as the input-source preflight reads them."""
    return _write_system_inputs(tmp_path)


@pytest.fixture
def identity_cfg(system_inputs: tuple[Path, Path]) -> MagicMock:
    """A mocked comparison config over `system_inputs` with the identity preconditioner."""
    matrix_path, rhs_path = system_inputs
    return mock_cfg(
        matrix_path=matrix_path,
        rhs_path=rhs_path,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )


@pytest.fixture
def split_pinned_dataset(tmp_path: Path) -> Path:
    """A single-matrix, 3-row dataset with a pinned split test fold of rows (1, 2)."""
    return _build_split_pinned_dataset(tmp_path)


@pytest.fixture
def prepare_entry(
    neuralls_settings: NeurallsSettings,
) -> Callable[[ComparisonConfig, PlannedSystem], PreparedComparisonExecution]:
    """Prepare one entry through `prepare_comparison_entry`."""
    context = ComparisonResolutionContext(
        case_config_path=VIRTUAL_CASE_PATH,
        settings=neuralls_settings,
        load_dataset=NO_DATASET_READS,
        case_cfg=in_memory_case(),
    )

    def prepare(cfg: ComparisonConfig, planned: PlannedSystem) -> PreparedComparisonExecution:
        return prepare_comparison_entry(cfg, planned, context)

    return prepare


def test_prepare_keeps_the_entry_indices_unchanged(
    system_inputs: tuple[Path, Path],
    identity_cfg: MagicMock,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PreparedComparisonExecution],
) -> None:
    """Case-driven comparison forwards the entry's explicit sample indices unchanged."""
    _, rhs_path = system_inputs
    identity_cfg.general.data.matrix_index = 4
    identity_cfg.general.data.rhs_source_params["sample_index"] = 9
    np.save(rhs_path, np.eye(10, 2, dtype=np.float64))

    prepared = prepare_entry(identity_cfg, planned_system(_make_entry()))

    data = prepared.cfg.general.data
    assert data.matrix_index == 4
    assert data.rhs_source_params == {
        "path": rhs_path,
        "sample_index": 9,
        "row_kind": RowKind.STANDARD,
        "scale": 1.0,
    }


def test_prepare_binds_the_planned_dataset_row_and_planner_provenance(
    split_pinned_dataset: Path,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PreparedComparisonExecution],
) -> None:
    """A dataset-kind system solves on its planned held-out row, with the planner's provenance."""
    cfg = mock_cfg(
        matrix_path=split_pinned_dataset,
        rhs_path=None,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )
    cfg.general.data.rhs_source_kind = ComparisonRhsSourceKind.DATASET
    cfg.general.data.rhs_source_params = {"sample_index": 1}
    planned = replace(
        planned_system(_make_entry(), rhs_row=1),
        provenance=HeldOutMatrix(matrix_id=MatrixId(9), raw_matrix_index=0),
    )

    prepared = prepare_entry(cfg, planned)

    resolved_input = _resolved_input_of(prepared)
    assert resolved_input.rhs_sample_index == 1
    assert resolved_input.matrix_provenance == HeldOutMatrix(
        matrix_id=MatrixId(9), raw_matrix_index=0
    )


def test_prepare_generated_rhs_accepts_matrix_only_input(
    system_inputs: tuple[Path, Path],
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PreparedComparisonExecution],
) -> None:
    """Generated-RHS comparisons should prevalidate only the matrix source."""
    matrix_path, _ = system_inputs
    cfg = mock_cfg(
        matrix_path=matrix_path,
        rhs_path=None,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )
    cfg.general.data.rhs_source_kind = ComparisonRhsSourceKind.GAUSSIAN
    cfg.general.data.rhs_source_params = {"mean": 0.0, "std": 1.0}
    cfg.general.data.selection_seed = 5

    prepared = prepare_entry(cfg, planned_system(_make_entry()))

    assert prepared.cfg.general.data.rhs_path is None


def test_prepare_does_not_require_split_artifacts(
    identity_cfg: MagicMock,
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PreparedComparisonExecution],
) -> None:
    """Case-driven comparison should not inspect DLKit split artifacts."""
    with patch(
        "neuralls.platform.tracking.splits.download_split_indices",
        autospec=True,
        side_effect=AssertionError("split artifacts should not be consulted"),
    ):
        prepared = prepare_entry(identity_cfg, planned_system(_make_entry()))

    assert prepared.entry.id == "test"


@pytest.mark.parametrize(
    "missing_matrix_name",
    ["missing-matrix.npy", "solutions"],
    ids=["matrix-file", "known-dataset-dir"],
)
def test_prepare_fails_when_the_matrix_input_is_missing(
    tmp_path: Path,
    missing_matrix_name: str,
    system_inputs: tuple[Path, Path],
    prepare_entry: Callable[[ComparisonConfig, PlannedSystem], PreparedComparisonExecution],
) -> None:
    _, rhs_path = system_inputs
    cfg = mock_cfg(
        matrix_path=tmp_path / missing_matrix_name,
        rhs_path=rhs_path,
        preconditioners=[StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)],
    )

    with pytest.raises(FileNotFoundError):
        prepare_entry(cfg, planned_system(_make_entry()))
