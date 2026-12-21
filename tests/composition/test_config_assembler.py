"""`resolve_comparison_config` binds one planned system to its case config."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.comparison.config_assembler import resolve_comparison_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    ComparisonRegistryEntry,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.types import (
    ComparisonRhsSourceKind,
    RowKind,
)
from tests.comparison_support import (
    planned_system,
    write_dataset_config,
)

pytestmark = pytest.mark.deferred_io("dataset-fixture-io")


@pytest.mark.parametrize(
    ("rhs_source", "seed", "expected_kind", "expected_params"),
    [
        (
            {"kind": "dataset"},
            None,
            ComparisonRhsSourceKind.DATASET,
            {"sample_index": 2, "mask": {"kind": "none"}},
        ),
        (
            {"kind": "gaussian"},
            42,
            ComparisonRhsSourceKind.GAUSSIAN,
            {"mean": 0.0, "std": 1.0, "sample_index": 2, "mask": {"kind": "none"}},
        ),
        (
            {
                "kind": "raw_rhs",
                "path": Path("rhs.txt"),
                "sample_index": 0,
                "row_kind": "standard",
            },
            None,
            ComparisonRhsSourceKind.RAW_RHS,
            {
                "path": Path("rhs.txt"),
                "sample_index": 2,
                "row_kind": RowKind.STANDARD,
                "scale": 1.0,
                "mask": {"kind": "none"},
            },
        ),
    ],
    ids=["dataset", "gaussian", "raw-rhs"],
)
def test_resolve_comparison_config_binds_the_planned_rows_and_rhs_source(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    rhs_source: dict[str, object],
    seed: int | None,
    expected_kind: ComparisonRhsSourceKind,
    expected_params: dict[str, object],
) -> None:
    """Every RHS kind is carried with the planned matrix row and RHS row, never an RHS path."""
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    write_dataset_config(datasets_dir / "matrix.toml", "matrix")
    case_cfg = CaseConfig.model_validate(
        {
            "datasets": [{"id": "matrix", "source": DatasetFile(Path("datasets/matrix.toml"))}],
            "comparison_baseline": {"preconditioners": [{"name": "identity", "type": "identity"}]},
        }
    )
    entry = ComparisonRegistryEntry(
        id="bound", matrix_dataset="matrix", rhs_source=rhs_source, seed=seed
    )

    cfg = resolve_comparison_config(
        case_cfg, tmp_path, planned_system(entry, matrix_row=4, rhs_row=2), neuralls_settings
    )

    data = cfg.general.data
    assert (
        data.matrix_path,
        data.matrix_index,
        data.rhs_path,
        data.rhs_source_kind,
        data.rhs_source_params,
        data.selection_seed,
    ) == (neuralls_settings.processed_dir / "matrix", 4, None, expected_kind, expected_params, seed)
