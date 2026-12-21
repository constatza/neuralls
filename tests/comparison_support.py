"""Shared helpers for tests that drive the comparison batch against recorded tracking."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import tomli_w

from neuralls.composition.comparison.models import MatrixRef, PlannedSystem
from neuralls.domain.solver.models.cg_result import CGComparisonResult
from neuralls.domain.solver.models.provenance import SharedSingleMatrix
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders import parse_case_config
from neuralls.platform.config.models.experiments import CaseConfig, ComparisonRegistryEntry
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.config.resolution import build_sqlite_tracking_uri
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling
from neuralls.shared.types import ComparisonRhsSourceKind, ComputeDevice, MatrixId, RowKind
from tests.fakes.mlflow_client import FAKE_STORE

SETUP_TRACKING = "neuralls.composition.assignments.comparison_batch.ensure_experiment"


def write_dataset_config(path: Path, dataset_id: str) -> None:
    """Write a minimal dataset config stub for registry resolution."""
    path.write_text(f'id = "{dataset_id}"\n\n[output]\n', encoding="utf-8")


def experiments_payload(
    path: Path,
    *,
    with_comparisons: bool = False,
) -> dict[str, object]:
    """The raw case-config mapping that `path` would hold; reads and writes no file."""
    payload: dict[str, object] = {
        "mlflow": {"tracking_uri": build_sqlite_tracking_uri(path.parent / "mlruns" / "mlflow.db")},
        "comparison_baseline": {
            "rtol": 1.0e-6,
            "atol": 1.0e-14,
            "max_iterations": 10,
            "stopping_criterion": "residual_norm",
            "m_max": 20,
            "system_scaling": {"kind": "none"},
            "preconditioners": [{"name": "identity", "type": "identity"}],
        },
    }
    if with_comparisons:
        payload["datasets"] = [
            {"id": "solutions", "path": "datasets/solutions.toml"},
            {"id": "gaussian-rhs", "path": "datasets/gaussian-rhs.toml"},
        ]
        payload["comparisons"] = [
            {"id": "a", "matrix_dataset": "solutions", "rhs_source": {"kind": "gaussian"}},
            {"id": "b", "matrix_dataset": "solutions", "rhs_source": {"kind": "gaussian"}},
        ]
    return payload


def write_experiments_config(
    path: Path,
    *,
    with_comparisons: bool = False,
) -> None:
    """Write the case config and, with comparisons, the dataset stubs it registers."""
    if with_comparisons:
        (path.parent / "datasets").mkdir(exist_ok=True)
        write_dataset_config(path.parent / "datasets" / "solutions.toml", "solutions")
        write_dataset_config(path.parent / "datasets" / "gaussian-rhs.toml", "gaussian-rhs")
    payload = experiments_payload(path, with_comparisons=with_comparisons)
    with path.open("wb") as fh:
        tomli_w.dump(payload, fh)


VIRTUAL_CASE_PATH = Path("virtual/case/experiments.toml")
"""Where an in-memory case config pretends to live; nothing is ever read or written there."""

VIRTUAL_CASE = CaseConfigPath.resolve(VIRTUAL_CASE_PATH)
"""`VIRTUAL_CASE_PATH` as the absolute path the batch entry points take."""

VIRTUAL_HOME = Path("virtual/home")
"""The home directory an in-memory context expands ``~`` from."""


def virtual_settings() -> NeurallsSettings:
    """Settings whose roots are never touched and whose profile names a store never contacted.

    A relative output root has no fallback store (a sqlite path must be absolute), so the
    profile names the fake server every recorded-tracking test stands in for.
    """
    return NeurallsSettings(
        processed_dir=VIRTUAL_CASE_PATH.parent / "processed",
        output_dir=VIRTUAL_CASE_PATH.parent / "output",
        tracking_store=FAKE_STORE,
    )


def in_memory_case(
    *,
    with_comparisons: bool = False,
    settings: NeurallsSettings | None = None,
) -> CaseConfig:
    """The case config of `write_experiments_config`, parsed without touching disk."""
    ctx = ConfigContext(
        config_path=VIRTUAL_CASE_PATH,
        settings=settings or virtual_settings(),
        home_dir=VIRTUAL_HOME,
    )
    raw = experiments_payload(VIRTUAL_CASE_PATH, with_comparisons=with_comparisons)
    return parse_case_config(raw, ctx)


def mock_cfg(
    *,
    matrix_path: Path | None = None,
    rhs_path: Path | None = None,
    preconditioners: list[PreconditionerConfig] | None = None,
) -> MagicMock:
    cfg = MagicMock()
    cfg.general.data.matrix_path = matrix_path
    cfg.general.data.rhs_path = rhs_path
    cfg.general.data.matrix_index = 0
    cfg.general.data.dataset_alias = None
    cfg.general.data.system_scaling = GershgorinScaling()
    cfg.general.data.rhs_scaling = RhsScaling.NONE
    cfg.general.data.require_non_residual_rhs = True
    cfg.general.data.selection_seed = None
    cfg.general.data.rhs_source_kind = (
        ComparisonRhsSourceKind.RAW_RHS
        if rhs_path is not None
        else ComparisonRhsSourceKind.GAUSSIAN
    )
    cfg.general.data.rhs_source_params = (
        {"path": rhs_path, "sample_index": 0, "row_kind": RowKind.STANDARD, "scale": 1.0}
        if rhs_path is not None
        else {"mean": 0.0, "std": 1.0}
    )
    cfg.preconditioners = tuple(preconditioners or [])
    cfg.notation_policy = NotationPolicy.default()
    return cfg


def identity_cg_result() -> CGComparisonResult:
    return CGComparisonResult(
        x=np.array([1.0, 2.0]),
        converged=True,
        iterations=2,
        residual=1.0e-8,
        residual_abs=1.0e-9,
        residual_history_rel=[1.0, 1.0e-8],
        residual_history_abs=[1.0, 1.0e-9],
        preconditioner="identity",
        initial_guess=np.zeros(2),
        exact_error=None,
        rhs_norm=1.0,
        breakdown=False,
        solve_device=ComputeDevice.CPU,
    )


def planned_system(
    entry: ComparisonRegistryEntry, *, matrix_row: int = 0, rhs_row: int | None = None
) -> PlannedSystem:
    """Bind an entry to the dataset's one shared matrix, as the planner does for [[comparisons]]."""
    return PlannedSystem(
        entry=entry,
        matrix=MatrixRef(matrix_id=MatrixId(0), row=matrix_row),
        rhs_row=rhs_row,
        rhs_ordinal=0,
        provenance=SharedSingleMatrix(raw_matrix_index=matrix_row),
    )
