"""Row-budget plan: totals agree with the resolved strategy counts and are known before generation.

An open-ended (samples = -1) archive strategy is sized from the glob's file count, a directory
listing, and an explicit solution file from its row count, read from the file header or its text
lines, never from the values. An open-ended archive without a glob cannot be sized and fails.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from neuralls.domain.generation.batch_plan import ALL_SAMPLES, BindingAllocation, plan_batches
from neuralls.domain.generation.binding_allocation import (
    _archive_pool_size,
    _resolve_binding_strategy_counts,
)
from neuralls.domain.generation.bindings import SystemBinding
from neuralls.domain.generation.helpers import resolve_strategy_counts
from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec
from neuralls.shared.system_scaling import GershgorinScaling
from tests.fakes.archive_source import InMemoryArchiveSource

_NUM_MATRICES = 3
_NUM_FILES = 5
_ARCHIVE_STRATEGY = "rhs_archive"
_GLOB_KEY = "rhs_glob"
_FILE_SEED = 7
_FILE_LENGTH = 4
_ARCHIVE_DIR = Path("archive")

_SOLUTION_STRATEGY = "solution_archive"
_NUM_BINDINGS = 2
_NUM_ROWS = 6
_ROW_LENGTH = 3
_SOLUTION_SEED = 11


@pytest.fixture
def multi_matrix_spec() -> DatasetSpec:
    """Two generated strategies over several matrices, with a CG step override."""
    return DatasetSpec(
        mixture=MixtureSpec(
            counts={"gaussian_forward": 6, "cg_errors": 6},
            seed=1234,
            shuffle=False,
            strategy_overrides={"cg_errors": {"stop": 3}},
        ),
        scaling=GershgorinScaling(),
    )


def test_plan_totals_match_strategy_counts(
    multi_matrix_spec: DatasetSpec,
    make_bindings: Callable[[int, int], list[SystemBinding]],
    archive_source: InMemoryArchiveSource,
) -> None:
    bindings = make_bindings(_NUM_MATRICES, 1)
    allocation = _resolve_binding_strategy_counts(
        bindings=bindings,
        spec=multi_matrix_spec,
        num_matrix_samples=_NUM_MATRICES,
        archive_source=archive_source,
    )
    plan = plan_batches(allocation)

    budget = resolve_strategy_counts(
        multi_matrix_spec.mixture.counts,
        multi_matrix_spec.mixture.mix,
        multi_matrix_spec.mixture.total,
    )
    assert plan.total_rows == sum(budget.values())
    assert dict(plan.strategy_totals) == budget
    assert sum(binding.total_rows for binding in plan.bindings) == plan.total_rows


@pytest.fixture
def zero_count_allocation() -> BindingAllocation:
    """One binding that asks for one generated strategy and one archive strategy with no rows."""
    return BindingAllocation(
        counts=({"gaussian_forward": 4, "rhs_archive": 0},),
        file_indices=({},),
    )


def test_plan_omits_zero_count_strategies(zero_count_allocation: BindingAllocation) -> None:
    """A zero-count strategy is never run, so it must not reach the plan."""
    plan = plan_batches(zero_count_allocation)
    assert [strategy.name for strategy in plan.bindings[0].strategies] == ["gaussian_forward"]
    assert plan.total_rows == 4


@pytest.fixture
def seeded_archive_source() -> InMemoryArchiveSource:
    """In-memory archive holding ``_NUM_FILES`` small seeded vector files."""
    source = InMemoryArchiveSource()
    rng = np.random.default_rng(_FILE_SEED)
    for file_idx in range(_NUM_FILES):
        source.add(_ARCHIVE_DIR / f"rhs_{file_idx:02d}.txt", rng.standard_normal(_FILE_LENGTH))
    return source


def test_all_samples_archive_total_is_the_file_count_per_matrix(
    seeded_archive_source: InMemoryArchiveSource,
    make_bindings: Callable[[int, int], list[SystemBinding]],
) -> None:
    archive_glob = str(_ARCHIVE_DIR / "rhs_*.txt")
    spec = DatasetSpec(
        mixture=MixtureSpec(
            counts={_ARCHIVE_STRATEGY: ALL_SAMPLES},
            seed=0,
            strategy_overrides={_ARCHIVE_STRATEGY: {_GLOB_KEY: archive_glob}},
        ),
        scaling=GershgorinScaling(),
    )

    allocation = _resolve_binding_strategy_counts(
        bindings=make_bindings(_NUM_MATRICES, 1),
        spec=spec,
        num_matrix_samples=_NUM_MATRICES,
        archive_source=seeded_archive_source,
    )
    plan = plan_batches(allocation)

    assert plan.is_exact
    assert plan.total_rows == _NUM_MATRICES * _NUM_FILES
    assert _archive_pool_size(seeded_archive_source, archive_glob, skip=0) == _NUM_FILES
    assert [binding_counts[_ARCHIVE_STRATEGY] for binding_counts in allocation.counts] == [
        _NUM_FILES
    ] * _NUM_MATRICES


@pytest.fixture
def solution_rows() -> np.ndarray:
    """Seeded solution block with ``_NUM_ROWS`` rows of length ``_ROW_LENGTH``."""
    rng = np.random.default_rng(_SOLUTION_SEED)
    return rng.standard_normal((_NUM_ROWS, _ROW_LENGTH))


@pytest.fixture(params=["npy", "txt"])
def solution_file(
    request: pytest.FixtureRequest, archive_source: InMemoryArchiveSource, solution_rows: np.ndarray
) -> tuple[Path, int]:
    """A solution file and its row count: a ``.npy`` block, or a ``.txt`` holding one vector."""
    if request.param == "npy":
        return archive_source.add(Path("archive/solutions.npy"), solution_rows), _NUM_ROWS
    return (
        archive_source.add(Path("archive/solutions.txt"), np.arange(_ROW_LENGTH, dtype=np.float64)),
        1,
    )


def test_solution_path_total_is_known_before_generation(
    solution_file: tuple[Path, int],
    archive_source: InMemoryArchiveSource,
    make_bindings: Callable[[int, int], list[SystemBinding]],
) -> None:
    """Every binding receives all rows of the solution file."""
    path, rows = solution_file
    allocation = _resolve_binding_strategy_counts(
        bindings=make_bindings(_NUM_BINDINGS, 1),
        spec=DatasetSpec(
            mixture=MixtureSpec(counts={_SOLUTION_STRATEGY: ALL_SAMPLES}, seed=0),
            scaling=GershgorinScaling(),
        ),
        num_matrix_samples=_NUM_BINDINGS,
        has_solution_source=True,
        solution_rows_total=archive_source.row_count(path),
        archive_source=archive_source,
    )
    plan = plan_batches(allocation)

    assert plan.is_exact
    assert plan.total_rows == _NUM_BINDINGS * rows


@pytest.mark.parametrize("strategy", ["solution_archive", "rhs_archive"])
def test_samples_all_without_glob_is_rejected(
    make_bindings: Callable[[int, int], list[SystemBinding]],
    archive_source: InMemoryArchiveSource,
    strategy: str,
) -> None:
    """samples = -1 across several matrices requires a finite archive glob."""
    spec = DatasetSpec(mixture=MixtureSpec(counts={strategy: -1}, seed=0))

    with pytest.raises(ValueError):
        _resolve_binding_strategy_counts(
            bindings=make_bindings(2, 1),
            spec=spec,
            num_matrix_samples=2,
            archive_source=archive_source,
        )
