"""Planning turns case entries into concrete systems bound to matrices, rows and seeds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from neuralls.composition.comparison import plan
from neuralls.composition.comparison.models import MatrixRef
from neuralls.composition.comparison.plan import (
    DatasetShapeError,
    DatasetShapeRule,
    MatrixSelectionError,
    MatrixSelectionReason,
    derive_seed,
    plan_systems,
)
from neuralls.domain.dataset_shape import DatasetShape, HeldOutFold, MultiMatrix, SingleMatrix
from neuralls.domain.solver.models.provenance import HeldOutMatrix, SharedSingleMatrix
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason
from neuralls.shared.types import MatrixId

type PinTestFold = Callable[[Path, tuple[int, ...]], None]

_GAUSSIAN = {"kind": "gaussian"}
_DIMENSION = 2
_FIRST_ONE = {"kind": "first_n", "n": 1}


@dataclass(slots=True)
class _InMemoryDatasets:
    """Dataset shapes, dimensions and pinned folds held as values, behind the planner's readers.

    Each dataset is its per-row matrix bindings (the matrix id stored at every row), as the
    readers in `platform/storage/dataset_shape.py` see them; those readers have their own tests.
    """

    bindings: dict[Path, tuple[int, ...]] = field(default_factory=dict)
    dimensions: dict[Path, int] = field(default_factory=dict)
    folds: dict[Path, HeldOutFold] = field(default_factory=dict)

    def add(self, directory: Path, bindings: tuple[int, ...], dimension: int = _DIMENSION) -> Path:
        self.bindings[directory] = bindings
        self.dimensions[directory] = dimension
        return directory

    def pin(self, directory: Path, test_rows: tuple[int, ...]) -> None:
        rows_by_matrix: dict[MatrixId, tuple[int, ...]] = {}
        for row in test_rows:
            matrix_id = MatrixId(self.bindings[directory][row])
            rows_by_matrix[matrix_id] = (*rows_by_matrix.get(matrix_id, ()), row)
        self.folds[directory] = HeldOutFold(rows_by_matrix=rows_by_matrix)

    def classify(self, directory: Path) -> DatasetShape:
        matrix_ids = tuple(sorted({MatrixId(i) for i in self.bindings[directory]}))
        if len(matrix_ids) == 1:
            return SingleMatrix(matrix_id=matrix_ids[0])
        return MultiMatrix(matrix_ids=matrix_ids)

    def load_fold(self, directory: Path) -> HeldOutFold:
        if directory not in self.folds:
            raise StageInputsStale(
                StageInputsStaleReason.SPLIT_MISSING, f"Dataset '{directory}' has no pinned split"
            )
        return self.folds[directory]

    def dimension(self, directory: Path) -> int:
        return self.dimensions[directory]


@pytest.fixture
def datasets(monkeypatch: pytest.MonkeyPatch) -> _InMemoryDatasets:
    """The planner's dataset readers, answered from memory."""
    store = _InMemoryDatasets()
    monkeypatch.setattr(plan, "classify_dataset", store.classify)
    monkeypatch.setattr(plan, "load_held_out_fold", store.load_fold)
    monkeypatch.setattr(plan, "system_dimension", store.dimension)
    return store


@pytest.fixture
def single_matrix_dataset(datasets: _InMemoryDatasets) -> Path:
    """One matrix (id 7) with four right-hand-side rows."""
    return datasets.add(Path("single"), (7, 7, 7, 7))


@pytest.fixture
def sparse_id_dataset(datasets: _InMemoryDatasets) -> Path:
    """Two matrices whose ids (5, 9) differ from every row position: rows 0-1 are 5, rows 2-3 are 9."""
    return datasets.add(Path("multi"), (5, 5, 9, 9))


@pytest.fixture
def pin_test_fold(datasets: _InMemoryDatasets) -> PinTestFold:
    """Hold out the given rows of a dataset, as generation's pinned split would."""
    return datasets.pin


def _case(
    *,
    comparisons: list[dict[str, object]] | None = None,
    sweeps: list[dict[str, object]] | None = None,
    datasets: tuple[str, ...] = ("ds",),
) -> CaseConfig:
    return CaseConfig.model_validate(
        {
            "datasets": [
                {"id": name, "source": DatasetFile(Path(f"{name}.toml"))} for name in datasets
            ],
            "comparisons": comparisons or [],
            "comparison_sweeps": sweeps or [],
        }
    )


def _comparison(entry_id: str = "c", **fields: object) -> dict[str, object]:
    return {"id": entry_id, "matrix_dataset": "ds", "rhs_source": _GAUSSIAN, **fields}


def _sweep(prefix: str = "sw", **fields: object) -> dict[str, object]:
    return {
        "id_prefix": prefix,
        "matrix_dataset": "ds",
        "rhs_source": _GAUSSIAN,
        "selector": _FIRST_ONE,
        **fields,
    }


class TestSingleMatrixComparisons:
    def test_one_system_keeps_the_entry_id_and_shares_the_matrix(
        self, single_matrix_dataset: Path
    ) -> None:
        (system,) = plan_systems(_case(comparisons=[_comparison()]), {"ds": single_matrix_dataset})

        assert system.entry.id == "c"
        assert system.matrix == MatrixRef(matrix_id=MatrixId(7), row=0)
        assert system.rhs_row is None
        assert system.provenance == SharedSingleMatrix(raw_matrix_index=0)

    def test_rhs_count_expands_into_independently_seeded_systems(
        self, single_matrix_dataset: Path
    ) -> None:
        case = _case(comparisons=[_comparison(rhs_count=3, seed=42)])

        systems = plan_systems(case, {"ds": single_matrix_dataset})

        assert [s.entry.id for s in systems] == ["c-0", "c-1", "c-2"]
        assert [s.entry.seed for s in systems] == [
            derive_seed(42, MatrixId(7), ordinal) for ordinal in range(3)
        ]
        assert len({s.entry.seed for s in systems}) == 3

    def test_dataset_kind_takes_the_first_held_out_rows_on_the_one_matrix(
        self, single_matrix_dataset: Path, pin_test_fold: PinTestFold
    ) -> None:
        pin_test_fold(single_matrix_dataset, (1, 3))
        case = _case(
            comparisons=[_comparison(rhs_source={"kind": "dataset"}, rhs_count=2)],
        )

        systems = plan_systems(case, {"ds": single_matrix_dataset})

        assert [s.rhs_row for s in systems] == [1, 3]
        assert {s.matrix for s in systems} == {MatrixRef(matrix_id=MatrixId(7), row=0)}


class TestSweeps:
    def test_first_n_selects_held_out_matrices_by_id_and_binds_their_first_row(
        self, sparse_id_dataset: Path, pin_test_fold: PinTestFold
    ) -> None:
        pin_test_fold(sparse_id_dataset, (0, 1, 2, 3))

        (system,) = plan_systems(_case(sweeps=[_sweep()]), {"ds": sparse_id_dataset})

        assert system.entry.id == "sw-5"
        assert system.matrix == MatrixRef(matrix_id=MatrixId(5), row=0)
        assert system.provenance == HeldOutMatrix(matrix_id=MatrixId(5), raw_matrix_index=0)

    def test_every_selected_matrix_draws_its_own_rhs_seeds(
        self, sparse_id_dataset: Path, pin_test_fold: PinTestFold
    ) -> None:
        pin_test_fold(sparse_id_dataset, (0, 1, 2, 3))
        case = _case(
            sweeps=[_sweep(selector={"kind": "first_n", "n": 2}, rhs_count=2, seed=42)],
        )

        systems = plan_systems(case, {"ds": sparse_id_dataset})

        assert [s.entry.id for s in systems] == ["sw-5-0", "sw-5-1", "sw-9-0", "sw-9-1"]
        assert len({s.entry.seed for s in systems}) == 4

    def test_dataset_kind_takes_each_matrixs_own_held_out_rows(
        self, sparse_id_dataset: Path, pin_test_fold: PinTestFold
    ) -> None:
        pin_test_fold(sparse_id_dataset, (0, 2, 3))
        case = _case(
            sweeps=[
                _sweep(
                    selector={"kind": "first_n", "n": 2},
                    rhs_source={"kind": "dataset"},
                    rhs_count=1,
                )
            ]
        )

        systems = plan_systems(case, {"ds": sparse_id_dataset})

        assert [(s.matrix.matrix_id, s.rhs_row, s.matrix.row) for s in systems] == [
            (5, 0, 0),
            (9, 2, 2),
        ]

    def test_a_dataset_without_a_pinned_split_asks_for_generation(
        self, sparse_id_dataset: Path
    ) -> None:
        with pytest.raises(StageInputsStale):
            plan_systems(_case(sweeps=[_sweep()]), {"ds": sparse_id_dataset})


class TestTypedPlanErrors:
    @pytest.mark.parametrize(
        ("bindings", "entry", "expected"),
        [
            (
                (5, 5, 9, 9),
                {"comparisons": [_comparison()]},
                (DatasetShapeRule.COMPARISON_NEEDS_SINGLE_MATRIX, "c", "ds", 2),
            ),
            (
                (7, 7),
                {"sweeps": [_sweep()]},
                (DatasetShapeRule.SWEEP_NEEDS_MULTI_MATRIX, "sw", "ds", 1),
            ),
        ],
        ids=["comparison-on-many-matrices", "sweep-on-one-matrix"],
    )
    def test_a_dataset_of_the_wrong_shape_is_a_typed_error(
        self,
        datasets: _InMemoryDatasets,
        pin_test_fold: PinTestFold,
        bindings: tuple[int, ...],
        entry: dict[str, list[dict[str, object]]],
        expected: tuple[DatasetShapeRule, str, str, int],
    ) -> None:
        directory = datasets.add(Path("ds"), bindings)
        pin_test_fold(directory, (0, 1))

        with pytest.raises(DatasetShapeError) as raised:
            plan_systems(_case(**entry), {"ds": directory})

        error = raised.value
        assert (error.reason, error.entry, error.dataset, error.matrices) == expected

    @pytest.mark.parametrize(
        ("selector", "expected"),
        [
            (
                {"kind": "first_n", "n": 3},
                (MatrixSelectionReason.FEWER_HELD_OUT_THAN_FIRST_N, 3),
            ),
            (
                {"kind": "fraction", "p": 0.1, "seed": 0},
                (MatrixSelectionReason.SELECTS_NO_MATRIX, 0),
            ),
        ],
        ids=["first-n-above-the-held-out-count", "fraction-selecting-nothing"],
    )
    def test_a_selector_that_cannot_choose_its_matrices_is_a_typed_error(
        self,
        sparse_id_dataset: Path,
        pin_test_fold: PinTestFold,
        selector: dict[str, object],
        expected: tuple[MatrixSelectionReason, int],
    ) -> None:
        """Two matrices are held out, so first_n 3 would silently compare on fewer."""
        pin_test_fold(sparse_id_dataset, (0, 1, 2, 3))

        with pytest.raises(MatrixSelectionError) as raised:
            plan_systems(_case(sweeps=[_sweep(selector=selector)]), {"ds": sparse_id_dataset})

        error = raised.value
        assert (error.reason, error.requested, error.entry, error.held_out) == (*expected, "sw", 2)


class TestCaseWideChecks:
    def test_comparisons_and_sweeps_plan_in_declared_order(
        self,
        single_matrix_dataset: Path,
        sparse_id_dataset: Path,
        pin_test_fold: PinTestFold,
    ) -> None:
        pin_test_fold(sparse_id_dataset, (0, 1, 2, 3))
        case = _case(
            comparisons=[_comparison("one")],
            sweeps=[_sweep("many", matrix_dataset="multi")],
            datasets=("ds", "multi"),
        )

        systems = plan_systems(case, {"ds": single_matrix_dataset, "multi": sparse_id_dataset})

        assert [s.entry.id for s in systems] == ["one", "many-5"]
