"""Paired frames and matrix-clustered speed-ratio summaries against a reference."""

from __future__ import annotations

import polars as pl
import pytest

from neuralls.domain.benchmarking.paired import (
    PAIRED_SCHEMA,
    SPEED_RATIO_SCHEMA,
    PairKind,
    paired_systems,
    speed_ratio_summary,
    speed_ratios,
)
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.shared.types import DatasetId, PreconditionerName
from tests.observation_support import (
    AMG,
    BROKEN,
    JACOBI,
    SyntheticRow,
    solved_row,
    synthetic_observations,
    unconverged_row,
)

SEED = 7
REFERENCE = PreconditionerName("reference")
METHOD = PreconditionerName("method")


def _summary(rows: list[SyntheticRow]) -> dict[str, object]:
    obs = synthetic_observations(rows)
    return speed_ratio_summary(obs, REFERENCE, MetricId.ONLINE_AMORTIZED_S, seed=SEED).row(
        0, named=True
    )


def _counts(summary: dict[str, object]) -> tuple[object, object, object]:
    return (
        summary["n_systems_both_solved"],
        summary["n_reference_only"],
        summary["n_method_only"],
    )


@pytest.fixture
def mixed_rows() -> list[SyntheticRow]:
    """s0 and s1 solved by both, s2 only by the method, s3 by neither, s4 only by the reference."""
    return [
        solved_row(REFERENCE, "s0", 10, 4.0),
        solved_row(REFERENCE, "s1", 10, 6.0),
        unconverged_row(REFERENCE, "s2", 20),
        unconverged_row(REFERENCE, "s3", 20),
        solved_row(REFERENCE, "s4", 30, 9.0),
        solved_row(METHOD, "s0", 10, 2.0),
        solved_row(METHOD, "s1", 10, 3.0),
        solved_row(METHOD, "s2", 20, 5.0),
        unconverged_row(METHOD, "s3", 20),
        unconverged_row(METHOD, "s4", 30),
    ]


@pytest.fixture
def three_ratios_on_one_matrix_and_one_on_others() -> list[SyntheticRow]:
    """Ratios 2, 4, 6 on matrix 10 and 100, 3, 5, 7 on matrices 20 to 50."""
    reference = {
        "a0": (10, 2.0),
        "a1": (10, 4.0),
        "a2": (10, 6.0),
        "b0": (20, 100.0),
        "c0": (30, 3.0),
        "d0": (40, 5.0),
        "e0": (50, 7.0),
    }
    return [
        row
        for system, (matrix, seconds) in reference.items()
        for row in (
            solved_row(REFERENCE, system, matrix, seconds),
            solved_row(METHOD, system, matrix, 1.0),
        )
    ]


def test_pairs_split_into_both_method_only_and_reference_only(
    mixed_rows: list[SyntheticRow],
) -> None:
    paired = paired_systems(
        synthetic_observations(mixed_rows), REFERENCE, MetricId.ONLINE_AMORTIZED_S
    )

    assert paired.select("system_id", "pair_kind", "reference_value", "method_value").rows() == [
        ("s0", PairKind.BOTH, 4.0, 2.0),
        ("s1", PairKind.BOTH, 6.0, 3.0),
        ("s2", PairKind.METHOD_ONLY, None, 5.0),
        ("s4", PairKind.REFERENCE_ONLY, 9.0, None),
    ]


def test_speed_ratio_fields_and_asymmetric_counts(mixed_rows: list[SyntheticRow]) -> None:
    obs = synthetic_observations(mixed_rows)
    summary = _summary(mixed_rows)

    assert speed_ratios(paired_systems(obs, REFERENCE, MetricId.ONLINE_AMORTIZED_S))[
        "ratio"
    ].to_list() == [
        2.0,
        2.0,
    ]
    assert summary["median_ratio"] == pytest.approx(2.0)
    assert _counts(summary) == (2, 1, 1)


def test_ratio_interval_resamples_matrix_clusters(
    three_ratios_on_one_matrix_and_one_on_others: list[SyntheticRow],
) -> None:
    summary = _summary(three_ratios_on_one_matrix_and_one_on_others)

    assert summary["n_matrices"] == 5
    assert summary["ci_low"] is not None
    assert summary == _summary(three_ratios_on_one_matrix_and_one_on_others)


def test_ratio_interval_clusters_same_matrix_id_separately_by_dataset() -> None:
    reference_seconds = {"a": 2.0, "b": 4.0, "c": 3.0, "d": 5.0, "e": 6.0}
    rows = [
        row
        for name, seconds in reference_seconds.items()
        for row in (
            solved_row(REFERENCE, name, 1, seconds, dataset=DatasetId(f"ds-{name}")),
            solved_row(METHOD, name, 1, 1.0, dataset=DatasetId(f"ds-{name}")),
        )
    ]

    summary = _summary(rows)

    assert summary["n_matrices"] == len(reference_seconds)
    assert summary["ci_low"] is not None


@pytest.mark.parametrize(
    ("rows", "counts", "ratios", "n_matrices", "median"),
    [
        pytest.param(
            [solved_row(REFERENCE, "s0", 1, 1.0), solved_row(METHOD, "s0", 1, 0.0)],
            (1, 0, 0),
            [],
            0,
            None,
            id="both-solved",
        ),
        pytest.param(
            [solved_row(REFERENCE, "s0", 1, 0.0), unconverged_row(METHOD, "s0", 1)],
            (0, 1, 0),
            [],
            0,
            None,
            id="reference-only",
        ),
        pytest.param(
            [unconverged_row(REFERENCE, "s0", 1), solved_row(METHOD, "s0", 1, 0.0)],
            (0, 0, 1),
            [],
            0,
            None,
            id="method-only",
        ),
        pytest.param(
            [
                solved_row(REFERENCE, "s0", 1, 1.0),
                solved_row(REFERENCE, "s1", 1, 2.0),
                solved_row(REFERENCE, "s2", 2, 4.0),
                solved_row(METHOD, "s0", 1, 0.0),
                solved_row(METHOD, "s1", 1, 0.0),
                solved_row(METHOD, "s2", 2, 1.0),
            ],
            (3, 0, 0),
            [4.0],
            1,
            4.0,
            id="zero-on-one-matrix-ratio-on-the-other",
        ),
    ],
)
def test_a_zero_time_counts_its_success_without_a_ratio(
    rows: list[SyntheticRow],
    counts: tuple[int, int, int],
    ratios: list[float],
    n_matrices: int,
    median: float | None,
) -> None:
    """A time of 0 s has no reference-over-method ratio, never an infinite one."""
    obs = synthetic_observations(rows)
    summary = _summary(rows)

    assert (
        speed_ratios(paired_systems(obs, REFERENCE, MetricId.ONLINE_AMORTIZED_S))["ratio"].to_list()
        == ratios
    )
    assert _counts(summary) == counts
    assert (summary["n_ratio"], summary["n_matrices"]) == (len(ratios), n_matrices)
    assert summary["median_ratio"] == median


def test_speed_ratios_keep_the_identity_of_the_system_each_ratio_belongs_to(
    mixed_rows: list[SyntheticRow],
) -> None:
    paired = paired_systems(
        synthetic_observations(mixed_rows), REFERENCE, MetricId.ONLINE_AMORTIZED_S
    )

    assert speed_ratios(paired).select(
        "method", "dataset", "matrix_id", "system_id", "ratio"
    ).rows() == [
        (METHOD, "ds", 10, "s0", 2.0),
        (METHOD, "ds", 10, "s1", 2.0),
    ]
    assert speed_ratios(paired).schema == pl.Schema(
        {
            "method": pl.String,
            "dataset": pl.String,
            "matrix_id": pl.Int64,
            "system_id": pl.String,
            "ratio": pl.Float64,
        }
    )


type SummaryCounts = tuple[int, int, int, int, int]
"""n_systems_both_solved, n_ratio, n_matrices, n_reference_only, n_method_only."""


# amortized online time = solve + setup / planned RHS of the matrix:
# amg 1+6/3, 2+6/3, 3+6/3 (matrix 1), 4+12/3 (matrix 2); jacobi 0.5+1/3, 0.6+1/3, 0.7+1/3,
# 0.8+2/3. The ratio is reference over method; two matrices are fewer than
# MIN_INTERVAL_MATRICES, so no pairing has an interval.
REFERENCE_COMPARISONS: tuple[
    tuple[PreconditionerName, PreconditionerName, list[float], SummaryCounts, float | None],
    ...,
] = (
    (
        JACOBI,
        AMG,
        [(0.5 + 1 / 3) / 3, (0.6 + 1 / 3) / 4, (0.7 + 1 / 3) / 5, (0.8 + 2 / 3) / 8],
        (4, 4, 2, 5, 0),
        0.22,
    ),
    (
        AMG,
        JACOBI,
        [3 / (0.5 + 1 / 3), 4 / (0.6 + 1 / 3), 5 / (0.7 + 1 / 3), 8 / (0.8 + 2 / 3)],
        (4, 4, 2, 0, 5),
        (4 / (0.6 + 1 / 3) + 5 / (0.7 + 1 / 3)) / 2,
    ),
    (JACOBI, BROKEN, [], (0, 0, 0, 9, 0), None),
    (AMG, BROKEN, [], (0, 0, 0, 4, 0), None),
)
"""Reference, method, the ratios, the counts and the median ratio of each pairing."""


def _summary_row(summary: pl.DataFrame, method: str) -> dict[str, object]:
    return summary.filter(pl.col("method") == method).row(0, named=True)


@pytest.mark.parametrize(
    ("reference", "method", "ratios", "counts", "median"),
    REFERENCE_COMPARISONS,
    ids=["jacobi-over-amg", "amg-over-jacobi", "jacobi-over-broken", "amg-over-broken"],
)
def test_speed_ratio_summary_of_the_online_time_of_each_pairing(
    unbalanced_observations: pl.DataFrame,
    reference: PreconditionerName,
    method: PreconditionerName,
    ratios: list[float],
    counts: SummaryCounts,
    median: float | None,
) -> None:
    per_system = speed_ratios(
        paired_systems(unbalanced_observations, reference, MetricId.ONLINE_AMORTIZED_S)
    )
    row = _summary_row(
        speed_ratio_summary(
            unbalanced_observations, reference, MetricId.ONLINE_AMORTIZED_S, seed=SEED
        ),
        method,
    )

    assert sorted(per_system.filter(pl.col("method") == method)["ratio"]) == pytest.approx(
        sorted(ratios)
    )
    assert (
        tuple(
            row[key]
            for key in (
                "n_systems_both_solved",
                "n_ratio",
                "n_matrices",
                "n_reference_only",
                "n_method_only",
            )
        )
        == counts
    )
    assert row["median_ratio"] == (None if median is None else pytest.approx(median))
    assert (row["ci_low"], row["ci_high"]) == (None, None)


def test_paired_frame_has_the_declared_schema_and_never_the_reference_as_method(
    unbalanced_observations: pl.DataFrame,
) -> None:
    paired = paired_systems(unbalanced_observations, JACOBI, MetricId.SOLVE_S)

    assert paired.schema == pl.Schema(PAIRED_SCHEMA)
    assert set(paired["method"]) == {AMG, BROKEN}


def test_a_reference_absent_from_the_observations_is_rejected(
    two_method_observations: pl.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="reference"):
        paired_systems(two_method_observations, BROKEN, MetricId.SOLVE_S)
    with pytest.raises(ValueError, match="reference"):
        speed_ratio_summary(two_method_observations, BROKEN, MetricId.SOLVE_S)


def test_a_matrix_unit_metric_is_rejected(two_method_observations: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="setup_s"):
        paired_systems(two_method_observations, JACOBI, MetricId.SETUP_S)


def test_summary_counts_the_distinct_matrices_the_interval_rests_on(
    two_method_observations: pl.DataFrame,
) -> None:
    summary = speed_ratio_summary(two_method_observations, JACOBI, MetricId.SOLVE_S, seed=SEED)

    assert summary.schema == pl.Schema(SPEED_RATIO_SCHEMA)
    assert summary.drop("median_ratio", "ci_low", "ci_high").row(0, named=True) == {
        "method": AMG,
        "n_systems_both_solved": 4,
        "n_ratio": 4,
        "n_matrices": 2,
        "n_reference_only": 5,
        "n_method_only": 0,
    }


def test_the_median_is_that_of_the_reference_over_method_ratios(
    two_method_observations: pl.DataFrame,
) -> None:
    summary = speed_ratio_summary(two_method_observations, JACOBI, MetricId.SOLVE_S, seed=SEED)

    # 0.5/1, 0.6/2, 0.7/3, 0.8/4 = 0.5, 0.3, 0.2333.., 0.2: median (0.2333.. + 0.3) / 2
    assert _summary_row(summary, AMG)["median_ratio"] == pytest.approx((0.7 / 3 + 0.3) / 2)


def test_a_method_with_no_ratio_has_null_statistics_but_its_counts(
    unbalanced_observations: pl.DataFrame,
) -> None:
    row = _summary_row(
        speed_ratio_summary(unbalanced_observations, JACOBI, MetricId.SOLVE_S, seed=SEED), BROKEN
    )

    assert row == {
        "method": BROKEN,
        "n_systems_both_solved": 0,
        "n_ratio": 0,
        "n_matrices": 0,
        "n_reference_only": 9,
        "n_method_only": 0,
        "median_ratio": None,
        "ci_low": None,
        "ci_high": None,
    }
