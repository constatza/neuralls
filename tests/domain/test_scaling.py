"""Scaling over experiments: series matched by method identity, and their log-log slopes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import polars as pl
import pytest

from neuralls.domain.benchmarking.scaling import (
    AmbiguousSeriesError,
    Fitted,
    MixedSizesError,
    NonPositive,
    NotHeldOutError,
    SizePoint,
    Slope,
    SlopeStatus,
    TooFewPoints,
    loglog_slope,
    scaling_breakeven,
    scaling_series,
    series_slopes,
    slopes_table,
)
from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    MethodIdentity,
    StandaloneMethodPresentation,
    method_identity,
    qualify_method,
)
from neuralls.domain.presentation.provenance import DatasetPresentation, DatasetSourceProvenance
from neuralls.domain.solver.models.cost import Known, NotApplicable, StageCost
from neuralls.shared.scientific_description.catalog import RANK, make_fact
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.types import CostProvenance, PreconditionerName
from tests.observation_support import solved_row, synthetic_observations

SIZES = (100, 400, 1600)
JACOBI = ScientificDescription("Jacobi")
POD = ScientificDescription("POD", facts=(make_fact(RANK, 8),))
N_MATRICES = 2
FIT_S = 6.0

type PointBuilder = Callable[..., SizePoint]


@pytest.fixture
def identities(dataset_presentation: DatasetPresentation) -> Mapping[str, MethodIdentity]:
    """Jacobi, and one POD method fitted on the data of two different matrix families."""
    large_mesh = replace(
        dataset_presentation, source=DatasetSourceProvenance(ScientificDescription("Large mesh"))
    )
    presentations: dict[str, ConfiguredMethodPresentation] = {
        "jacobi": StandaloneMethodPresentation(JACOBI),
        "pod-small": qualify_method(POD, dataset_presentation, 4),
        "pod-large": qualify_method(POD, large_mesh, 4),
    }
    return {name: method_identity(configured) for name, configured in presentations.items()}


@pytest.fixture
def point(identities: Mapping[str, MethodIdentity]) -> PointBuilder:
    """A point of held-out systems: Jacobi iterations grow as sqrt(n), the POD method's stay flat.

    The POD method is named ``pod_name`` there; its solve takes 3e-5 n seconds, Jacobi's
    1e-6 n^1.5, so it is the faster one only at 1600 unknowns, by 0.016 s a pair.
    """

    def build(
        n_dofs: int,
        pod_name: str,
        *,
        held_out: bool = True,
        sizes: Sequence[int] = (),
        extra: Sequence[str] = (),
    ) -> SizePoint:
        rows = [
            solved_row(PreconditionerName(name), f"s{matrix}", matrix, seconds, iterations)
            for matrix in range(N_MATRICES)
            for name, seconds, iterations in (
                ("jacobi", 1e-6 * n_dofs**1.5, round(n_dofs**0.5)),
                *((name, 3e-5 * n_dofs, 7) for name in (pod_name, *extra)),
            )
        ]
        per_matrix = sizes or (n_dofs,) * N_MATRICES
        systems = synthetic_observations(rows).with_columns(
            n_dofs=pl.col("matrix_id").replace_strict(
                dict(enumerate(per_matrix)), return_dtype=pl.Int64
            ),
            held_out=pl.lit(value=held_out),
        )
        offline: dict[PreconditionerName, StageCost] = {
            PreconditionerName(name): Known(FIT_S, None, CostProvenance.HISTORICAL)
            for name in (pod_name, *extra)
        }
        offline[PreconditionerName("jacobi")] = NotApplicable()
        return SizePoint(
            systems,
            {PreconditionerName(name): identities[name] for name in ("jacobi", pod_name, *extra)},
            offline,
        )

    return build


@pytest.fixture
def points(point: PointBuilder) -> tuple[SizePoint, ...]:
    """Three sizes; the POD method is refitted, and renamed, at the largest."""
    return (
        point(SIZES[0], "pod-small"),
        point(SIZES[1], "pod-small"),
        point(SIZES[2], "pod-large"),
    )


@pytest.mark.parametrize(
    ("values", "exponent"),
    [([3.0 * n for n in SIZES], 1.0), ([0.5 * n**1.5 for n in SIZES], 1.5)],
    ids=["linear", "three-halves"],
)
def test_the_slope_of_a_power_law_is_its_exponent(values: Sequence[float], exponent: float) -> None:
    fit = loglog_slope(SIZES, values)

    assert isinstance(fit, Fitted)
    assert (fit.slope, fit.n_points) == (pytest.approx(exponent), len(SIZES))


@pytest.mark.parametrize(
    ("sizes", "values", "expected"),
    [
        ((100,), [2.0], TooFewPoints(1)),
        ((100, 100), [2.0, 3.0], TooFewPoints(1)),
        (SIZES, [1.0, 0.0, 2.0], NonPositive(0.0)),
        (SIZES, [1.0, 2.0, -4.0], NonPositive(-4.0)),
    ],
    ids=["one-size", "one-size-twice", "zero", "negative"],
)
def test_a_slope_needs_two_sizes_and_positive_values(
    sizes: Sequence[int], values: Sequence[float], expected: Slope
) -> None:
    assert loglog_slope(sizes, values) == expected


def test_one_method_under_another_name_and_fit_dataset_is_one_series(
    points: tuple[SizePoint, ...], identities: Mapping[str, MethodIdentity]
) -> None:
    series = scaling_series(points)

    assert identities["pod-small"] == identities["pod-large"]
    assert series.identities == (identities["jacobi"], identities["pod-small"])
    iterations = series.frame.filter(pl.col("metric") == "iterations")
    assert iterations.select("series", "point", "n_dofs", "method", "mean_over_systems").rows() == [
        (0, 0, 100, "jacobi", 10.0),
        (0, 1, 400, "jacobi", 20.0),
        (0, 2, 1600, "jacobi", 40.0),
        (1, 0, 100, "pod-small", 7.0),
        (1, 1, 400, "pod-small", 7.0),
        (1, 2, 1600, "pod-large", 7.0),
    ]


def test_slopes_and_break_even_follow_each_series_across_the_sizes(
    points: tuple[SizePoint, ...],
) -> None:
    series = scaling_series(points)

    slopes = slopes_table(series_slopes(series)).filter(
        pl.col("metric").is_in(["iterations", "solve_s"])
    )
    breakeven = scaling_breakeven(points, series)

    assert slopes.to_dicts() == [
        pytest.approx(
            {
                "series": number,
                "metric": metric,
                "slope_status": SlopeStatus.FITTED.value,
                "slope": slope,
                "n_points": len(SIZES),
            },
            abs=1e-12,
        )
        for number, metric, slope in (
            (0, "iterations", 0.5),
            (0, "solve_s", 1.5),
            (1, "iterations", 0.0),
            (1, "solve_s", 1.0),
        )
    ]
    columns = ("point", "n_dofs", "series", "reference_series", "method", "break_even")
    assert breakeven.select(*columns, "breakeven_full").to_dicts() == [
        pytest.approx(dict(zip((*columns, "breakeven_full"), row, strict=True)))
        for row in (
            (0, 100, 1, 0, "pod-small", "never", None),
            (1, 400, 1, 0, "pod-small", "never", None),
            (2, 1600, 1, 0, "pod-large", "breaks_even", FIT_S / 0.016),
        )
    ]


def test_a_method_at_one_size_only_has_no_slope(point: PointBuilder) -> None:
    series = scaling_series([point(SIZES[0], "pod-small")])

    assert slopes_table(series_slopes(series))["slope_status"].unique().to_list() == [
        SlopeStatus.TOO_FEW_POINTS.value
    ]


def test_two_methods_of_one_point_with_one_identity_are_refused(point: PointBuilder) -> None:
    with pytest.raises(AmbiguousSeriesError) as raised:
        scaling_series(
            [point(SIZES[0], "pod-small"), point(SIZES[1], "pod-small", extra=["pod-large"])]
        )

    assert (raised.value.point, raised.value.methods) == (1, ("pod-large", "pod-small"))


def test_a_point_with_a_system_that_is_not_held_out_is_refused(point: PointBuilder) -> None:
    with pytest.raises(NotHeldOutError) as raised:
        scaling_series([point(SIZES[0], "pod-small", held_out=False)])

    assert (raised.value.point, raised.value.systems) == (0, ("s0", "s1"))


def test_a_point_holding_two_sizes_is_refused(point: PointBuilder) -> None:
    with pytest.raises(MixedSizesError) as raised:
        scaling_series([point(SIZES[0], "pod-small", sizes=(SIZES[1], SIZES[0]))])

    assert (raised.value.point, raised.value.sizes) == (0, (SIZES[0], SIZES[1]))
