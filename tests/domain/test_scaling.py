"""Scaling over experiments: series matched by method identity, and their log-log slopes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import polars as pl
import pytest

from neuralls.domain.benchmarking.scaling import (
    Fitted,
    IncompletePoint,
    IncompletePoints,
    LineFit,
    MixedMatrixSets,
    MixedSizes,
    NoCompletedMethod,
    NonPositive,
    NotHeldOut,
    PointDefect,
    SeriesKey,
    SharedIdentity,
    SizePoint,
    SlopeStatus,
    TooFewPoints,
    loglog_slope,
    scaling_breakeven,
    scaling_series,
    series_slopes,
    size_point,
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
from neuralls.shared.rhs_recipe import recipe_key
from neuralls.shared.scientific_description.catalog import RANK, make_fact
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.types import CostProvenance, DatasetId, PreconditionerName, SystemId
from tests.observation_support import (
    DATASET,
    SyntheticRow,
    solved_row,
    unconverged_row,
)
from tests.recipe_support import SINE
from tests.scaling_support import RHS_CLASS, point_systems

SIZES = (100, 400, 1600)
JACOBI = ScientificDescription("Jacobi")
POD = ScientificDescription("POD", facts=(make_fact(RANK, 8),))
N_MATRICES = 2
FIT_S = 6.0
OTHER_DATASET = DatasetId("another-mesh")
SINE_CLASS = recipe_key(SINE)
SINE_MATRICES = 3
SINE_ITERATIONS = 31
ITERATION_COLUMNS = ("series", "rhs_class", "point", "n_dofs", "method", "mean_over_systems")

type PointBuilder = Callable[..., SizePoint | PointDefect]


def _jacobi_iterations(n_dofs: int) -> int:
    return round(n_dofs**0.5)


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
    ``unconverged`` names the matrices whose Jacobi solve missed the tolerance.
    """

    def build(
        n_dofs: int,
        pod_name: str,
        *,
        held_out: bool = True,
        sizes: Sequence[int] = (),
        extra: Sequence[str] = (),
        datasets: Sequence[DatasetId] = (),
        unconverged: Sequence[int] = (),
    ) -> SizePoint | PointDefect:
        per_matrix = datasets or (DATASET,) * N_MATRICES
        jacobi = PreconditionerName("jacobi")
        rows: list[SyntheticRow] = []
        for matrix in range(N_MATRICES):
            rows.append(
                unconverged_row(jacobi, f"s{matrix}", matrix, per_matrix[matrix])
                if matrix in unconverged
                else solved_row(
                    jacobi,
                    f"s{matrix}",
                    matrix,
                    1e-6 * n_dofs**1.5,
                    _jacobi_iterations(n_dofs),
                    per_matrix[matrix],
                )
            )
            rows.extend(
                solved_row(
                    PreconditionerName(name),
                    f"s{matrix}",
                    matrix,
                    3e-5 * n_dofs,
                    7,
                    per_matrix[matrix],
                )
                for name in (pod_name, *extra)
            )
        systems = point_systems(rows, n_dofs, held_out=held_out)
        if sizes:
            systems = systems.with_columns(
                n_dofs=pl.col("matrix_id").replace_strict(
                    dict(enumerate(sizes)), return_dtype=pl.Int64
                )
            )
        offline: dict[PreconditionerName, StageCost] = {
            PreconditionerName(name): Known(FIT_S, None, CostProvenance.HISTORICAL)
            for name in (pod_name, *extra)
        }
        offline[jacobi] = NotApplicable()
        return size_point(
            systems,
            {PreconditionerName(name): identities[name] for name in ("jacobi", pod_name, *extra)},
            offline,
            (),
        )

    return build


@pytest.fixture
def sized(point: PointBuilder) -> Callable[..., SizePoint]:
    """`point` for the arguments that give a point of a scaling analysis."""

    def build(n_dofs: int, pod_name: str, *, unconverged: Sequence[int] = ()) -> SizePoint:
        built = point(n_dofs, pod_name, unconverged=unconverged)
        if not isinstance(built, SizePoint):
            raise TypeError(built)
        return built

    return build


@pytest.fixture
def points(sized: Callable[..., SizePoint]) -> tuple[SizePoint, ...]:
    """Three sizes; the POD method is refitted, and renamed, at the largest."""
    return (
        sized(SIZES[0], "pod-small"),
        sized(SIZES[1], "pod-small"),
        sized(SIZES[2], "pod-large"),
    )


@pytest.fixture
def two_class_points(identities: Mapping[str, MethodIdentity]) -> tuple[SizePoint, ...]:
    """Jacobi alone on two right-hand-side classes at two sizes, with different system counts.

    The Gaussian class has two systems of sqrt(n) iterations, the sinusoidal one three of
    ``SINE_ITERATIONS``, so a mean pooled over both would be neither class's.
    """
    jacobi = PreconditionerName("jacobi")

    def build(n_dofs: int) -> SizePoint:
        gaussian = point_systems(
            [
                solved_row(jacobi, f"g{matrix}", matrix, 1.0, _jacobi_iterations(n_dofs))
                for matrix in range(N_MATRICES)
            ],
            n_dofs,
        )
        sine = point_systems(
            [
                solved_row(jacobi, f"w{matrix}", matrix, 1.0, SINE_ITERATIONS)
                for matrix in range(SINE_MATRICES)
            ],
            n_dofs,
            recipe=SINE_CLASS,
        )
        built = size_point(
            pl.concat([gaussian, sine]),
            {jacobi: identities["jacobi"]},
            {jacobi: NotApplicable()},
            (),
        )
        if not isinstance(built, SizePoint):
            raise TypeError(built)
        return built

    return (build(SIZES[0]), build(SIZES[1]))


@pytest.mark.parametrize(
    ("values", "exponent"),
    [([3.0 * n for n in SIZES], 1.0), ([0.5 * n**1.5 for n in SIZES], 1.5)],
    ids=["linear", "three-halves"],
)
def test_the_slope_of_a_power_law_is_its_exponent(values: Sequence[float], exponent: float) -> None:
    fit = loglog_slope(SIZES, values)

    assert isinstance(fit, Fitted)
    assert fit.slope == pytest.approx(exponent)


@pytest.mark.parametrize(
    ("sizes", "values", "expected"),
    [
        ((100,), [2.0], TooFewPoints()),
        ((100, 100), [2.0, 3.0], TooFewPoints()),
        (SIZES, [1.0, 0.0, 2.0], NonPositive(0.0)),
        (SIZES, [1.0, 2.0, -4.0], NonPositive(-4.0)),
    ],
    ids=["one-size", "one-size-twice", "zero", "negative"],
)
def test_a_slope_needs_two_sizes_and_positive_values(
    sizes: Sequence[int], values: Sequence[float], expected: LineFit
) -> None:
    assert loglog_slope(sizes, values) == expected


def test_one_method_under_another_name_and_fit_dataset_is_one_series(
    points: tuple[SizePoint, ...], identities: Mapping[str, MethodIdentity]
) -> None:
    series = scaling_series(points)

    assert identities["pod-small"] == identities["pod-large"]
    assert series.keys == (
        SeriesKey(identities["jacobi"], RHS_CLASS),
        SeriesKey(identities["pod-small"], RHS_CLASS),
    )
    iterations = series.frame.filter(pl.col("metric") == "iterations")
    assert iterations.select(ITERATION_COLUMNS).rows() == [
        (0, RHS_CLASS, 0, 100, "jacobi", 10.0),
        (0, RHS_CLASS, 1, 400, "jacobi", 20.0),
        (0, RHS_CLASS, 2, 1600, "jacobi", 40.0),
        (1, RHS_CLASS, 0, 100, "pod-small", 7.0),
        (1, RHS_CLASS, 1, 400, "pod-small", 7.0),
        (1, RHS_CLASS, 2, 1600, "pod-large", 7.0),
    ]


def test_each_right_hand_side_class_is_its_own_series_and_never_pooled(
    two_class_points: tuple[SizePoint, ...],
) -> None:
    """Five systems a size, two of one class: each series holds its own class's mean."""
    series = scaling_series(two_class_points)

    iterations = series.frame.filter(pl.col("metric") == "iterations")
    slopes = slopes_table(series_slopes(series), series).filter(pl.col("metric") == "iterations")
    assert (
        [key.recipe for key in series.keys],
        iterations.select(*ITERATION_COLUMNS, "n_planned").rows(),
        slopes.select("series", "rhs_class", "slope_status", "n_sizes").rows(),
        [round(slope, 9) for slope in slopes["slope"]],
    ) == (
        [RHS_CLASS, SINE_CLASS],
        [
            (0, RHS_CLASS, 0, 100, "jacobi", 10.0, N_MATRICES),
            (0, RHS_CLASS, 1, 400, "jacobi", 20.0, N_MATRICES),
            (1, SINE_CLASS, 0, 100, "jacobi", float(SINE_ITERATIONS), SINE_MATRICES),
            (1, SINE_CLASS, 1, 400, "jacobi", float(SINE_ITERATIONS), SINE_MATRICES),
        ],
        [(0, RHS_CLASS, "fitted", 2), (1, SINE_CLASS, "fitted", 2)],
        [0.5, 0.0],
    )


def test_slopes_and_break_even_follow_each_series_across_the_sizes(
    points: tuple[SizePoint, ...],
) -> None:
    series = scaling_series(points)

    slopes = slopes_table(series_slopes(series), series).filter(
        pl.col("metric").is_in(["iterations", "solve_s"])
    )
    breakeven = scaling_breakeven(points, series)

    assert slopes.drop("incomplete_points", "missing_points").to_dicts() == [
        pytest.approx(
            {
                "series": number,
                "rhs_class": RHS_CLASS,
                "metric": metric,
                "slope_status": SlopeStatus.FITTED.value,
                "slope": slope,
                "n_sizes": len(SIZES),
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
    columns = (
        "point",
        "rhs_class",
        "matrix_set",
        "n_dofs",
        "series",
        "reference_series",
        "method",
        "break_even",
    )
    assert breakeven.select(*columns, "breakeven_full").to_dicts() == [
        pytest.approx(dict(zip((*columns, "breakeven_full"), row, strict=True)))
        for row in (
            (0, RHS_CLASS, DATASET, 100, 1, 0, "pod-small", "never", None),
            (1, RHS_CLASS, DATASET, 400, 1, 0, "pod-small", "never", None),
            (2, RHS_CLASS, DATASET, 1600, 1, 0, "pod-large", "breaks_even", FIT_S / 0.016),
        )
    ]


def test_a_series_with_an_unconverged_system_has_no_slope_where_the_mean_omits_it(
    sized: Callable[..., SizePoint],
) -> None:
    """Jacobi's iteration mean at the middle size is over one of two systems; its setups are whole."""
    series = scaling_series(
        [
            sized(SIZES[0], "pod-small"),
            sized(SIZES[1], "pod-small", unconverged=[1]),
            sized(SIZES[2], "pod-small"),
        ]
    )

    fits = {
        (slope.series, slope.metric.value): slope.fit
        for slope in series_slopes(series)
        if slope.metric.value in ("iterations", "setup_s")
    }
    assert (
        fits[0, "iterations"],
        [type(fits[key]) for key in ((0, "setup_s"), (1, "iterations"), (1, "setup_s"))],
    ) == (IncompletePoints((IncompletePoint(1, N_MATRICES, 1),)), [Fitted, Fitted, Fitted])


def test_a_method_at_one_size_only_has_no_slope(sized: Callable[..., SizePoint]) -> None:
    series = scaling_series([sized(SIZES[0], "pod-small")])

    assert slopes_table(series_slopes(series), series)["slope_status"].unique().to_list() == [
        SlopeStatus.TOO_FEW_POINTS.value
    ]


@pytest.mark.parametrize(
    ("arguments", "defect"),
    [
        (
            {"extra": ["pod-large"]},
            SharedIdentity((PreconditionerName("pod-large"), PreconditionerName("pod-small"))),
        ),
        ({"held_out": False}, NotHeldOut((SystemId("s0"), SystemId("s1")))),
        ({"sizes": (SIZES[1], SIZES[0])}, MixedSizes((SIZES[0], SIZES[1]))),
        (
            {"datasets": (DATASET, OTHER_DATASET)},
            MixedMatrixSets(tuple(sorted((DATASET, OTHER_DATASET)))),
        ),
    ],
    ids=["one-identity-twice", "not-held-out", "two-sizes", "two-matrix-sets"],
)
def test_an_experiment_that_is_no_point_is_returned_as_its_defect(
    point: PointBuilder, arguments: Mapping[str, object], defect: PointDefect
) -> None:
    assert point(SIZES[0], "pod-small", **arguments) == defect


def test_an_experiment_without_a_system_is_no_point() -> None:
    assert size_point(point_systems([], SIZES[0]), {}, {}, ()) == NoCompletedMethod()
