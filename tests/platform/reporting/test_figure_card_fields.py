"""The fields a group figure's card records about the statistic it draws, present and typed.

A card is built the way the report sink builds it: the figure plan of a group report goes
through ``build_figure_card`` and ``card_payload``. ``metric``, ``population`` and ``statistic`` name
what is summarized. The payload is read by key:

- ``interval`` is a table on every card whose ``kind`` is ``per_method``, each method's entry a
  ``matrix_cluster_bootstrap`` or ``two_level_bootstrap`` (with ``resampled``, ``level``,
  ``resamples`` and ``matrices``) or ``too_few_matrices`` (``matrices``, ``minimum``), or
  ``not_drawn_by_kind``;
- ``r_m`` lists the distinct planned RHS counts per matrix, present only on online metrics;
- ``outcome_counts`` holds, per method, the number of systems with each outcome;
- ``timing_spread`` holds, per method, the median relative spread of its timing repeats, and
  ``timing_warning`` is present only when a figure rests on a single timing repeat; both exist
  only on a figure of a metric measured in seconds, since iteration counts do not depend on timing.
"""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl
import pytest
from tests.figure_support import GROUP_VARIANTS, VARIANT_BY_STEM, VARIANT_METRIC, figure_card

from neuralls.domain.benchmarking.paired import (
    REFERENCE_METRIC,
    speed_ratio_summary,
)
from neuralls.domain.benchmarking.profiles import performance_series
from neuralls.domain.benchmarking.uncertainty import (
    MIN_INTERVAL_MATRICES,
)
from neuralls.domain.solver.models.group_outcomes import RecipeProfileReport
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.reporting.metrics import METRICS, MetricId, Unit
from neuralls.domain.solver.reporting.observations import Outcome
from neuralls.domain.solver.reporting.summary import Population, summarize, timing_noise
from neuralls.domain.solver.reporting.timed_values import bootstrap_kind_of
from neuralls.platform.reporting.figure_card import (
    card_payload,
)
from neuralls.platform.reporting.figure_metadata import Statistic
from neuralls.platform.reporting.figure_planning import figure_plans
from neuralls.shared.digest import Json
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import PreconditionerName

type Payload = Mapping[str, Json]

FILE_KEY = "key"
_PROFILE_VARIANTS = list(VARIANT_BY_STEM.values())
_RECIPE_OF_STEM = {variant.stem: recipe for recipe, variant in GROUP_VARIANTS}
_ONLINE_STEMS = sorted(
    variant.stem for variant in _PROFILE_VARIANTS if variant.metric is MetricId.ONLINE_AMORTIZED_S
)
_MEAN_STEMS = sorted(
    variant.stem
    for variant in _PROFILE_VARIANTS
    if variant.statistic in {Statistic.MEAN_OVER_SYSTEMS, Statistic.MEAN_OVER_MATRICES}
)
_OWN_MEAN_STEMS = [
    stem for stem in _MEAN_STEMS if VARIANT_BY_STEM[stem].population is Population.OWN
]
_COMMON_MEAN_STEMS = [stem for stem in _MEAN_STEMS if stem not in _OWN_MEAN_STEMS]
_NO_INTERVAL_STEMS = sorted(
    set(VARIANT_BY_STEM)
    - {
        "speed_ratio_online_cdf",
        "speed_ratio_online_amortized_cdf",
        "convergence_factor",
        "breakeven_full",
        *_MEAN_STEMS,
    }
)

_TIME_UNITS = frozenset({Unit.SECONDS, Unit.SECONDS_PER_ITERATION})
_TIME_STEMS = sorted(
    variant.stem for variant in _PROFILE_VARIANTS if METRICS[variant.metric].unit in _TIME_UNITS
)


def _payloads(
    report: RecipeProfileReport, presentation: GroupPresentation, notation: NotationPolicy
) -> dict[str, Payload]:
    """The card payload of every figure planned for ``report``, by variant stem."""
    stems = {variant.figure_stem(FILE_KEY): variant.stem for variant in _PROFILE_VARIANTS}
    return {
        stems[plan.stem]: card_payload(figure_card(plan.stem, plan.title, plan.metadata, notation))
        for plan in figure_plans(report, presentation, FILE_KEY, {})
    }


@pytest.fixture(scope="module")
def payloads(
    profile_report: RecipeProfileReport,
    repeated_timing_presentation: GroupPresentation,
    notation: NotationPolicy,
) -> dict[str, Payload]:
    """The cards of a report whose systems were each timed three times."""
    return _payloads(profile_report, repeated_timing_presentation, notation)


@pytest.fixture(scope="module")
def single_repeat_payloads(
    profile_report: RecipeProfileReport,
    single_timing_presentation: GroupPresentation,
    notation: NotationPolicy,
) -> dict[str, Payload]:
    """The cards of a report whose systems were each timed once."""
    return _payloads(profile_report, single_timing_presentation, notation)


def _leaf_types(value: object) -> set[type]:
    """The types of the scalars nested anywhere in a card value."""
    match value:
        case Mapping():
            return set().union(*(_leaf_types(item) for item in value.values()))
        case list():
            return set().union(*(_leaf_types(item) for item in value))
        case scalar:
            return {type(scalar)}


def _table(payload: Payload, key: str) -> Mapping[str, object]:
    match payload.get(key):
        case dict() as table:
            return table
        case other:
            raise AssertionError(f"the card has no {key} table, it has {other!r}")


def test_a_card_records_the_failure_treatment_of_its_recipe(
    payloads: dict[str, Payload],
) -> None:
    assert {stem: payload["failure_treatment"] for stem, payload in payloads.items()} == {
        stem: recipe.failure_treatment.value for stem, recipe in _RECIPE_OF_STEM.items()
    }


def test_a_figure_whose_kind_draws_no_interval_says_so(payloads: dict[str, Payload]) -> None:
    assert {stem: _table(payloads[stem], "interval") for stem in _NO_INTERVAL_STEMS} == {
        stem: {"kind": "not_drawn_by_kind"} for stem in _NO_INTERVAL_STEMS
    }


def test_only_an_online_card_lists_the_planned_rhs_counts_per_matrix(
    profile_report: RecipeProfileReport, payloads: dict[str, Payload]
) -> None:
    per_matrix = profile_report.observations.unique(["dataset", "matrix_id"])["planned_rhs"]
    r_m = sorted(per_matrix.unique().to_list())

    assert {stem: payload.get("r_m") for stem, payload in payloads.items()} == {
        stem: r_m if stem in _ONLINE_STEMS else None for stem in VARIANT_BY_STEM
    }
    assert _leaf_types(r_m) == {int}


def test_a_card_records_no_timing_warning_when_systems_were_timed_repeatedly(
    payloads: dict[str, Payload],
) -> None:
    assert [stem for stem, payload in payloads.items() if "timing_warning" in payload] == []


def test_a_card_names_the_metric_it_summarizes(payloads: dict[str, Payload]) -> None:
    assert {stem: payloads[stem].get("metric") for stem in VARIANT_METRIC} == {
        stem: metric.value for stem, metric in VARIANT_METRIC.items()
    }


def test_the_cost_breakdown_card_names_its_statistic_table_and_failure_rule(
    payloads: dict[str, Payload],
) -> None:
    card = payloads["full_cost_breakdown"]

    assert (
        card["kind"],
        card["statistic"],
        card["failure_treatment"],
        card["table"],
        card["table_kind"],
    ) == (
        "full_cost_breakdown",
        "full_cost",
        "none",
        "full_cost_breakdown_key.parquet",
        "full_cost_breakdown",
    )


def test_the_speed_ratio_card_states_each_methods_interval_as_its_table_counts_it(
    profile_report: RecipeProfileReport, payloads: dict[str, Payload]
) -> None:
    summary = speed_ratio_summary(
        profile_report.observations, PreconditionerName("jacobi"), REFERENCE_METRIC
    )

    assert _method_matrices(payloads["speed_ratio_online_cdf"]) == _expected_matrices(
        summary, REFERENCE_METRIC
    )


def test_a_distribution_card_states_its_whiskers_are_no_confidence_interval(
    payloads: dict[str, Payload],
) -> None:
    stem = "iteration_distribution"
    definition = (
        "distribution of iterations to converge over systems, own population; box at "
        "q25, q50, q75 and whiskers from q05 to q95 of the systems, a distribution "
        "summary and not a confidence interval; points are per-matrix means"
    )

    assert (payloads[stem]["metric_definition"], _table(payloads[stem], "interval")) == (
        definition,
        {"kind": "not_drawn_by_kind"},
    )


def test_a_mean_card_states_each_methods_interval_as_its_table_counts_it(
    profile_report: RecipeProfileReport, payloads: dict[str, Payload]
) -> None:
    def expected(stem: str) -> dict[object, tuple[object, object]]:
        variant = VARIANT_BY_STEM[stem]
        summary = summarize(profile_report.observations, variant.metric, variant.population)
        return _expected_matrices(summary, variant.metric)

    assert {stem: _method_matrices(payloads[stem]) for stem in _MEAN_STEMS} == {
        stem: expected(stem) for stem in _MEAN_STEMS
    }


def test_a_mean_card_over_an_empty_common_population_states_too_few_matrices(
    payloads: dict[str, Payload],
) -> None:
    # ``broken`` defines nothing, so no system is common to every method and no whisker exists.
    assert {
        (entry["kind"], entry["matrices"], entry["minimum"])
        for stem in _COMMON_MEAN_STEMS
        for entry in _method_entries(payloads[stem])
    } == {("too_few_matrices", 0, MIN_INTERVAL_MATRICES)}


def test_a_card_counts_the_systems_of_each_method_by_outcome(
    profile_report: RecipeProfileReport, payloads: dict[str, Payload]
) -> None:
    observations = profile_report.observations
    expected = {
        method: {
            outcome.value: observations.filter(
                (pl.col("method") == method) & (pl.col("outcome") == outcome.value)
            ).height
            for outcome in Outcome
        }
        for method in sorted(observations["method"].unique())
    }

    counts = {stem: _table(payload, "outcome_counts") for stem, payload in payloads.items()}

    assert counts == dict.fromkeys(VARIANT_BY_STEM, expected)
    assert _leaf_types(counts) == {int}


def test_a_card_records_the_systems_a_performance_profile_left_out(
    profile_report: RecipeProfileReport, payloads: dict[str, Payload]
) -> None:
    def expected(payload: Payload) -> int:
        if payload["statistic"] != Statistic.PERFORMANCE_PROFILE.value:
            return 0
        metric = MetricId(str(payload["metric"]))
        return performance_series(profile_report.observations, metric).n_excluded_zero_best

    assert {stem: payload["excluded_zero_best"] for stem, payload in payloads.items()} == {
        stem: expected(payload) for stem, payload in payloads.items()
    }


def test_a_card_records_the_timing_spread_and_diverged_repeats_of_each_timed_method(
    profile_report: RecipeProfileReport, payloads: dict[str, Payload]
) -> None:
    expected = {
        row["method"]: {
            "median_spread": row["median_timing_spread"],
            "n_diverged": row["n_diverged"],
        }
        for row in timing_noise(profile_report.observations).iter_rows(named=True)
        if row["median_timing_spread"] is not None
    }

    spread = {stem: _table(payloads[stem], "timing_spread") for stem in _TIME_STEMS}

    assert spread == dict.fromkeys(_TIME_STEMS, expected)
    assert _leaf_types(spread) == {float, int}
    assert expected["amg"]["n_diverged"] == 2  # one shared setup of matrix 1, one solve


def test_only_a_timed_card_resting_on_a_single_timing_repeat_carries_timing_evidence(
    single_repeat_payloads: dict[str, Payload],
) -> None:
    assert {
        stem: ("timing_spread" in payload, isinstance(payload.get("timing_warning"), str))
        for stem, payload in single_repeat_payloads.items()
    } == {stem: (stem in _TIME_STEMS, stem in _TIME_STEMS) for stem in VARIANT_BY_STEM}


def _method_entries(payload: Payload) -> list[Mapping[str, object]]:
    interval = _table(payload, "interval")
    assert interval["kind"] == "per_method"
    match interval["methods"]:
        case list() as entries:
            return entries
        case other:
            raise AssertionError(f"interval methods is not an array of tables: {other!r}")


def _method_matrices(payload: Payload) -> dict[object, tuple[object, object]]:
    return {
        entry["method"]: (entry["kind"], entry["matrices"]) for entry in _method_entries(payload)
    }


def _expected_matrices(
    summary: pl.DataFrame, metric: MetricId
) -> dict[object, tuple[object, object]]:
    """Each method's interval kind and matrices as its row of the figure's table counts them."""
    return {
        method: (
            bootstrap_kind_of(metric).value
            if matrices >= MIN_INTERVAL_MATRICES
            else "too_few_matrices",
            matrices,
        )
        for method, matrices in summary.select("method", "n_matrices").iter_rows()
    }
