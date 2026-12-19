"""The metric catalog states, for every metric, its column, unit, label and failure rule."""

from __future__ import annotations

from neuralls.domain.solver.reporting.metrics import METRICS, MetricId
from neuralls.domain.solver.reporting.observations import OBSERVATION_SCHEMA


def test_every_metric_id_has_one_spec_that_names_it() -> None:
    assert set(METRICS) == set(MetricId)
    assert all(spec.id == metric for metric, spec in METRICS.items())


def test_every_metric_reads_a_column_of_the_observation_view() -> None:
    assert all(spec.column in OBSERVATION_SCHEMA for spec in METRICS.values())


def test_labels_and_formulas_are_distinct() -> None:
    labels = [spec.label for spec in METRICS.values()]
    formulas = [spec.formula for spec in METRICS.values()]

    assert len(set(labels)) == len(labels)
    assert len(set(formulas)) == len(formulas)
