"""Explicit references never come from observed outcomes."""

from __future__ import annotations

import pytest

from neuralls.domain.benchmarking.paired import (
    REFERENCE_METRIC,
    reference_among_methods,
    speed_ratio_summary,
)
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceNotRun,
    ReferenceRunFailed,
    ReferenceSelection,
    ReferenceSetting,
    ReferenceUnavailable,
    resolve_reference_selection,
)
from neuralls.shared.types import PreconditionerName, RunId
from tests.observation_support import solved_row, synthetic_observations, unconverged_row

AMG = PreconditionerName("amg")
JACOBI = PreconditionerName("jacobi")


def test_configured_reference_preserves_asymmetric_success_counts() -> None:
    observations = synthetic_observations(
        [
            unconverged_row(AMG, "s0", 1),
            solved_row(AMG, "s1", 1, 4.0),
            solved_row(AMG, "s2", 1, 4.0),
            solved_row(JACOBI, "s0", 1, 2.0),
            solved_row(JACOBI, "s1", 1, 2.0),
            unconverged_row(JACOBI, "s2", 1),
        ]
    )

    row = speed_ratio_summary(observations, AMG, REFERENCE_METRIC, seed=11).row(0, named=True)

    assert row["method"] == JACOBI
    assert row["n_reference_only"] == 1
    assert row["n_method_only"] == 1
    assert row["n_systems_both_solved"] == 1
    assert row["median_ratio"] == 2.0


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        pytest.param(ConfiguredReference(AMG), AMG, id="configured-and-present"),
        pytest.param(
            ConfiguredReference(PreconditionerName("elsewhere")),
            None,
            id="configured-but-not-in-the-group",
        ),
        pytest.param(NoReferenceConfigured(), None, id="none-configured"),
        pytest.param(ReferenceUnavailable(AMG, ReferenceNotRun()), None, id="unavailable"),
    ],
)
def test_reference_among_methods_is_the_configured_reference_when_it_is_in_the_group(
    selection: ReferenceSelection, expected: PreconditionerName | None
) -> None:
    observations = synthetic_observations(
        [solved_row(AMG, "s0", 1, 4.0), solved_row(JACOBI, "s0", 1, 2.0)]
    )

    assert reference_among_methods(observations, selection) == expected


FAILED_RUN = RunId("run-amg")


@pytest.mark.parametrize(
    ("setting", "compared", "unfinished", "expected"),
    [
        pytest.param(NoReferenceConfigured(), (JACOBI,), {}, NoReferenceConfigured(), id="none"),
        pytest.param(
            ConfiguredReference(AMG), (AMG, JACOBI), {}, ConfiguredReference(AMG), id="planned"
        ),
        pytest.param(
            ConfiguredReference(AMG),
            (JACOBI,),
            {AMG: FAILED_RUN},
            ReferenceUnavailable(AMG, ReferenceRunFailed(FAILED_RUN)),
            id="run-failed",
        ),
        pytest.param(
            ConfiguredReference(AMG),
            (JACOBI,),
            {},
            ReferenceUnavailable(AMG, ReferenceNotRun()),
            id="not-planned",
        ),
    ],
)
def test_a_system_reference_is_configured_only_where_a_finished_run_planned_it(
    setting: ReferenceSetting,
    compared: tuple[PreconditionerName, ...],
    unfinished: dict[PreconditionerName, RunId],
    expected: ReferenceSelection,
) -> None:
    assert resolve_reference_selection(setting, compared, unfinished) == expected
