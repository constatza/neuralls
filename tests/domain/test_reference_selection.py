"""Explicit references never come from observed outcomes."""

from __future__ import annotations

from neuralls.domain.benchmarking.paired import (
    REFERENCE_METRIC,
    reference_among_methods,
    speed_ratio_summary,
)
from neuralls.domain.benchmarking.selection import (
    ConfiguredReference,
    NoReferenceConfigured,
    ReferenceFailed,
    ReferenceNotRun,
    ReferenceSelection,
    ReferenceSetting,
    ReferenceUnavailable,
    resolve_reference_selection,
)
from neuralls.shared.types import PreconditionerName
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


def test_reference_among_methods_is_the_configured_reference_when_it_is_in_the_group() -> None:
    observations = synthetic_observations(
        [solved_row(AMG, "s0", 1, 4.0), solved_row(JACOBI, "s0", 1, 2.0)]
    )
    selections: tuple[ReferenceSelection, ...] = (
        ConfiguredReference(AMG),
        ConfiguredReference(PreconditionerName("elsewhere")),
        NoReferenceConfigured(),
        ReferenceUnavailable(AMG, ReferenceNotRun()),
    )

    assert [reference_among_methods(observations, s) for s in selections] == [
        AMG,
        None,
        None,
        None,
    ]


def test_a_system_reference_is_configured_only_where_a_completed_result_planned_it() -> None:
    failed = ReferenceFailed("RuntimeError", "setup diverged")
    cases: tuple[
        tuple[
            ReferenceSetting,
            tuple[PreconditionerName, ...],
            dict[PreconditionerName, ReferenceFailed],
        ],
        ...,
    ] = (
        (NoReferenceConfigured(), (JACOBI,), {}),
        (ConfiguredReference(AMG), (AMG, JACOBI), {}),
        (ConfiguredReference(AMG), (JACOBI,), {AMG: failed}),
        (ConfiguredReference(AMG), (JACOBI,), {}),
    )

    assert [resolve_reference_selection(*case) for case in cases] == [
        NoReferenceConfigured(),
        ConfiguredReference(AMG),
        ReferenceUnavailable(AMG, failed),
        ReferenceUnavailable(AMG, ReferenceNotRun()),
    ]
