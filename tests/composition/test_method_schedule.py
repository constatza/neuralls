"""Method-major scheduling: one build per method and matrix, never across differing identities."""

from __future__ import annotations

from neuralls.composition.assignments.comparison_schedule import method_major_schedule
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.types import MatrixId
from tests.composition.workload_support import prepared_system_stub


def test_method_major_schedule_nests_matrix_and_rhs_in_plan_order() -> None:
    identity = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    jacobi = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    pending = [
        prepared_system_stub("ds", 1, "m1-r0"),
        prepared_system_stub("ds", 1, "m1-r1"),
        prepared_system_stub("ds", 2, "m2-r0"),
        prepared_system_stub("ds", 2, "m2-r1"),
    ]
    for system in pending:
        system.specs = [identity, jacobi]

    schedule = method_major_schedule(pending)
    trace = [
        (method.name, matrix_id, tuple(system.entry.id for system in systems))
        for method, matrices in schedule
        for (_, matrix_id), systems in matrices
    ]

    assert trace == [
        ("identity", MatrixId(1), ("m1-r0", "m1-r1")),
        ("identity", MatrixId(2), ("m2-r0", "m2-r1")),
        ("jacobi", MatrixId(1), ("m1-r0", "m1-r1")),
        ("jacobi", MatrixId(2), ("m2-r0", "m2-r1")),
    ]
