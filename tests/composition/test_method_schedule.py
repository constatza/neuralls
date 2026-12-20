"""Method-major scheduling: one build per method and matrix, never across differing identities."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.assignments.comparison_schedule import method_major_schedule
from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    TrainingDataUnavailable,
)
from neuralls.domain.solver.models.config import SolverParams
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling
from neuralls.shared.types import MatrixId
from tests.composition.workload_support import prepared_system_stub
from tests.solver_support import SINGLE_TIMED_RUN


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
        system.resolved.specs = [identity, jacobi]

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


def test_method_schedule_does_not_share_same_name_with_different_identity() -> None:
    first = prepared_system_stub("a", 0, "a-0")
    second = prepared_system_stub("b", 0, "b-0")
    first.resolved.specs = [StandardPreconditionerConfig(type=PreconditionerType.JACOBI)]
    second.resolved.specs = [
        StandardPreconditionerConfig(type=PreconditionerType.JACOBI, start_iter=5)
    ]

    with pytest.raises(ValueError):
        method_major_schedule((first, second))


def test_method_schedule_ignores_checkpoint_lease_paths_but_checks_training_runs() -> None:
    first = prepared_system_stub("ds", 0, "r0")
    second = prepared_system_stub("ds", 0, "r1")
    at_a = NeuralPreconditionerConfig(
        assignment="pod-run",
        resolved_checkpoint_path=Path("tmp/a/model.ckpt"),
        resolved_run_id="run-one",
    )
    at_b = NeuralPreconditionerConfig(
        assignment="pod-run",
        resolved_checkpoint_path=Path("tmp/b/model.ckpt"),
        resolved_run_id="run-one",
    )
    for system, config in ((first, at_a), (second, at_b)):
        system.resolved.specs = [config]
        system.resolved.checkpoint_digests = {"0:ckpt0": "sha256:same"}
        system.origins_by_method = {
            config.name: CheckpointBased(
                (config,), TrainingDataUnavailable("training run has no dataset identity")
            )
        }

    assert len(method_major_schedule((first, second))) == 1

    other_run = at_b.model_copy(update={"resolved_run_id": "run-two"})
    second.resolved.specs = [other_run]
    second.origins_by_method = {
        other_run.name: CheckpointBased(
            (other_run,), TrainingDataUnavailable("training run has no dataset identity")
        )
    }
    with pytest.raises(ValueError, match="different data origins"):
        method_major_schedule((first, second))


def test_method_schedule_rejects_mixed_matrix_and_solver_semantics() -> None:
    first = prepared_system_stub("ds", 0, "r0")
    second = prepared_system_stub("ds", 0, "r1")
    config = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    for system in (first, second):
        system.resolved.specs = [config]
        system.cfg.general.params = SolverParams(
            rtol=1e-6,
            atol=1e-10,
            max_iterations=20,
            stopping_criterion="residual_norm",
            m_max=5,
            timing=SINGLE_TIMED_RUN,
        )
        system.cfg.general.data.system_scaling = GershgorinScaling()
        system.cfg.general.data.rhs_scaling = RhsScaling.NONE
    second.cfg.general.data.rhs_scaling = RhsScaling.UNIT

    with pytest.raises(ValueError):
        method_major_schedule((first, second))


def test_method_schedule_rejects_different_method_membership_on_siblings() -> None:
    first = prepared_system_stub("ds", 0, "r0")
    second = prepared_system_stub("ds", 0, "r1")
    identity = StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)
    jacobi = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
    first.resolved.specs = [identity, jacobi]
    second.resolved.specs = [identity]

    with pytest.raises(ValueError):
        method_major_schedule((first, second))
