"""Pure builders for method-major workloads shared by composition tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

from neuralls.composition.assignments.comparison_prepared import (
    PreparedComparisonBatch,
    PreparedComparisonExecution,
)
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.composition.comparison.models import MatrixWorkload, MatrixWorkloadMember
from neuralls.domain.identity import StageIdentity
from neuralls.domain.presentation.methods import (
    PreparedMethodPresentation,
    StandaloneMethodPresentation,
)
from neuralls.domain.solver.models import SystemTag
from neuralls.domain.solver.models.config import SolverParams
from neuralls.shared.digest import canonical_digest
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName, SystemId
from tests.recipe_support import GAUSSIAN
from tests.solver_support import SINGLE_TIMED_RUN

DATASET = DatasetId("ds")
"""The matrix dataset every built bundle belongs to."""
MATRIX_PATH = Path("workspace/not-a-dataset")
"""A path no test reads: extra inputs are only loaded for neural methods."""
DIAGONAL = (2.0, 3.0)
"""Diagonal of the matrix of matrix 1; matrix ``k`` is ``k`` times it."""


def matrix_bundle(matrix_id: int, *, n_rhs: int = 1) -> MatrixWorkload:
    """Build one diagonal-matrix bundle.

    Args:
        matrix_id: Matrix identity; also scales the diagonal.
        n_rhs: Number of sibling right-hand sides on the matrix.

    Returns:
        A workload whose members are ordered by RHS ordinal.
    """
    members = tuple(
        MatrixWorkloadMember(
            tag=SystemTag(
                DATASET,
                GAUSSIAN,
                MatrixId(matrix_id),
                ordinal,
                SystemId(f"ds-{matrix_id}-{ordinal}"),
            ),
            rhs=np.array([1.0, float(ordinal + 1)]),
        )
        for ordinal in range(n_rhs)
    )
    return MatrixWorkload(
        dataset=DATASET,
        matrix_id=MatrixId(matrix_id),
        matrix=torch.diag(torch.tensor(DIAGONAL, dtype=torch.float64)) * matrix_id,
        matrix_path=MATRIX_PATH,
        matrix_index=matrix_id,
        members=members,
    )


def prepared_system_stub(dataset: str, matrix: int, entry_id: str = "system") -> MagicMock:
    system = MagicMock(spec=PreparedComparisonExecution)
    system.entry = MagicMock()
    system.planned = MagicMock()
    system.entry.matrix_dataset = dataset
    system.entry.id = entry_id
    system.planned.matrix.matrix_id = MatrixId(matrix)
    system.__dict__["resolved"] = MagicMock()
    system.resolved.checkpoint_digests = {}
    system.origins_by_method = {"identity": NoFitData(), "jacobi": NoFitData()}
    system.__dict__["cfg"] = MagicMock()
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
    system.__dict__["settings"] = MagicMock()
    system.cfg.notation_policy = NotationPolicy.default()
    system.__dict__["presentation"] = MagicMock()
    system.presentation.method.side_effect = lambda name: PreparedMethodPresentation(
        PreconditionerName(name),
        StandaloneMethodPresentation(ScientificDescription("Jacobi")),
        (),
    )
    system.__dict__["identity"] = StageIdentity.build(
        "comparison", {"entry": canonical_digest(entry_id)}
    )
    return system


def prepared_batch_of(systems: list[MagicMock]) -> PreparedComparisonBatch:
    """Wrap fake prepared executions in the batch type execution requires."""
    return PreparedComparisonBatch(
        items=tuple(systems),
        planned=tuple(system.planned for system in systems),
        split_records=(),
        generation_timings={},
    )
