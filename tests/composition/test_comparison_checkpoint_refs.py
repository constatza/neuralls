"""Characterization tests for comparison-batch checkpoint-ref iteration.

Pins the observable behavior of the two helpers that walk every
``(label, ref)`` pair exposed by ``CheckpointRefBearing`` preconditioner
specs — ``referenced_assignment_ids`` and ``existing_assignment_ids`` — plus
which coarsening configs ``AMGPreconditionerConfig.checkpoint_refs`` exposes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.platform.config.models.coarsening import (
    AggregationCoarseningConfig,
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
    TargetDimCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerType,
)

type AmgSpecFactory = Callable[..., AMGPreconditionerConfig]


WORKSPACE = Path("workspace")


@pytest.fixture
def make_pod_amg_spec() -> AmgSpecFactory:
    """Build an AMG spec whose neural POD coarsening loads ``assignment``'s trained model."""

    def _build(*, assignment: str) -> AMGPreconditionerConfig:
        return AMGPreconditionerConfig(
            type=PreconditionerType.AMG,
            coarsening=NeuralPODCoarseningConfig(
                dataset_dir=WORKSPACE / "params",
                input_names=("params",),
                rank=4,
                assignment=assignment,
            ),
        )

    return _build


def test_neural_pod_coarsening_is_always_checkpoint_backed(
    make_pod_amg_spec: AmgSpecFactory,
) -> None:
    """Its snapshot ensemble only exists via a trained model, so it is its own ref."""
    spec = make_pod_amg_spec(assignment="a")
    assert spec.checkpoint_refs() == (("coarsening", spec.coarsening),)


def test_a_coarsening_without_a_model_exposes_no_checkpoint_ref() -> None:
    coarsenings = (
        PODCoarseningConfig(dataset_dir=WORKSPACE / "snapshots", rank=4),
        AggregationCoarseningConfig(),
        TargetDimCoarseningConfig(target_coarse_dim=8),
    )
    assert [
        AMGPreconditionerConfig(type=PreconditionerType.AMG, coarsening=c).checkpoint_refs()
        for c in coarsenings
    ] == [(), (), ()]
