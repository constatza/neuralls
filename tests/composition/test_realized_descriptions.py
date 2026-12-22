"""Realized facts come from the built hierarchy, and an unknown class fails instead of going blank."""

from __future__ import annotations

import inspect
from types import ModuleType

import pytest
import torch
from torchalg.preconditioners.base import Preconditioner, PreconditionerNotReadyError
from torchalg.preconditioners.implementations import (
    Identity,
    JacobiPreconditioner,
    ScheduledPreconditioner,
)
from torchalg.preconditioners.implementations.amg import (
    AdaptiveSAPreconditioner,
    AggregationCoarsening,
    AMGPreconditioner,
    BootstrapAMGPreconditioner,
    JacobiSmoother,
    VCycle,
)
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy
from torchalg.sparse.preconditioners.amg.coarsening import (
    AggregationCoarsening as SparseAggregationCoarsening,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg as sparse_vcycle_amg
from torchalg.utils.spans import CoarseBasis

from neuralls.composition.preconditioners import builders, coarsening
from neuralls.composition.preconditioners.descriptions import (
    UnsupportedRealizedPreconditionerError,
    _coarsening_facts,
    describe_realized_preconditioner,
)
from neuralls.composition.preconditioners.pod_fit import compute_pod_basis
from neuralls.shared.scientific_description.catalog import COARSE_DIMENSION, REALIZED_LEVELS
from tests.solver_support import tridiagonal_spd


def test_describing_an_unbuilt_preconditioner_fails_loudly(tridiagonal: torch.Tensor) -> None:
    cycle = VCycle(smoother=JacobiSmoother(omega=0.67), n_pre=1, n_post=1)
    unbuilt = AMGPreconditioner(
        coarsening=AggregationCoarsening(omega=0.67), cycle=cycle, n_levels=2
    )

    with pytest.raises(PreconditionerNotReadyError):
        describe_realized_preconditioner(unbuilt)


class _UnknownPreconditioner(Preconditioner):
    @property
    def is_ready(self) -> bool:
        return True

    def setup(self, matrix: torch.Tensor, context: object = None) -> _UnknownPreconditioner:
        return self

    def apply(self, residual: torch.Tensor, context: object = None) -> torch.Tensor:
        return residual


def test_an_unknown_preconditioner_class_fails_instead_of_describing_nothing() -> None:
    with pytest.raises(UnsupportedRealizedPreconditionerError) as error:
        describe_realized_preconditioner(_UnknownPreconditioner())
    assert error.value.kind is _UnknownPreconditioner


def _classes_defined_outside_neuralls(*modules: ModuleType) -> set[type]:
    return {
        member
        for module in modules
        for _, member in inspect.getmembers(module, inspect.isclass)
        if not member.__module__.startswith("neuralls.")
        and not member.__module__.startswith("torch.")
    }


def test_every_preconditioner_class_the_builders_construct_is_registered() -> None:
    default = describe_realized_preconditioner.registry[object]
    built = {
        cls
        for cls in _classes_defined_outside_neuralls(builders)
        if issubclass(cls, Preconditioner) and cls is not Preconditioner
    }
    built |= {
        cls
        for _, cls in inspect.getmembers(builders, inspect.isclass)
        if cls.__module__.startswith("neuralls.") and issubclass(cls, Preconditioner)
    }

    assert built, "the builders module should import the torchalg preconditioners it builds"
    unregistered = {
        cls.__name__ for cls in built if describe_realized_preconditioner.dispatch(cls) is default
    }
    assert unregistered == set()


def test_every_coarsening_class_the_repo_builds_is_registered() -> None:
    default = _coarsening_facts.registry[object]
    named = {
        cls
        for cls in _classes_defined_outside_neuralls(builders, coarsening)
        if cls.__name__.endswith(("Coarsening", "CoarseningStrategy"))
    }
    named.add(SparseAggregationCoarsening)

    assert len(named) >= 5
    unregistered = {cls.__name__ for cls in named if _coarsening_facts.dispatch(cls) is default}
    assert unregistered == set()


@pytest.fixture
def aggregation_amg(tridiagonal: torch.Tensor) -> AMGPreconditioner:
    cycle = VCycle(smoother=JacobiSmoother(omega=0.67), n_pre=2, n_post=2)
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(omega=0.67), cycle=cycle, n_levels=2
    ).setup(tridiagonal)


@pytest.fixture
def pod_amg(tridiagonal: torch.Tensor) -> AMGPreconditioner:
    generator = torch.Generator().manual_seed(0)
    ensemble = torch.randn(2, tridiagonal.shape[0], generator=generator, dtype=torch.float64)
    coeffs = torch.randn(6, 2, generator=generator, dtype=torch.float64)
    coarsening = PODCoarseningStrategy(CoarseBasis(compute_pod_basis(coeffs @ ensemble, 2)))
    cycle = VCycle(smoother=JacobiSmoother(omega=0.67), n_pre=2, n_post=2)
    return AMGPreconditioner(coarsening=coarsening, cycle=cycle, n_levels=2)


def test_each_built_preconditioner_reports_the_facts_its_setup_realized(
    tridiagonal: torch.Tensor, aggregation_amg: AMGPreconditioner, pod_amg: AMGPreconditioner
) -> None:
    """POD's configured rank is its coarse dimension, so its setup realizes nothing new."""
    built: dict[str, Preconditioner] = {
        "identity": Identity(),
        "jacobi": JacobiPreconditioner().setup(tridiagonal),
        "pod": pod_amg,
        "aggregation": aggregation_amg,
        "scheduled-aggregation": ScheduledPreconditioner(aggregation_amg, start_iter=1),
        "sparse-aggregation": sparse_vcycle_amg(theta=0.25, n_levels=2).setup(
            tridiagonal.to_sparse_csr()
        ),
        "adaptive-sa": AdaptiveSAPreconditioner(max_levels=2, max_coarse=1, theta=0.0).setup(
            tridiagonal
        ),
        "bootstrap": BootstrapAMGPreconditioner(max_coarse=5, seed=0).setup(tridiagonal_spd(20)),
    }
    coarse = int(aggregation_amg.coarsening.build_transfer(tridiagonal)[0].shape[0])

    assert {
        name: {fact.key: fact.value for fact in describe_realized_preconditioner(precond)}
        for name, precond in built.items()
    } == {
        "identity": {},
        "jacobi": {},
        "pod": {},
        "aggregation": {COARSE_DIMENSION: coarse},
        "scheduled-aggregation": {COARSE_DIMENSION: coarse},
        "sparse-aggregation": {COARSE_DIMENSION: coarse},
        "adaptive-sa": {REALIZED_LEVELS: 2, COARSE_DIMENSION: 2},
        "bootstrap": {REALIZED_LEVELS: 5, COARSE_DIMENSION: 2},
    }
