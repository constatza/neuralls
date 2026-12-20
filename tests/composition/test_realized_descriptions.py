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

from neuralls.composition.comparison._preconditioner_setup import setup_fingerprint
from neuralls.composition.preconditioners import builders, coarsening
from neuralls.composition.preconditioners.descriptions import (
    UnsupportedRealizedPreconditionerError,
    _coarsening_facts,
    describe_realized_preconditioner,
)
from neuralls.composition.preconditioners.pod_fit import compute_pod_basis
from neuralls.shared.scientific_description.catalog import COARSE_DIMENSION, REALIZED_LEVELS
from neuralls.shared.types import PreconditionerName
from tests.composition.workload_support import matrix_bundle
from tests.solver_support import tridiagonal_spd


@pytest.fixture
def built_aggregation_amg(tridiagonal: torch.Tensor) -> AMGPreconditioner:
    cycle = VCycle(smoother=JacobiSmoother(omega=0.67), n_pre=1, n_post=1)
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(omega=0.67), cycle=cycle, n_levels=2
    ).setup(tridiagonal)


def test_capturing_aggregation_facts_does_not_build_the_transfer_again(
    built_aggregation_amg: AMGPreconditioner, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = int(
        AggregationCoarsening(omega=0.67).build_transfer(built_aggregation_amg.matrix)[0].shape[0]
    )
    calls: list[torch.Tensor] = []

    def spy(self: AggregationCoarsening, matrix: torch.Tensor) -> object:
        calls.append(matrix)
        raise AssertionError("realized capture must read the built hierarchy")

    monkeypatch.setattr(AggregationCoarsening, "build_transfer", spy)

    facts = describe_realized_preconditioner(built_aggregation_amg)

    assert calls == []
    assert [(fact.key, fact.value) for fact in facts] == [(COARSE_DIMENSION, expected)]


def test_sparse_aggregation_amg_reports_its_coarse_dimension(tridiagonal: torch.Tensor) -> None:
    built = sparse_vcycle_amg(theta=0.25, n_levels=2).setup(tridiagonal.to_sparse_csr())

    facts = describe_realized_preconditioner(built)

    assert [fact.key for fact in facts] == [COARSE_DIMENSION]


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


class _UnknownCoarsening:
    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, object]:
        return A, object()


def test_an_unknown_preconditioner_class_fails_instead_of_describing_nothing() -> None:
    with pytest.raises(UnsupportedRealizedPreconditionerError) as error:
        describe_realized_preconditioner(_UnknownPreconditioner())
    assert error.value.kind is _UnknownPreconditioner


def test_an_unknown_coarsening_class_fails_instead_of_describing_nothing(
    built_aggregation_amg: AMGPreconditioner,
) -> None:
    with pytest.raises(UnsupportedRealizedPreconditionerError) as error:
        _coarsening_facts(_UnknownCoarsening(), built_aggregation_amg)  # type: ignore[arg-type]
    assert error.value.kind is _UnknownCoarsening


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
def identity() -> Identity:
    return Identity()


@pytest.fixture
def jacobi(tridiagonal: torch.Tensor) -> JacobiPreconditioner:
    return JacobiPreconditioner().setup(tridiagonal)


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


def test_realized_pod_adds_no_fact_to_its_configured_rank(
    pod_amg: AMGPreconditioner,
) -> None:
    """The configured rank is the coarse dimension, so setup realizes nothing new."""
    assert describe_realized_preconditioner(pod_amg) == ()


def test_realized_hierarchy_of_adaptive_sa_reports_levels_and_coarsest_size(
    tridiagonal: torch.Tensor,
) -> None:
    precond = AdaptiveSAPreconditioner(max_levels=2, max_coarse=1, theta=0.0).setup(tridiagonal)
    facts = {fact.key: fact.value for fact in describe_realized_preconditioner(precond)}
    assert facts[REALIZED_LEVELS] == len(precond.result.matrices)
    assert facts[COARSE_DIMENSION] == int(precond.result.matrices[-1].shape[0])


def test_parameterless_and_scheduled_preconditioners_unwrap_correctly(
    tridiagonal: torch.Tensor, aggregation_amg: AMGPreconditioner
) -> None:
    assert describe_realized_preconditioner(Identity()) == ()
    assert describe_realized_preconditioner(JacobiPreconditioner().setup(tridiagonal)) == ()
    scheduled: Preconditioner = ScheduledPreconditioner(aggregation_amg, start_iter=1)
    assert describe_realized_preconditioner(scheduled) == describe_realized_preconditioner(
        aggregation_amg
    )


@pytest.mark.parametrize(
    ("built", "checked"),
    [("identity", False), ("jacobi", False), ("pod_amg", False), ("aggregation_amg", True)],
)
def test_only_a_setup_with_realized_facts_gets_a_fingerprint(
    request: pytest.FixtureRequest, built: str, checked: bool
) -> None:
    """With no realized facts a repeat could differ in, the repeats are left unchecked."""
    preconditioner: Preconditioner = request.getfixturevalue(built)

    fingerprint = setup_fingerprint(preconditioner, PreconditionerName(built), matrix_bundle(1))

    assert (fingerprint is not None) is checked


def test_realized_bootstrap_matches_its_hierarchy() -> None:
    matrix = tridiagonal_spd(20)
    precond = BootstrapAMGPreconditioner(max_coarse=5, seed=0).setup(matrix)
    facts = {fact.key: fact.value for fact in describe_realized_preconditioner(precond)}
    assert facts[REALIZED_LEVELS] == len(precond.result.matrices)
