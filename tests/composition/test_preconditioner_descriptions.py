"""Complete scientific descriptions of every preconditioner config and built object."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
import torch
from pydantic import BaseModel
from torchalg.preconditioners.base import Preconditioner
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
from torchalg.utils.spans import CoarseBasis

from neuralls.composition.comparison._preconditioner_setup import setup_fingerprint
from neuralls.composition.preconditioners.descriptions import (
    MissingArchitectureNameError,
    describe_configured_preconditioner,
    describe_realized_preconditioner,
)
from neuralls.composition.preconditioners.pod_fit import compute_pod_basis
from neuralls.platform.config.models.coarsening import (
    AggregationCoarseningConfig,
    CoarseningConfig,
    LocalPODSACoarseningConfig,
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
    TargetDimCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AdaptiveSAPreconditionerConfig,
    AMGPreconditionerConfig,
    BootstrapAMGPreconditionerConfig,
    ConcretePreconditionerConfig,
    IC0PreconditionerConfig,
    NeuralAMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    NeuralTransferConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.fact_binding import Fact, unbound_fields
from neuralls.shared.scientific_description.catalog import (
    COARSE_DIMENSION,
    REALIZED_LEVELS,
)
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import (
    NotationPolicy,
    RenderProfile,
    RenderTarget,
)
from neuralls.shared.scientific_description.render import render
from neuralls.shared.types import PreconditionerName
from tests.composition.workload_support import matrix_bundle

PLAIN = NotationPolicy.default(RenderTarget.PLAIN)
PROFILE = RenderProfile(name="description", include_context=True)


def _plain(description: ScientificDescription) -> str:
    return render(description, PROFILE, PLAIN).text


POD_DATASET_DIR = Path("pod-fit-dataset")
"""A stand-in fit-dataset directory: the config validator does not require it to exist."""

# --- exact labels pinned by the display contract ----------------------------------


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(
            AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.05)),
            "AMG (L=2, θ=0.05)",
            id="amg-lists-every-algorithmic-parameter",
        ),
        pytest.param(
            AdaptiveSAPreconditionerConfig(theta=0.05),
            "aSA (L=2, m=3, θ=0.05, s=0)",
            id="asa-candidates-levels-coarse-limit",
        ),
        pytest.param(
            BootstrapAMGPreconditionerConfig(n_levels=10, theta_ad=0.5),
            "BAMG (L=10, s=0)",
            id="bamg-numerical-and-categorical-controls",
        ),
        pytest.param(
            AMGPreconditionerConfig(
                coarsening=PODCoarseningConfig(dataset_dir=POD_DATASET_DIR, rank=10)
            ),
            "POD (c=10)",
            id="pod-rank-without-dataset",
        ),
        pytest.param(
            AdaptiveSAPreconditionerConfig(theta=0.05, n_pre=2, n_post=2),
            "aSA (L=2, m=3, θ=0.05, s=0, ν₁=2, ν₂=2)",
            id="asa-smoothing-sweeps-shown-away-from-v11",
        ),
        pytest.param(
            AMGPreconditionerConfig(
                n_levels=3,
                coarsening=LocalPODSACoarseningConfig(
                    dataset_dir=POD_DATASET_DIR, ritz_per_member=2, eta=0.3, theta=0.08
                ),
            ),
            "POD-SA (L=3, r=2, η=0.3, θ=0.08, s=0)",
            id="local-pod-sa-is-not-named-pod",
        ),
        pytest.param(
            AMGPreconditionerConfig(
                n_levels=3,
                coarsening=LocalPODSACoarseningConfig(
                    dataset_dir=POD_DATASET_DIR,
                    ritz_per_member=2,
                    eta=0.3,
                    theta=0.08,
                    snapshots_per_member=32,
                    cg_steps=5,
                ),
            ),
            "POD-SA (L=3, r=2, η=0.3, θ=0.08, Nₛ=32, k=5, s=0)",
            id="local-pod-sa-snapshot-controls-shown-when-non-default",
        ),
        pytest.param(
            StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
            "Identity",
            id="identity-invents-no-parameters",
        ),
        pytest.param(
            StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
            "Jacobi",
            id="jacobi-invents-no-parameters",
        ),
        pytest.param(IC0PreconditionerConfig(), "IC0", id="ic0-bare"),
        pytest.param(
            AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()),
            "AMG (L=2, θ=0.25)",
            id="scheduling-controls-hidden-at-default",
        ),
        pytest.param(
            AMGPreconditionerConfig(
                coarsening=AggregationCoarseningConfig(),
                start_iter=5,
                limit_iters=20,
                fallback=PreconditionerType.JACOBI,
            ),
            "AMG (L=2, θ=0.25, k₀=5, kₘₐₓ=20, fb=Jacobi)",
            id="scheduling-controls-shown-when-non-default",
        ),
        pytest.param(
            AMGPreconditionerConfig(
                coarsening=PODCoarseningConfig(
                    dataset_dir=POD_DATASET_DIR,
                    rank=50,
                    n_snapshots=200,
                )
            ),
            "POD (c=50, Nₛ=200)",
            id="pod-rank-and-snapshots",
        ),
        pytest.param(
            AMGPreconditionerConfig(coarsening=TargetDimCoarseningConfig(target_coarse_dim=12)),
            "AMG (L=2, cₜ=12)",
            id="target-dimension-coarsening",
        ),
        pytest.param(
            NeuralPreconditionerConfig(architecture="Graph Net", assignment="job-1"),
            "Neural (arch=Graph Net)",
            id="neural-architecture-name-never-a-class-name",
        ),
        pytest.param(
            AMGPreconditionerConfig(
                coarsening=NeuralPODCoarseningConfig(
                    dataset_dir=POD_DATASET_DIR, rank=6, input_names=("x",)
                )
            ),
            "POD (c=6)",
            id="neural-pod-coarsening",
        ),
        pytest.param(
            NeuralAMGPreconditionerConfig(
                aggregation_omega=0.7, prolongation=NeuralTransferConfig(assignment="p")
            ),
            "Neural (L=2, ω=0.7)",
            id="neural-amg",
        ),
    ],
)
def test_configured_preconditioner_renders_its_exact_label(
    config: ConcretePreconditionerConfig, expected: str
) -> None:
    assert _plain(describe_configured_preconditioner(config)) == expected


# --- explicit-default equals omitted-default; any difference is visible ------------


def test_explicit_default_equals_omitted_default() -> None:
    omitted = AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig())
    explicit = AMGPreconditionerConfig(
        n_levels=2,
        pre_smoothing_steps=2,
        post_smoothing_steps=2,
        coarsening=AggregationCoarseningConfig(theta=0.25),
    )
    assert describe_configured_preconditioner(omitted) == describe_configured_preconditioner(
        explicit
    )


@pytest.mark.parametrize(
    ("variant", "base"),
    [
        (AdaptiveSAPreconditionerConfig(num_candidates=7), AdaptiveSAPreconditionerConfig()),
        (AdaptiveSAPreconditionerConfig(n_levels=3), AdaptiveSAPreconditionerConfig()),
        (AdaptiveSAPreconditionerConfig(candidate_iters=9), AdaptiveSAPreconditionerConfig()),
        (AdaptiveSAPreconditionerConfig(max_coarse=20), AdaptiveSAPreconditionerConfig()),
        (AdaptiveSAPreconditionerConfig(seed=4), AdaptiveSAPreconditionerConfig()),
        (BootstrapAMGPreconditionerConfig(k_r=9), BootstrapAMGPreconditionerConfig()),
        (BootstrapAMGPreconditionerConfig(use_lsr=False), BootstrapAMGPreconditionerConfig()),
        (BootstrapAMGPreconditionerConfig(caliber=5), BootstrapAMGPreconditionerConfig()),
        (BootstrapAMGPreconditionerConfig(seed=2), BootstrapAMGPreconditionerConfig()),
    ],
)
def test_any_algorithmic_change_changes_the_description(
    variant: ConcretePreconditionerConfig, base: ConcretePreconditionerConfig
) -> None:
    assert describe_configured_preconditioner(variant) != describe_configured_preconditioner(base)


def test_neural_without_an_architecture_name_fails_instead_of_guessing() -> None:
    with pytest.raises(MissingArchitectureNameError):
        describe_configured_preconditioner(NeuralPreconditionerConfig())


def test_neural_architecture_must_be_a_plain_name() -> None:
    with pytest.raises(ValueError):
        describe_configured_preconditioner(NeuralPreconditionerConfig(architecture="graph_net"))


# --- every config field is bound ----------------------------------------------------


def _config_models() -> list[type[BaseModel]]:
    """Every config model a preconditioner description walks, found from the unions."""
    unions = (
        ConcretePreconditionerConfig,
        get_args(CoarseningConfig)[0],
    )
    return [model for union in unions for model in get_args(union)]


@pytest.mark.parametrize("model", _config_models(), ids=lambda model: model.__name__)
def test_every_config_field_is_bound(model: type[BaseModel]) -> None:
    """A new field fails here until it states whether it is a fact."""
    assert unbound_fields(model) == ()


@pytest.mark.parametrize("model", _config_models(), ids=lambda model: model.__name__)
def test_identity_and_provenance_fields_are_never_facts(model: type[BaseModel]) -> None:
    for name in ("assignment", "checkpoint_path", "dataset_dir", "model_ref"):
        if name in model.model_fields:
            assert not any(isinstance(m, Fact) for m in model.model_fields[name].metadata)


# --- realized facts ---------------------------------------------------------------


@pytest.fixture
def tridiag_spd_matrix() -> torch.Tensor:
    """Dense 5x5 SPD tridiagonal matrix."""
    n = 5
    return (
        2 * torch.eye(n, dtype=torch.float64)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), 1)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), -1)
    )


@pytest.fixture
def identity() -> Identity:
    return Identity()


@pytest.fixture
def jacobi(tridiag_spd_matrix: torch.Tensor) -> JacobiPreconditioner:
    return JacobiPreconditioner().setup(tridiag_spd_matrix)


@pytest.fixture
def aggregation_amg(tridiag_spd_matrix: torch.Tensor) -> AMGPreconditioner:
    cycle = VCycle(smoother=JacobiSmoother(omega=0.67), n_pre=2, n_post=2)
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(omega=0.67), cycle=cycle, n_levels=2
    ).setup(tridiag_spd_matrix)


@pytest.fixture
def pod_amg(tridiag_spd_matrix: torch.Tensor) -> AMGPreconditioner:
    generator = torch.Generator().manual_seed(0)
    ensemble = torch.randn(2, 5, generator=generator, dtype=torch.float64)
    coeffs = torch.randn(6, 2, generator=generator, dtype=torch.float64)
    coarsening = PODCoarseningStrategy(CoarseBasis(compute_pod_basis(coeffs @ ensemble, 2)))
    cycle = VCycle(smoother=JacobiSmoother(omega=0.67), n_pre=2, n_post=2)
    return AMGPreconditioner(coarsening=coarsening, cycle=cycle, n_levels=2)


def test_realized_aggregation_reports_the_coarse_dimension(
    aggregation_amg: AMGPreconditioner,
) -> None:
    facts = describe_realized_preconditioner(aggregation_amg)
    assert [(fact.key, fact.value) for fact in facts] == [(COARSE_DIMENSION, 2)]


def test_realized_pod_adds_no_fact_to_its_configured_rank(
    pod_amg: AMGPreconditioner,
) -> None:
    """The configured rank is the coarse dimension, so setup realizes nothing new."""
    assert describe_realized_preconditioner(pod_amg) == ()


def test_realized_hierarchy_of_adaptive_sa_reports_levels_and_coarsest_size(
    tridiag_spd_matrix: torch.Tensor,
) -> None:
    precond = AdaptiveSAPreconditioner(max_levels=2, max_coarse=1, theta=0.0).setup(
        tridiag_spd_matrix
    )
    facts = {fact.key: fact.value for fact in describe_realized_preconditioner(precond)}
    assert facts[REALIZED_LEVELS] == len(precond.result.matrices)
    assert facts[COARSE_DIMENSION] == int(precond.result.matrices[-1].shape[0])


def test_parameterless_and_scheduled_preconditioners_unwrap_correctly(
    tridiag_spd_matrix: torch.Tensor, aggregation_amg: AMGPreconditioner
) -> None:
    assert describe_realized_preconditioner(Identity()) == ()
    assert describe_realized_preconditioner(JacobiPreconditioner().setup(tridiag_spd_matrix)) == ()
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
    n = 20
    matrix = (
        2 * torch.eye(n, dtype=torch.float64)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), 1)
        + torch.diag(-torch.ones(n - 1, dtype=torch.float64), -1)
    )
    precond = BootstrapAMGPreconditioner(max_coarse=5, seed=0).setup(matrix)
    facts = {fact.key: fact.value for fact in describe_realized_preconditioner(precond)}
    assert facts[REALIZED_LEVELS] == len(precond.result.matrices)
