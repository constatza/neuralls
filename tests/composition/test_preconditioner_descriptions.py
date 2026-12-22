"""Complete scientific descriptions of every preconditioner config and built object."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
from pydantic import BaseModel

from neuralls.composition.preconditioners.descriptions import (
    MissingArchitectureNameError,
    describe_configured_preconditioner,
)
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
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import (
    NotationPolicy,
    RenderProfile,
    RenderTarget,
)
from neuralls.shared.scientific_description.render import render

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
                    dataset_dir=POD_DATASET_DIR, rank=6, input_names=("x",), assignment="pod"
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
        describe_configured_preconditioner(NeuralPreconditionerConfig(assignment="net"))


def test_neural_architecture_must_be_a_plain_name() -> None:
    with pytest.raises(ValueError):
        describe_configured_preconditioner(
            NeuralPreconditionerConfig(architecture="graph_net", assignment="net")
        )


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
    for name in ("assignment", "dataset_dir", "model_ref"):
        if name in model.model_fields:
            assert not any(isinstance(m, Fact) for m in model.model_fields[name].metadata)
