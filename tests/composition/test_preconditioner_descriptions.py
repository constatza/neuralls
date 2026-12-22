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


LABELS: list[tuple[ConcretePreconditionerConfig, str]] = [
    (
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.05)),
        "AMG (L=2, θ=0.05)",
    ),
    (AdaptiveSAPreconditionerConfig(theta=0.05), "aSA (L=2, m=3, θ=0.05, s=0)"),
    (BootstrapAMGPreconditionerConfig(n_levels=10, theta_ad=0.5), "BAMG (L=10, s=0)"),
    (
        AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig(dataset_dir=POD_DATASET_DIR, rank=10)
        ),
        "POD (c=10)",
    ),
    (
        AdaptiveSAPreconditionerConfig(theta=0.05, n_pre=2, n_post=2),
        "aSA (L=2, m=3, θ=0.05, s=0, ν₁=2, ν₂=2)",
    ),
    (
        AMGPreconditionerConfig(
            n_levels=3,
            coarsening=LocalPODSACoarseningConfig(
                dataset_dir=POD_DATASET_DIR, ritz_per_member=2, eta=0.3, theta=0.08
            ),
        ),
        "POD-SA (L=3, r=2, η=0.3, θ=0.08, s=0)",
    ),
    (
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
    ),
    (StandardPreconditionerConfig(type=PreconditionerType.IDENTITY), "Identity"),
    (StandardPreconditionerConfig(type=PreconditionerType.JACOBI), "Jacobi"),
    (IC0PreconditionerConfig(), "IC0"),
    (AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()), "AMG (L=2, θ=0.25)"),
    (
        AMGPreconditionerConfig(
            coarsening=AggregationCoarseningConfig(),
            start_iter=5,
            limit_iters=20,
            fallback=PreconditionerType.JACOBI,
        ),
        "AMG (L=2, θ=0.25, k₀=5, kₘₐₓ=20, fb=Jacobi)",
    ),
    (
        AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig(
                dataset_dir=POD_DATASET_DIR,
                rank=50,
                n_snapshots=200,
            )
        ),
        "POD (c=50, Nₛ=200)",
    ),
    (
        AMGPreconditionerConfig(coarsening=TargetDimCoarseningConfig(target_coarse_dim=12)),
        "AMG (L=2, cₜ=12)",
    ),
    (
        NeuralPreconditionerConfig(architecture="Graph Net", assignment="job-1"),
        "Neural (arch=Graph Net)",
    ),
    (
        AMGPreconditionerConfig(
            coarsening=NeuralPODCoarseningConfig(
                dataset_dir=POD_DATASET_DIR, rank=6, input_names=("x",), assignment="pod"
            )
        ),
        "POD (c=6)",
    ),
    (
        NeuralAMGPreconditionerConfig(
            aggregation_omega=0.7, prolongation=NeuralTransferConfig(assignment="p")
        ),
        "Neural (L=2, ω=0.7)",
    ),
]


def test_configured_preconditioners_render_their_exact_labels() -> None:
    assert [_plain(describe_configured_preconditioner(config)) for config, _ in LABELS] == [
        label for _, label in LABELS
    ]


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


VARIANTS: tuple[ConcretePreconditionerConfig, ...] = (
    AdaptiveSAPreconditionerConfig(),
    AdaptiveSAPreconditionerConfig(num_candidates=7),
    AdaptiveSAPreconditionerConfig(n_levels=3),
    AdaptiveSAPreconditionerConfig(candidate_iters=9),
    AdaptiveSAPreconditionerConfig(max_coarse=20),
    AdaptiveSAPreconditionerConfig(seed=4),
    BootstrapAMGPreconditionerConfig(),
    BootstrapAMGPreconditionerConfig(k_r=9),
    BootstrapAMGPreconditionerConfig(use_lsr=False),
    BootstrapAMGPreconditionerConfig(caliber=5),
    BootstrapAMGPreconditionerConfig(seed=2),
)


def test_any_algorithmic_change_changes_the_description() -> None:
    descriptions = [describe_configured_preconditioner(config) for config in VARIANTS]
    assert all(
        first != second
        for index, first in enumerate(descriptions)
        for second in descriptions[index + 1 :]
    )


def test_neural_without_an_architecture_name_fails_instead_of_guessing() -> None:
    with pytest.raises(MissingArchitectureNameError):
        describe_configured_preconditioner(NeuralPreconditionerConfig(assignment="net"))


# --- every config field is bound ----------------------------------------------------


def _config_models() -> list[type[BaseModel]]:
    """Every config model a preconditioner description walks, found from the unions."""
    unions = (
        ConcretePreconditionerConfig,
        get_args(CoarseningConfig)[0],
    )
    return [model for union in unions for model in get_args(union)]


def test_every_config_field_is_bound() -> None:
    """A new field fails here until it states whether it is a fact."""
    assert {model.__name__: unbound_fields(model) for model in _config_models()} == {
        model.__name__: () for model in _config_models()
    }


def test_identity_and_provenance_fields_are_never_facts() -> None:
    assert [
        (model.__name__, name)
        for model in _config_models()
        for name in ("assignment", "dataset_dir", "model_ref")
        if name in model.model_fields
        and any(isinstance(m, Fact) for m in model.model_fields[name].metadata)
    ] == []
