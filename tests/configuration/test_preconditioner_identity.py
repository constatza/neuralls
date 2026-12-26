"""Tests for the derived, never-user-settable preconditioner `name` (identity slug).

`name` is a ``@computed_field`` derived from each config's own type and distinguishing
fields (each config's ``slug()``).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.coarsening import (
    AggregationCoarseningConfig,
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
    parse_preconditioner_config,
)


def _local_pod_sa(dataset: str = "data/family", **fields: object) -> AMGPreconditionerConfig:
    local = {"ritz_per_member": 2, "eta": 0.3, "theta": 0.08, **fields}
    return AMGPreconditionerConfig(
        n_levels=3,
        coarsening=LocalPODSACoarseningConfig.model_validate({"dataset_dir": dataset, **local}),
    )


def _neural_amg(**fields: object) -> NeuralAMGPreconditionerConfig:
    return NeuralAMGPreconditionerConfig.model_validate(
        {"prolongation": NeuralTransferConfig(assignment="prolong_net"), **fields}
    )


SLUGS: list[tuple[ConcretePreconditionerConfig, str]] = [
    (StandardPreconditionerConfig(type=PreconditionerType.IDENTITY), "identity"),
    (StandardPreconditionerConfig(type=PreconditionerType.JACOBI), "jacobi"),
    (IC0PreconditionerConfig(), "ic0"),
    (
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(theta=0.25, omega=0.67)),
        "amg_levels2_pre2_post2_smootheromegaauto_aggregation_theta0p25_omega0p67",
    ),
    (
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()),
        "amg_levels2_pre2_post2_smootheromegaauto_aggregation_theta0p25_omegaauto",
    ),
    (
        AMGPreconditionerConfig(coarsening=TargetDimCoarseningConfig(target_coarse_dim=10)),
        "amg_levels2_pre2_post2_smootheromegaauto_targetdim10_range0p01to0p99_step0p01",
    ),
    (
        AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig(dataset_dir="data/solutions", rank=8, n_snapshots=200)
        ),
        "amg_levels2_pre2_post2_smootheromegaauto_pod_rank8_n200_data_solutions",
    ),
    (
        _local_pod_sa(),
        (
            "amg_levels3_pre2_post2_smootheromegaauto_localpodsa_r2_eta0p3_theta0p08_snap64_cg10"
            "_seed0_data_family"
        ),
    ),
    (
        AMGPreconditionerConfig(
            coarsening=NeuralPODCoarseningConfig(
                dataset_dir="data/params",
                input_names=("param",),
                rank=4,
                assignment="pod_net",
            )
        ),
        "amg_levels2_pre2_post2_smootheromegaauto_neuralpod_rank4_n-1_assignment_pod_net",
    ),
    (
        AdaptiveSAPreconditionerConfig(num_candidates=3, theta=0.05, max_coarse=10),
        "asa_levels2_k3_iters5_maxcoarse10_theta0p05_omega1p33333_seed0",
    ),
    (
        BootstrapAMGPreconditionerConfig(k_r=8, n_bootstrap_cycles=2, max_coarse=10),
        (
            "bamg_levels10_kr8_eta4_cycles2_nu5_delta0p7_thetaad0p5_caliber4_gamma1p5_lsrTrue"
            "_maxcoarse10_seed0"
        ),
    ),
    (
        _neural_amg(restriction=NeuralTransferConfig(assignment="restrict_net")),
        (
            "neural_amg_levels2_pre2_post2_smootheromegaauto_aggomegaauto"
            "_assignment_prolong_net_assignment_restrict_net"
        ),
    ),
    (
        _neural_amg(),
        "neural_amg_levels2_pre2_post2_smootheromegaauto_aggomegaauto_assignment_prolong_net",
    ),
    (
        NeuralPreconditionerConfig(assignment="ffnn_solutions"),
        "neural_assignment_ffnn_solutions",
    ),
    (
        AdaptiveSAPreconditionerConfig.model_validate({"n_pre": 2, "n_post": 2}),
        "asa_levels2_k3_iters5_maxcoarse10_theta0_omega1p33333_seed0_pre2_post2",
    ),
    (
        AdaptiveSAPreconditionerConfig.model_validate({"n_pre": 1, "n_post": 1}),
        "asa_levels2_k3_iters5_maxcoarse10_theta0_omega1p33333_seed0",
    ),
]
"""Each config with the slug its type and distinguishing fields derive; an aSA method names its
smoothing sweeps only away from V(1,1), so every one stored before they were configurable keeps
its name."""


def test_name_is_the_slug_of_type_and_distinguishing_fields() -> None:
    """`name` is derived from the type and every distinguishing field, never user-typed."""
    assert [config.name for config, _ in SLUGS] == [slug for _, slug in SLUGS]


DISTINCT_PAIRS: list[tuple[ConcretePreconditionerConfig, ConcretePreconditionerConfig]] = [
    *(
        (AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()), variant)
        for variant in (
            AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(), n_levels=3),
            AMGPreconditionerConfig(
                coarsening=AggregationCoarseningConfig(), pre_smoothing_steps=5
            ),
            AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(), smoother_omega=0.5),
        )
    ),
    (
        AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig(dataset_dir="data/gaussian-cg20", rank=25)
        ),
        AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig(dataset_dir="data/smoother-filtered-probes", rank=25)
        ),
    ),
    *(
        (_local_pod_sa(), _local_pod_sa(**fields))
        for fields in (
            {"dataset": "data/other-family"},
            {"ritz_per_member": 3},
            {"eta": 0.9},
            {"theta": 0.1},
            {"snapshots_per_member": 32},
            {"cg_steps": 5},
            {"seed": 1},
        )
    ),
    *(
        (
            AdaptiveSAPreconditionerConfig(),
            AdaptiveSAPreconditionerConfig.model_validate(fields),
        )
        for fields in (
            {"candidate_iters": 99},
            {"omega": 1.0},
            {"seed": 42},
            {"n_levels": 4},
        )
    ),
    *(
        (
            BootstrapAMGPreconditionerConfig(),
            BootstrapAMGPreconditionerConfig.model_validate(fields),
        )
        for fields in (
            {"eta": 99},
            {"nu": 99},
            {"delta": 0.1},
            {"theta_ad": 0.1},
            {"caliber": 99},
            {"gamma": 0.1},
            {"use_lsr": False},
            {"n_levels": 3},
            {"seed": 42},
        )
    ),
    (
        NeuralPreconditionerConfig(assignment="ffnn_best"),
        NeuralPreconditionerConfig(assignment="ffnn_other"),
    ),
    *(
        (_neural_amg(), _neural_amg(**fields))
        for fields in (
            {"n_levels": 3},
            {"pre_smoothing_steps": 5},
            {"aggregation_omega": 0.5},
        )
    ),
]
"""Configs that differ in exactly one distinguishing field."""


def test_one_distinguishing_field_changes_the_name() -> None:
    """Configs differing in one distinguishing field are two methods, never one merged key.

    Regression: AMG levels/smoothing, aSA and BAMG fields were once left out of
    the slug, so distinct configs collided in `case_method_specs`.
    """
    assert [
        (base.name, variant.name) for base, variant in DISTINCT_PAIRS if base.name == variant.name
    ] == []


@pytest.mark.parametrize(
    ("method", "location"),
    [
        ({"type": "jacobi"}, ("jacobi",)),
        ({"type": "ic0"}, ("ic0",)),
        ({"type": "amg", "coarsening": {"method": "aggregation"}}, ("amg",)),
        ({"type": "adaptive_sa_amg"}, ("adaptive_sa_amg",)),
        ({"type": "bootstrap_amg"}, ("bootstrap_amg",)),
        ({"type": "neural", "assignment": "a"}, ("neural",)),
        ({"type": "neural_amg", "prolongation": {"assignment": "a"}}, ("neural_amg",)),
    ],
)
@pytest.mark.parametrize("key", ["name", "n_level"])
def test_a_key_a_method_does_not_read_is_refused(
    method: dict[str, object], location: tuple[str, ...], key: str
) -> None:
    """A mistyped parameter never becomes a method with that parameter's default."""
    with pytest.raises(ValidationError) as refused:
        parse_preconditioner_config({**method, key: 7})

    assert [(error["type"], error["loc"]) for error in refused.value.errors()] == [
        ("extra_forbidden", (*location, key))
    ]
