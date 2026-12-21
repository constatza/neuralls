"""Tests for the derived, never-user-settable preconditioner `name` (identity slug).

`name` used to be an arbitrary user-typed string; it's now a
``@computed_field`` derived from each config's own type and distinguishing
fields (each config's ``slug()``).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.checkpoint_refs import (
    ByAlias,
    ByRunId,
    LoggedModelRefConfig,
    RegisteredModelRefConfig,
    TrainedAssignmentRefConfig,
)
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
)
from neuralls.platform.config.models.slugs import slug_number


def _local_pod_sa(dataset: str = "data/family", **fields: object) -> AMGPreconditionerConfig:
    local = {"ritz_per_member": 2, "eta": 0.3, "theta": 0.08, **fields}
    return AMGPreconditionerConfig(
        n_levels=3,
        coarsening=LocalPODSACoarseningConfig.model_validate({"dataset_dir": dataset, **local}),
    )


def _registered(name: str, alias: str = "best") -> RegisteredModelRefConfig:
    return RegisteredModelRefConfig(name=name, selector=ByAlias(alias=alias))


def _neural_amg(**fields: object) -> NeuralAMGPreconditionerConfig:
    return NeuralAMGPreconditionerConfig.model_validate(
        {"prolongation": NeuralTransferConfig(model_ref=_registered("ProlongNet")), **fields}
    )


def test_slug_number_is_ascii_for_large_and_small_exponents() -> None:
    """A `%g`-formatted exponent's `+`/`-` never leaks into a slug (MLflow-safe)."""
    assert slug_number(1e8) == "1e08"
    assert slug_number(1e-8) == "1eneg08"


@pytest.mark.parametrize(
    ("config", "slug"),
    [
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
                coarsening=PODCoarseningConfig(
                    dataset_dir="data/solutions", rank=8, n_snapshots=200
                )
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
                    model_ref=_registered("PodNet"),
                )
            ),
            "amg_levels2_pre2_post2_smootheromegaauto_neuralpod_rank4_n-1_registry_podnet_best",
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
            _neural_amg(restriction=NeuralTransferConfig(model_ref=_registered("RestrictNet"))),
            (
                "neural_amg_levels2_pre2_post2_smootheromegaauto_aggomegaauto"
                "_registry_prolongnet_best_registry_restrictnet_best"
            ),
        ),
        (
            _neural_amg(),
            "neural_amg_levels2_pre2_post2_smootheromegaauto_aggomegaauto_registry_prolongnet_best",
        ),
        (
            NeuralPreconditionerConfig(
                model_ref=TrainedAssignmentRefConfig(assignment_id="ffnn_solutions")
            ),
            "neural_assignment_ffnn_solutions",
        ),
    ],
    ids=[
        "identity",
        "jacobi",
        "ic0",
        "amg-aggregation",
        "amg-aggregation-auto-omega",
        "amg-target-dim",
        "amg-pod",
        "amg-local-pod-sa",
        "amg-neural-pod",
        "asa",
        "bamg",
        "neural-amg-both-transfers",
        "neural-amg-shared-transfer",
        "neural-trained-assignment",
    ],
)
def test_name_is_the_slug_of_type_and_distinguishing_fields(
    config: ConcretePreconditionerConfig, slug: str
) -> None:
    """`name` is derived from the type and every distinguishing field, never user-typed."""
    assert config.name == slug


@pytest.mark.parametrize(
    ("base", "variant"),
    [
        *(
            (AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()), variant)
            for variant in (
                AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig(), n_levels=3),
                AMGPreconditionerConfig(
                    coarsening=AggregationCoarseningConfig(), pre_smoothing_steps=5
                ),
                AMGPreconditionerConfig(
                    coarsening=AggregationCoarseningConfig(), smoother_omega=0.5
                ),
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
            NeuralPreconditionerConfig(model_ref=_registered("FFNN", "best")),
            NeuralPreconditionerConfig(model_ref=_registered("FFNN", "other")),
        ),
        *(
            (_neural_amg(), _neural_amg(**fields))
            for fields in (
                {"n_levels": 3},
                {"pre_smoothing_steps": 5},
                {"aggregation_omega": 0.5},
            )
        ),
    ],
    ids=[
        "amg-n_levels",
        "amg-pre_smoothing_steps",
        "amg-smoother_omega",
        "pod-fit-dataset",
        "local-pod-sa-dataset",
        "local-pod-sa-ritz_per_member",
        "local-pod-sa-eta",
        "local-pod-sa-theta",
        "local-pod-sa-snapshots_per_member",
        "local-pod-sa-cg_steps",
        "local-pod-sa-seed",
        "asa-candidate_iters",
        "asa-omega",
        "asa-seed",
        "asa-n_levels",
        "bamg-eta",
        "bamg-nu",
        "bamg-delta",
        "bamg-theta_ad",
        "bamg-caliber",
        "bamg-gamma",
        "bamg-use_lsr",
        "bamg-n_levels",
        "bamg-seed",
        "neural-checkpoint",
        "neural-amg-n_levels",
        "neural-amg-pre_smoothing_steps",
        "neural-amg-aggregation_omega",
    ],
)
def test_one_distinguishing_field_changes_the_name(
    base: ConcretePreconditionerConfig, variant: ConcretePreconditionerConfig
) -> None:
    """Configs differing in one distinguishing field are two methods, never one merged key.

    Regression: AMG levels/smoothing, aSA and BAMG fields were once left out of
    the slug, so distinct configs collided in `validate_unique_preconditioner_keys`.
    """
    assert variant.name != base.name


@pytest.mark.parametrize(
    ("sweeps", "suffix"),
    [({}, ""), ({"n_pre": 1, "n_post": 1}, ""), ({"n_pre": 2, "n_post": 2}, "_pre2_post2")],
    ids=["omitted", "explicit-v11", "v22"],
)
def test_adaptive_sa_slug_names_its_smoothing_sweeps_only_away_from_v11(
    sweeps: dict[str, int], suffix: str
) -> None:
    """Every aSA method stored before the sweeps were configurable keeps its name."""
    cfg = AdaptiveSAPreconditionerConfig.model_validate(sweeps)
    assert cfg.name == f"asa_levels2_k3_iters5_maxcoarse10_theta0_omega1p33333_seed0{suffix}"


def test_neural_slug_prefers_logical_ref_over_resolved_local_path() -> None:
    """A resolved local checkpoint_path never overrides the stable model_ref-based slug.

    Checkpoint resolution (`model_resolution.py`) fills in `checkpoint_path`
    with a resolved *local* path once a `model_ref` is resolved — a path
    that can differ run to run for the same logical reference. The slug
    must stay keyed on the logical reference so the same comparison re-run
    later gets the same MLflow metric-key segment.
    """
    before = NeuralPreconditionerConfig(
        model_ref=LoggedModelRefConfig(selector=ByRunId(run_id="abc123")),
    )
    after = before.model_copy(update={"checkpoint_path": "tmp/some/resolved/path.ckpt"})
    assert before.name == after.name


@pytest.mark.parametrize(
    "build",
    [
        lambda: StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
        lambda: IC0PreconditionerConfig(),
        lambda: AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()),
        lambda: AdaptiveSAPreconditionerConfig(),
        lambda: BootstrapAMGPreconditionerConfig(),
    ],
    ids=["identity", "ic0", "amg", "asa", "bamg"],
)
def test_name_ignores_a_legacy_name_field(build) -> None:
    """A stray `name=` key (old TOML files) never changes the derived name."""
    cfg = build()
    with_legacy_name = type(cfg).model_validate({**cfg.model_dump(), "name": "some-legacy-name"})
    assert with_legacy_name.name == cfg.name


def test_a_checkpoint_ref_rejects_a_key_it_does_not_declare() -> None:
    """A removed key such as `data_config_path` fails instead of degrading data origin."""
    with pytest.raises(ValidationError) as error:
        NeuralPreconditionerConfig.model_validate(
            {"assignment": "a", "data_config_path": "data.toml"}
        )
    assert [item["type"] for item in error.value.errors()] == ["extra_forbidden"]
