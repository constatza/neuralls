"""Every generation strategy is described by all of its algorithmic parameters."""

from __future__ import annotations

from neuralls.domain.generation.descriptions import describe_strategy
from neuralls.domain.generation.provenance import describe_dataset_generation
from neuralls.domain.generation.runner import registered_config_type
from neuralls.domain.generation.sample_writer import StrategyRowCount
from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec
from neuralls.domain.generation.strategy_configs import (
    BaseStrategyConfig,
    JacobiProbesConfig,
    KrylovConfig,
)
from neuralls.domain.presentation.provenance import (
    DatasetGenerationProvenance,
    DatasetPresentation,
    DatasetSourceProvenance,
    DerivedSeed,
    ExplicitSeed,
    NoSeed,
)
from neuralls.domain.presentation.qualifier import dataset_qualifier
from neuralls.domain.presentation.strategy_names import strategy_base_name
from neuralls.shared.fact_binding import Fact
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import LEGEND_PROFILE, NotationPolicy
from neuralls.shared.scientific_description.render import render
from neuralls.shared.system_scaling import GershgorinScaling
from neuralls.shared.types import GenerationStrategyKind

STRATEGY_NAMES = [kind.value for kind in GenerationStrategyKind]


def _plain(kind: GenerationStrategyKind, cfg: BaseStrategyConfig, rows: int) -> str:
    strategy = describe_strategy(kind, cfg, rows=rows, seed=ExplicitSeed(cfg.seed or 0))
    description = ScientificDescription(strategy_base_name(kind), strategy.facts)
    return render(description, LEGEND_PROFILE, NotationPolicy.default()).text


def _dataset(generation: DatasetGenerationProvenance) -> DatasetPresentation:
    return DatasetPresentation(
        DatasetSourceProvenance(ScientificDescription("Spectral 3D field")), generation
    )


def test_strategy_labels_state_every_algorithmic_parameter() -> None:
    """A smoother probe states a non-Gaussian distribution only."""
    labels = [
        _plain(
            GenerationStrategyKind.KRYLOV, KrylovConfig(samples=100, krylov_iters=12, seed=7), 100
        ),
        *(
            _plain(
                GenerationStrategyKind.JACOBI_PROBES,
                JacobiProbesConfig(samples=5000, stop=10, probe_distribution=distribution, seed=1),
                5000,
            )
            for distribution in ("gaussian", "rademacher")
        ),
    ]
    assert labels == [
        "Krylov Subspace Solutions (m=12, N=100, s=7)",
        "Jacobi-Filtered Probes (k=10, N=5000, ‖·‖=ℓ₂, β=1, ω=auto, s=1)",
        "Jacobi-Filtered Probes (k=10, N=5000, ‖·‖=ℓ₂, β=1, 𝒟=Rad, ω=auto, s=1)",
    ]


def test_seed_is_provenance_but_not_part_of_the_dataset_qualifier() -> None:
    spec = DatasetSpec(
        mixture=MixtureSpec(
            counts={"krylov": 10}, seed=3, strategy_overrides={"krylov": {"seed": 9}}
        )
    )
    generation = describe_dataset_generation(spec, (StrategyRowCount("krylov", 10),))
    assert generation.strategies[0].seed == ExplicitSeed(9)
    assert [fact.key.value for fact in generation.strategies[0].facts] == [
        "krylov_dimension",
        "sample_count",
        "seed",
    ]

    qualifier_keys = [fact.key.value for fact in dataset_qualifier(_dataset(generation))[0].facts]
    assert qualifier_keys == ["krylov_dimension", "sample_count"]


def test_an_unseeded_strategy_derives_from_the_mixture_seed_unless_explicitly_unseeded() -> None:
    spec = DatasetSpec(mixture=MixtureSpec(counts={"krylov": 10}, seed=3))
    generation = describe_dataset_generation(spec, (StrategyRowCount("krylov", 10),))
    assert generation.root_seed == 3
    assert generation.strategies[0].seed == DerivedSeed()
    assert [fact.key.value for fact in generation.strategies[0].facts] == [
        "krylov_dimension",
        "sample_count",
    ]

    unseeded = DatasetSpec(
        mixture=MixtureSpec(counts={"krylov": 4}, strategy_overrides={"krylov": {"seed": None}})
    )
    explicit = describe_dataset_generation(unseeded, (StrategyRowCount("krylov", 4),))
    assert explicit.strategies[0].seed == NoSeed()


def test_counts_come_from_the_realized_rows_not_the_spec_budgets() -> None:
    """Kills: recomputing rows from ``mix``/``total`` or ``counts`` instead of the writer."""
    spec = DatasetSpec(mixture=MixtureSpec(mix={"krylov": 1.0, "normal": 1.0}, total=20, seed=11))
    realized = (StrategyRowCount("krylov", 7), StrategyRowCount("normal", 13))
    generation = describe_dataset_generation(spec, realized)

    assert [s.kind for s in generation.strategies] == [
        GenerationStrategyKind.KRYLOV,
        GenerationStrategyKind.NORMAL,
    ]
    assert [s.rows for s in generation.strategies] == [7, 13]
    assert generation.generated_rows == 20
    assert generation.scaling == GershgorinScaling()

    open_ended = DatasetSpec(
        mixture=MixtureSpec(
            counts={"solution_archive": -1},
            strategy_overrides={"solution_archive": {"solutions_glob": "x/*.npy"}},
        )
    )
    archive = describe_dataset_generation(open_ended, (StrategyRowCount("solution_archive", 37),))
    facts = {f.key.value: f.value for f in archive.strategies[0].facts}
    assert facts["sample_count"] == 37


def test_only_strategies_that_wrote_rows_are_part_of_the_provenance() -> None:
    spec = DatasetSpec(mixture=MixtureSpec(counts={"krylov": 4, "normal": 0}))
    generation = describe_dataset_generation(spec, (StrategyRowCount("krylov", 4),))
    assert [s.kind for s in generation.strategies] == [GenerationStrategyKind.KRYLOV]


def test_paths_and_selection_are_never_facts() -> None:
    import neuralls.domain.generation.strategies  # noqa: F401  (registers every strategy)

    for name in STRATEGY_NAMES:
        try:
            model = registered_config_type(name)
        except KeyError:
            continue
        for field in ("solutions_glob", "rhs_glob", "file_indices", "skip"):
            if field in model.model_fields:
                assert not any(isinstance(m, Fact) for m in model.model_fields[field].metadata)
