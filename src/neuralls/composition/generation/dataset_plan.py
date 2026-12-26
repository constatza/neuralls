"""What a dataset config asks for, worked out before its build starts.

A build invalidates the dataset already there, so what the config alone shows to be wrong (its
strategies, their options and their row counts) is refused here first. What only the source
files show, such as a missing matrix, still fails during the build.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from neuralls.composition.generation._archive_resolution import _merge_rhs_archive_options
from neuralls.composition.generation._context_builder import DataGenerationContext, _build_context
from neuralls.domain.generation.binding_allocation import require_sized_counts
from neuralls.domain.generation.plan import GenerationPlan, StrategySpec
from neuralls.domain.generation.sample_ids import SourcePath, source_path_text
from neuralls.domain.generation.specs import DatasetSpec, MixtureSpec, SourceSpec
from neuralls.domain.generation.strategy_rows import require_valid_options
from neuralls.domain.presentation.provenance import DatasetSourceProvenance
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    SplitConfig,
)
from neuralls.shared.constants import DEFAULT_RANDOM_SEED, DEFAULT_SHUFFLE


@dataclass(frozen=True, slots=True)
class PlannedDataset:
    """What `dataset_builder.build_dataset` writes for one dataset config.

    Attributes:
        source: Where the matrices, vectors and parameters are read from.
        spec: How the dataset is assembled from them.
        source_provenance: Scientific description of the source problem.
        split: The partition pinned with the data.
    """

    source: SourceSpec
    spec: DatasetSpec
    source_provenance: DatasetSourceProvenance
    split: SplitConfig


def plan_dataset(config: DataConfigFile) -> PlannedDataset:
    """Plan the dataset ``config`` names, reading and writing nothing.

    Raises:
        ValueError: The config declares no strategy, names no problem, an archive strategy names
            no archive, a strategy refuses its options, or its open-ended row count has no file
            to size it.
        MissingMatrixSourceError: The config names no matrix source.
    """
    context, plan = _build_context(config=config)
    source, mixture = _source_and_mixture(context, plan, config.generation)
    require_valid_options(source, mixture)
    require_sized_counts(source, mixture)
    return PlannedDataset(
        source,
        DatasetSpec(
            mixture=mixture,
            replacement=context.replacement,
            scaling=context.scaling,
            write_batch_size=context.write_batch_size,
        ),
        context.source_provenance,
        context.split,
    )


def _source_and_mixture(
    context: DataGenerationContext, plan: GenerationPlan, generation: GenerationConfig
) -> tuple[SourceSpec, MixtureSpec]:
    """The sources a plan reads and its strategies; only synthetic plans open an RHS stream.

    Raises:
        ValueError: If no strategies are configured.
    """
    if plan.solution_archive is not None and plan.rhs_archive is None and not plan.synthetic:
        return context.source_spec(), _solution_archive_mixture(
            context, plan.solution_archive, generation
        )
    if plan.synthetic or plan.solution_archive is not None:
        rhs = context.inputs.rhs
        source = context.source_spec(rhs_path=None if rhs is None else source_path_text(rhs))
        return source, _synthetic_mixture(
            context, plan.synthetic, plan.rhs_archive, plan.solution_archive, generation
        )
    if plan.rhs_archive is None:
        raise ValueError("No generation strategies configured")
    return context.source_spec(), _rhs_archive_mixture(context, plan.rhs_archive, generation)


def _archive_text(archive: SourcePath | None) -> str | None:
    """The glob or file an archive strategy is handed as its option; None when unnamed."""
    return None if archive is None else source_path_text(archive)


def _solution_archive_mixture(
    context: DataGenerationContext, strategy: StrategySpec, generation: GenerationConfig
) -> MixtureSpec:
    """The solution archive as the only strategy.

    Raises:
        ValueError: If no solutions glob can be resolved.
    """
    solutions_glob = _archive_text(context.inputs.solution_archive)
    if solutions_glob is None:
        raise ValueError(
            "Solution archive strategy requires either "
            "a 'solutions_glob' field within [[generation.strategy]] name='solution_archive' or "
            "'source.solutions_path'."
        )
    seed_value = strategy.options.get("seed", generation.seed)
    return MixtureSpec(
        counts={"solution_archive": strategy.samples},
        seed=int(seed_value) if seed_value is not None else DEFAULT_RANDOM_SEED,
        strategy_overrides={
            "solution_archive": {
                "solutions_glob": solutions_glob,
                "shuffle": bool(strategy.options.get("shuffle", DEFAULT_SHUFFLE)),
                "seed": seed_value,
            }
        },
    )


def _synthetic_mixture(
    context: DataGenerationContext,
    synthetic: Mapping[str, StrategySpec],
    rhs_archive: StrategySpec | None,
    solution_archive: StrategySpec | None,
    generation: GenerationConfig,
) -> MixtureSpec:
    """Synthetic strategies, with either archive strategy beside them.

    Raises:
        ValueError: If a required RHS archive glob cannot be resolved.
    """
    counts: dict[str, int] = {}
    overrides: dict[str, dict[str, Any]] = {}

    for name, spec in synthetic.items():
        counts[name] = spec.samples
        options = context.inputs.with_declared_files(name, spec).options
        if options:
            overrides[name] = dict(options)

    if solution_archive is not None:
        counts["solution_archive"] = solution_archive.samples
        solutions_glob = _archive_text(context.inputs.solution_archive)
        if solutions_glob:
            overrides["solution_archive"] = {
                "solutions_glob": solutions_glob,
                "shuffle": solution_archive.options.get("shuffle", DEFAULT_SHUFFLE),
                "seed": solution_archive.options.get("seed", generation.seed),
            }

    if rhs_archive is not None:
        counts["rhs_archive"] = rhs_archive.samples
        rhs_glob = _archive_text(context.inputs.rhs_archive)
        if rhs_glob is None:
            raise ValueError(
                "RHS archive strategy requires 'rhs_glob' within the strategy, "
                "'source.rhs_path', or 'generation.rhs_archive_glob'."
            )
        overrides["rhs_archive"] = {
            "rhs_glob": rhs_glob,
            **_merge_rhs_archive_options(rhs_archive, generation),
        }

    return MixtureSpec(counts=counts, seed=generation.seed, strategy_overrides=overrides)


def _rhs_archive_mixture(
    context: DataGenerationContext, strategy: StrategySpec, generation: GenerationConfig
) -> MixtureSpec:
    """The RHS archive as the only strategy.

    Raises:
        ValueError: If no RHS glob can be resolved.
    """
    rhs_glob = _archive_text(context.inputs.rhs_archive)
    if rhs_glob is None:
        raise ValueError(
            "RHS archive strategy requires either 'rhs_glob' in the strategy or 'source.rhs_path'."
        )
    options = _merge_rhs_archive_options(strategy, generation)
    return MixtureSpec(
        counts={"rhs_archive": strategy.samples},
        seed=generation.seed,
        strategy_overrides={"rhs_archive": {"rhs_glob": rhs_glob, **options}},
    )
