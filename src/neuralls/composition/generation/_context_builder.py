"""Generation context and plan assembly for the generate workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from neuralls.composition.pipeline.inputs import DatasetInputs, dataset_inputs
from neuralls.domain.generation.plan import GenerationPlan
from neuralls.domain.generation.sample_ids import source_path_text
from neuralls.domain.generation.source_streams import EnumerateBy
from neuralls.domain.generation.specs import SourceSpec
from neuralls.domain.presentation.provenance import DatasetSourceProvenance
from neuralls.platform.config.models.data_models import DataConfigFile, GenerationConfig
from neuralls.shared.constants import DEFAULT_WRITE_BATCH_SIZE
from neuralls.shared.scientific_description.models import ScientificDescription, ValidatedLabel
from neuralls.shared.system_scaling import SystemScaling
from neuralls.shared.types import DatasetFormat


@dataclass(frozen=True, slots=True)
class DataGenerationContext:
    """Immutable context assembled from config inputs.

    Attributes:
        inputs: The source files the dataset stage reads (`dataset_inputs`), the one
            place generation takes its source paths from.
        sample_id_regex: Optional regex for extracting sample IDs.
        enumerate_by: Optional enumeration strategy for archive sources.
        include_indices: Restrict every glob-based stream to exactly these sample ids.
        exclude_indices: Drop these sample ids from every glob-based stream.
        dataset_dir: Target directory for the generated dataset.
        scaling: How each matrix sample (and its archived RHS) is scaled.
        seed: Random seed for reproducibility.
        shuffle: Ignored by storage; stored order is always generation order.
        replacement: Must be False; generation rejects ``True`` (see ``GenerationConfig``).
        dataset_format: Storage format family for persisted dataset artifacts.
        write_batch_size: Rows generated and written per batch.
        source_provenance: Scientific description of the source problem, from the
            required ``[source] problem``.
    """

    inputs: DatasetInputs
    sample_id_regex: str | None
    enumerate_by: EnumerateBy | None
    include_indices: tuple[int, ...] | None
    exclude_indices: tuple[int, ...]
    dataset_dir: Path
    scaling: SystemScaling
    seed: int
    shuffle: bool
    replacement: bool
    source_provenance: DatasetSourceProvenance
    dataset_format: DatasetFormat = "hdf5"
    write_batch_size: int = DEFAULT_WRITE_BATCH_SIZE

    def source_spec(self, *, rhs_path: str | None = None) -> SourceSpec:
        """Project the source-side fields into the domain's SourceSpec.

        The domain layer cannot import this composition-layer context, so it
        receives this projection instead of either side re-declaring the same
        eight source fields at every call boundary.

        The archive inputs and ``inputs.rhs`` are deliberately *not* projected: the
        archive strategies receive their globs as options. Only the synthetic executor
        opens an RHS stream, and it passes the already-resolved path in as
        ``rhs_path``; archive-only executors leave it unset because the archive itself
        supplies the RHS.

        Args:
            rhs_path: Resolved RHS stream path, or None to open no RHS stream.
        """
        solutions = self.inputs.solutions
        return SourceSpec(
            matrix_path=source_path_text(self.inputs.matrices),
            rhs_path=rhs_path,
            solution_path=None if solutions is None else source_path_text(solutions),
            parameters_paths=tuple(source_path_text(path) for path in self.inputs.parameters),
            sample_id_regex=self.sample_id_regex,
            enumerate_by=self.enumerate_by,
            include_indices=self.include_indices,
            exclude_indices=self.exclude_indices,
        )


def _build_context(
    *,
    config: DataConfigFile,
) -> tuple[DataGenerationContext, GenerationPlan]:
    """Assemble generation context and plan from a fully resolved DataConfigFile.

    Args:
        config: Loaded and resolved data config (output.data_dir must be set).

    Returns:
        (DataGenerationContext, GenerationPlan) pair.

    Raises:
        ValueError: If output.data_dir is None or no strategy is declared.
        MissingMatrixSourceError: If matrix_path is missing.
    """
    if config.output.data_dir is None:
        raise ValueError("output.data_dir must be resolved before process_config().")
    dataset_dir = config.output.data_dir / config.id

    inputs = dataset_inputs(config)
    plan = config.generation.plan()
    _warn_if_shuffle_requested(config.generation)
    source_provenance = _source_provenance(config)

    return DataGenerationContext(
        inputs=inputs,
        sample_id_regex=config.source.sample_id_regex,
        enumerate_by=config.source.enumerate_by,
        include_indices=config.source.include_indices,
        exclude_indices=config.source.exclude_indices,
        dataset_dir=dataset_dir,
        scaling=config.generation.scaling,
        seed=config.generation.seed,
        shuffle=config.generation.shuffle,
        replacement=config.generation.replacement,
        dataset_format=config.output.dataset_format,
        write_batch_size=config.generation.write_batch_size,
        source_provenance=source_provenance,
    ), plan


def _source_provenance(config: DataConfigFile) -> DatasetSourceProvenance:
    """Describe the source problem named by ``[source] problem``.

    Raises:
        ValueError: If the config names no problem; a dataset without one could never be
            described in a comparison, so generation refuses to start.
    """
    if config.source.problem is None:
        raise ValueError(
            f"Dataset config '{config.id}' has no '[source] problem' name. Add the plain "
            "name of the problem the matrices come from; a dataset cannot be generated without it."
        )
    return DatasetSourceProvenance(
        ScientificDescription(base_name=ValidatedLabel(config.source.problem).text)
    )


def _warn_if_shuffle_requested(generation: GenerationConfig) -> None:
    """Warn once when a config sets ``shuffle = true`` explicitly.

    The default is not warned about: only a key present in the TOML is a request
    the user expects to take effect, and it no longer does.
    """
    if "shuffle" in generation.model_fields_set and generation.shuffle:
        logger.warning(
            "generation.shuffle = true has no effect: stored order is now generation "
            "order, and dlkit shuffles the training loader every epoch."
        )
