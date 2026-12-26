"""Unified data processing entry point for the generate workflow."""

from __future__ import annotations

from neuralls.composition.generation._context_builder import _build_context
from neuralls.composition.generation._strategy_executor import _execute_plan
from neuralls.composition.generation.dataset_builder import DatasetBuild, GeneratedDataset
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.shared.types import MatrixFormat, MatrixReplication, SparsityPattern


def process_config(
    config: DataConfigFile,
    build: DatasetBuild,
    *,
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    sparsity_pattern: SparsityPattern = SparsityPattern.RAGGED,
    matrix_replication: MatrixReplication = MatrixReplication.ONE_PER_BINDING,
) -> GeneratedDataset:
    """Process a data config and execute the declared generation plan.

    Args:
        config: Fully resolved DataConfigFile.
        build: The started build of the dataset `config` names.
        matrix_format: Storage format of the system matrices (`[output].matrix_format`).
        sparsity_pattern: Layout of the stored CSR samples (`[output].sparsity_pattern`).
        matrix_replication: Stored CSR matrix copies (`[output].matrix_replication`).

    Returns:
        The generated dataset directory and the generation's timing.
    """
    context, plan = _build_context(config=config)
    return _execute_plan(
        context,
        build,
        config.generation,
        plan,
        matrix_format=matrix_format,
        sparsity_pattern=sparsity_pattern,
        matrix_replication=matrix_replication,
    )
