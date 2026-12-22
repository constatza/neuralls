"""Preconditioner factory for TOML workflow.

This module provides a simple factory function for creating preconditioners
from configuration objects. It lives in the assembly layer because it depends
on both the configuration layer (PreconditionerType, config models) and the
solver layer (concrete preconditioner classes).

For direct usage, just instantiate preconditioners directly:
    >>> precond = JacobiPreconditioner(matrix)

For TOML workflow:
    >>> config = load_comparison_config("comparison.toml")
    >>> precond = create_preconditioner(matrix, config.preconditioner)

Design:
    - The two functions here are the single construction path; the actual
      per-(type, format) construction logic lives in `builders.py`'s dispatch
      table, and coarsening-strategy construction lives in `coarsening.py`.
    - Checkpoint-backed preconditioners load through injected `CheckpointLoaders`
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torchalg.preconditioners.base import Preconditioner

from neuralls.shared.types import MatrixFormat

from .builders import _BuildDeps, _lookup_builder, _resolve_format_input
from .checkpoint_store import NO_PRELOADED, CheckpointLoaders, PreloadedCheckpoints
from .fitted_coarse_space import NO_FITTED_COARSE_SPACE, FittedCoarseSpace
from .trained_checkpoints import NO_TRAINED_CHECKPOINTS, TrainedCheckpoints

if TYPE_CHECKING:
    from torchalg.preconditioners.implementations.amg.protocols import CoarseningStrategy

    from neuralls.platform.config.models.preconditioner import ConcretePreconditionerConfig


def create_preconditioner(
    matrix: torch.Tensor,
    config: ConcretePreconditionerConfig,
    loaders: CheckpointLoaders | None = None,
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    preloaded: PreloadedCheckpoints = NO_PRELOADED,
    staged_fit_data: tuple[np.ndarray, ...] | None = None,
    coarse_space: FittedCoarseSpace = NO_FITTED_COARSE_SPACE,
    trained: TrainedCheckpoints = NO_TRAINED_CHECKPOINTS,
) -> Preconditioner:
    """Create a preconditioner from configuration for a matrix in the given format.

    Args:
        matrix: System matrix A: a dense tensor for `MatrixFormat.DENSE`, a
            sparse CSR tensor for `MatrixFormat.CSR`.
        config: Preconditioner configuration from TOML
        loaders: Checkpoint loaders and the device they load on
            (`CheckpointLoaders.dlkit(device)` in production). Needed only by
            checkpoint-backed preconditioners, which raise
            `MissingCheckpointLoadersError` without them; nothing picks a default.
        matrix_format: Storage format of `matrix`. Defaults to dense.
        preloaded: Checkpoints loaded ahead of the build (see `checkpoint_store`),
            so the build does not pay for reading them. The default loads every
            checkpoint inside the build.
        staged_fit_data: Parameter arrays a neural POD predicts its snapshots from,
            read before the build.
        coarse_space: What a POD or learned-local-prolongator method fitted once, before
            its timed setups; a fitted coarsening built without its own raises
            `FittedCoarseSpaceMismatchError`.
        trained: The checkpoint file of each trained model a checkpoint-backed
            preconditioner loads; a ref whose assignment is not in it raises
            `UnresolvedCheckpointError`.

    Returns:
        Preconditioner instance

    Raises:
        ValueError: If no builder is registered for the (type, format) pair.
    """
    preconditioner, _ = create_preconditioner_with_coarsening(
        matrix,
        config,
        loaders,
        matrix_format,
        preloaded,
        staged_fit_data,
        coarse_space,
        trained,
    )
    return preconditioner


def create_preconditioner_with_coarsening(
    matrix: torch.Tensor,
    config: ConcretePreconditionerConfig,
    loaders: CheckpointLoaders | None = None,
    matrix_format: MatrixFormat = MatrixFormat.DENSE,
    preloaded: PreloadedCheckpoints = NO_PRELOADED,
    staged_fit_data: tuple[np.ndarray, ...] | None = None,
    coarse_space: FittedCoarseSpace = NO_FITTED_COARSE_SPACE,
    trained: TrainedCheckpoints = NO_TRAINED_CHECKPOINTS,
) -> tuple[Preconditioner, CoarseningStrategy | None]:
    """Create a preconditioner, also returning its coarsening strategy when it has one.

    This is the single construction path; `create_preconditioner` returns its first
    element. AMG's realized coarse dimension is only knowable from the coarsening
    strategy actually used to build the hierarchy, not from config alone (AMG's
    ``theta`` yields an emergent aggregate count). Diagnostics that need the realized dimension must reuse this
    coarsening object rather than fitting a second one.

    The sparse AMG preset builds its aggregation internally and does not expose a
    coarsening object, so for CSR AMG the coarsening is ``None``.

    Args:
        matrix: System matrix A, in the format named by `matrix_format`.
        config: Preconditioner configuration from TOML.
        loaders: Checkpoint loaders; see `create_preconditioner`.
        matrix_format: Storage format of `matrix`. Defaults to dense.
        preloaded: Checkpoints loaded ahead of the build; see `create_preconditioner`.
        staged_fit_data: Neural POD parameter arrays; see `create_preconditioner`.
        coarse_space: The method's fitted coarse space; see `create_preconditioner`.
        trained: The trained models' checkpoint files; see `create_preconditioner`.

    Returns:
        The preconditioner, and its coarsening strategy if the dense AMG path
        built one (`None` for every other type and for sparse AMG).

    Raises:
        ValueError: If no builder is registered for the (type, format) pair.
        TypeError: If the config variant does not match its preconditioner type.
    """
    deps = _BuildDeps(
        loaders=loaders,
        preloaded=preloaded,
        staged_fit_data=staged_fit_data,
        coarse_space=coarse_space,
        trained=trained,
    )
    operator, resolved_format = _resolve_format_input(matrix, config.type, matrix_format)
    builder = _lookup_builder(config.type, resolved_format)
    return builder(operator, config, deps)
