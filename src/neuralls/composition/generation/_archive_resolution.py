"""RHS archive option resolution for the generate workflow."""

from __future__ import annotations

from typing import Any

from neuralls.domain.generation.plan import StrategySpec
from neuralls.platform.config.models.data_models import GenerationConfig


def _merge_rhs_archive_options(
    strategy: StrategySpec | None,
    generation_cfg: GenerationConfig,
) -> dict[str, Any]:
    """Combine generation-level CG options with strategy-specific overrides.

    Args:
        strategy: Optional strategy spec whose options take precedence.
        generation_cfg: Generation config providing generation-level defaults.

    Returns:
        Merged dict of cg_tolerance / cg_max_iters overrides.
    """
    relevant_keys = ("cg_tolerance", "cg_max_iters")
    merged: dict[str, Any] = {}
    for key in relevant_keys:
        value = getattr(generation_cfg, key, None)
        if value is not None:
            merged[key] = value
        if strategy and key in strategy.options:
            merged[key] = strategy.options[key]
    return merged
