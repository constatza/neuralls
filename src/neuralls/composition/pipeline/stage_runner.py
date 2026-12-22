"""``neuralls stage <unit>``: run one unit by the kind its directory names."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import assert_never

from neuralls.composition.pipeline.dataset_stage import run_dataset_unit
from neuralls.composition.pipeline.family_stage import run_family_unit
from neuralls.composition.pipeline.layout import UnitKind, unit_kind_of
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.checkout import find_checkout_root
from neuralls.platform.config.settings import NeurallsSettings


def run_unit(unit: Path, settings: NeurallsSettings) -> tuple[Path, ...]:
    """Run the unit at ``unit`` in this process; return what its stage wrote.

    Raises:
        CheckoutNotFoundError: ``unit`` is in no git checkout.
        UnitPathError: ``unit`` is not in a kind directory under ``pipeline/units``.
    """
    checkout = find_checkout_root(unit)
    location = RepoPath(PurePosixPath(unit.resolve().relative_to(checkout.path).as_posix()))
    match unit_kind_of(location):
        case UnitKind.FAMILY:
            return run_family_unit(unit, settings)
        case UnitKind.DATASET:
            return run_dataset_unit(unit, settings)
        case unreachable:
            assert_never(unreachable)
