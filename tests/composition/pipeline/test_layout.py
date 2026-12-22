"""``neuralls stage <unit>`` runs a unit by the kind directory it sits in."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from neuralls.composition.pipeline.layout import (
    UnitKind,
    UnitPathError,
    UnitPathRejection,
    unit_kind_of,
)
from neuralls.domain.pipeline.paths import RepoPath


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("pipeline/units/family/ani-16k.toml", UnitKind.FAMILY),
        ("pipeline/units/dataset/cg10-ani-16k.toml", UnitKind.DATASET),
        ("pipeline/units/compare/ani-64k.toml", UnitPathRejection.UNKNOWN_KIND),
        ("pipeline/units/dataset", UnitPathRejection.NOT_UNDER_UNITS),
        ("configs/families/ani-16k.toml", UnitPathRejection.NOT_UNDER_UNITS),
    ],
)
def test_unit_kind_is_the_directory_under_pipeline_units(
    path: str, expected: UnitKind | UnitPathRejection
) -> None:
    unit = RepoPath(PurePosixPath(path))
    match expected:
        case UnitKind():
            assert unit_kind_of(unit) == expected
        case UnitPathRejection():
            with pytest.raises(UnitPathError) as raised:
                unit_kind_of(unit)
            assert (raised.value.path, raised.value.reason) == (unit, expected)
