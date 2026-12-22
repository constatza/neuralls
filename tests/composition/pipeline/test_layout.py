"""``neuralls stage <unit>`` runs a unit by the kind directory it sits in; a compare unit's place
names its case, config and method."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from neuralls.composition.pipeline.compare_stage import CompareTarget
from neuralls.composition.pipeline.layout import (
    UnitKind,
    UnitPathError,
    UnitPathRejection,
    unit_kind_of,
)
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.shared.types import PreconditionerName


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("pipeline/units/family/ani-16k.toml", UnitKind.FAMILY),
        ("pipeline/units/dataset/cg10-ani-16k.toml", UnitKind.DATASET),
        ("pipeline/units/compare/ani-64k/default/sa.toml", UnitKind.COMPARE),
        ("pipeline/units/train/ani-64k.toml", UnitPathRejection.UNKNOWN_KIND),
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


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            "pipeline/units/compare/ani-64k/default/sa.toml",
            CompareTarget(CaseConfigKey("ani-64k", "default"), PreconditionerName("sa")),
        ),
        ("pipeline/units/compare/ani-64k/sa.toml", None),
        ("pipeline/units/compare/ani-64k/default/sa.yaml", None),
        ("pipeline/units/dataset/ani-64k/default/sa.toml", None),
    ],
)
def test_a_compare_unit_place_names_its_target(path: str, expected: CompareTarget | None) -> None:
    unit = RepoPath(PurePosixPath(path))
    match expected:
        case CompareTarget():
            target = CompareTarget.of_unit(unit)
            assert (target, target.unit, target.result.render()) == (
                expected,
                unit,
                "results/ani-64k/default/sa",
            )
        case None:
            with pytest.raises(UnitPathError) as raised:
                CompareTarget.of_unit(unit)
            assert (raised.value.path, raised.value.reason) == (
                unit,
                UnitPathRejection.NOT_A_COMPARE_UNIT,
            )
