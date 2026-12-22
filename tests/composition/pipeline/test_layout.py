"""``neuralls stage <unit>`` runs a unit by the kind directory it sits in; a compare or train
unit's place names its case, config and method or assignment."""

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
from neuralls.composition.pipeline.train_stage import TrainTarget
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.shared.types import AssignmentId, PreconditionerName


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("pipeline/units/family/ani-16k.toml", UnitKind.FAMILY),
        ("pipeline/units/dataset/cg10-ani-16k.toml", UnitKind.DATASET),
        ("pipeline/units/compare/ani-64k/default/sa.toml", UnitKind.COMPARE),
        ("pipeline/units/train/ani-64k/default/net.toml", UnitKind.TRAIN),
        ("pipeline/units/eval/ani-64k.toml", UnitPathRejection.UNKNOWN_KIND),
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


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            "pipeline/units/train/ani-64k/default/net.toml",
            TrainTarget(CaseConfigKey("ani-64k", "default"), AssignmentId("net")),
        ),
        ("pipeline/units/train/ani-64k/net.toml", None),
        ("pipeline/units/train/ani-64k/default/net.yaml", None),
        ("pipeline/units/compare/ani-64k/default/net.toml", None),
    ],
)
def test_a_train_unit_place_names_its_target_and_outs(
    path: str, expected: TrainTarget | None
) -> None:
    unit = RepoPath(PurePosixPath(path))
    match expected:
        case TrainTarget():
            target = TrainTarget.of_unit(unit)
            assert (target, target.unit, target.checkpoint, target.fit_record) == (
                expected,
                unit,
                RootedPath(DataRoot.OUTPUT, PurePosixPath("models/ani-64k/default/net/model.ckpt")),
                RepoPath(PurePosixPath("fits/ani-64k/default/net.toml")),
            )
        case None:
            with pytest.raises(UnitPathError) as raised:
                TrainTarget.of_unit(unit)
            assert (raised.value.path, raised.value.reason) == (
                unit,
                UnitPathRejection.NOT_A_TRAIN_UNIT,
            )
