"""A compare or train unit's place under ``pipeline/units`` names its case, config and method or
assignment, and with them the outs its stage writes."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from neuralls.composition.pipeline.compare_stage import CompareTarget
from neuralls.composition.pipeline.layout import UnitPathError, UnitPathRejection
from neuralls.composition.pipeline.train_stage import TrainTarget
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.shared.types import AssignmentId, PreconditionerName


def test_a_compare_unit_place_names_its_target() -> None:
    unit = RepoPath(PurePosixPath("pipeline/units/compare/ani-64k/default/sa.toml"))
    target = CompareTarget.of_unit(unit)

    assert (target, target.unit, target.result.render()) == (
        CompareTarget(CaseConfigKey("ani-64k", "default"), PreconditionerName("sa")),
        unit,
        "results/ani-64k/default/sa",
    )


def test_a_train_unit_place_names_its_target_and_outs() -> None:
    unit = RepoPath(PurePosixPath("pipeline/units/train/ani-64k/default/net.toml"))
    target = TrainTarget.of_unit(unit)

    assert (target, target.unit, target.checkpoint, target.fit_record) == (
        TrainTarget(CaseConfigKey("ani-64k", "default"), AssignmentId("net")),
        unit,
        RootedPath(DataRoot.OUTPUT, PurePosixPath("models/ani-64k/default/net/model.ckpt")),
        RepoPath(PurePosixPath("fits/ani-64k/default/net.toml")),
    )


def test_a_unit_of_another_kind_is_not_a_train_target() -> None:
    unit = RepoPath(PurePosixPath("pipeline/units/compare/ani-64k/default/net.toml"))

    with pytest.raises(UnitPathError) as raised:
        TrainTarget.of_unit(unit)

    assert (raised.value.path, raised.value.reason) == (unit, UnitPathRejection.NOT_A_TRAIN_UNIT)
