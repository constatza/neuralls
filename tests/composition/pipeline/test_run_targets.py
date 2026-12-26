"""An address of ``neuralls run`` selects the rendered files and stages it names."""

from __future__ import annotations

import pytest

from neuralls.composition.pipeline.run_targets import (
    NoMatchingStageError,
    StagesByFile,
    UnknownAddressError,
    run_targets,
)
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import DATA_FILE, experiment_file

ONE = "pipeline/experiments/toy/one/dvc.yaml"
DATA = "pipeline/data/dvc.yaml"


@pytest.fixture
def files() -> StagesByFile:
    """The data file and experiments ``toy/one`` (two methods) and ``toy/two`` (none)."""
    return {
        DATA_FILE: (StageName("dataset-toy"),),
        experiment_file(CaseConfigKey("toy", "one")): (
            StageName("compare-cg"),
            StageName("compare-sa"),
            StageName("report"),
        ),
        experiment_file(CaseConfigKey("toy", "two")): (StageName("report"),),
    }


@pytest.mark.parametrize(
    ("address", "targets"),
    [
        (
            "toy/one",
            {f"{ONE}:*": ("toy/one:compare-cg", "toy/one:compare-sa", "toy/one:report")},
        ),
        ("toy/one:compare-s*", {f"{ONE}:compare-s*": ("toy/one:compare-sa",)}),
        ("data", {f"{DATA}:*": ("data:dataset-toy",)}),
        (
            "all:report",
            {
                f"{ONE}:report": ("toy/one:report",),
                "pipeline/experiments/toy/two/dvc.yaml:report": ("toy/two:report",),
            },
        ),
    ],
)
def test_an_address_selects_its_stages(
    files: StagesByFile, address: str, targets: dict[str, tuple[str, ...]]
) -> None:
    selected = run_targets(address, files)
    assert {target.dvc_target(): target.stage_addresses() for target in selected} == targets


def test_an_address_that_selects_nothing_names_the_valid_choices(files: StagesByFile) -> None:
    with pytest.raises(UnknownAddressError) as unknown:
        run_targets("toy/three:report", files)
    assert (unknown.value.address, unknown.value.known) == (
        "toy/three",
        ("all", "data", "toy/one", "toy/two"),
    )

    with pytest.raises(NoMatchingStageError) as unmatched:
        run_targets("toy/one:train-*", files)
    assert (unmatched.value.address, unmatched.value.pattern, unmatched.value.stages) == (
        "toy/one",
        "train-*",
        ("compare-cg", "compare-sa", "report"),
    )
