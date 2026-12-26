"""A unit file's header names what runs it; the rest of the file is the operation's config."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.pipeline.stage_runner import UnknownOperationError, run_unit
from neuralls.composition.work import compare as compare_work
from neuralls.domain.pipeline.operation import COMPARE, OperationName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.loaders.case import NoComparisonsError
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import (
    ExperimentUnit,
    InvalidUnitError,
    SharedUnit,
    SubjectUnit,
    UnitFile,
    UnitRejection,
    UnitScope,
    read_unit,
    unit_document,
)

_KEY = CaseConfigKey("ani-64k", "default")


@pytest.mark.parametrize("scope", [SharedUnit(), ExperimentUnit(_KEY), SubjectUnit(_KEY, "sa")])
def test_a_unit_reads_back_as_written(tmp_path: Path, scope: UnitScope) -> None:
    config = {"id": "x", "source": {"matrix_path": "a.mtx"}}
    path = tmp_path / "unit.toml"
    path.write_text(tomli_w.dumps(unit_document(COMPARE, scope, config)), encoding="utf-8")

    assert read_unit(path) == UnitFile(COMPARE, scope, config)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('id = "x"', UnitRejection.NO_OPERATION),
        ('operation = "Not/One"', UnitRejection.MALFORMED_OPERATION),
        ('operation = "compare"\nexperiment = "ani-64k"', UnitRejection.MALFORMED_EXPERIMENT),
        ('operation = "compare"\nsubject = "sa"', UnitRejection.MALFORMED_SUBJECT),
    ],
)
def test_a_stage_refuses_a_file_that_is_no_unit(
    tmp_path: Path, neuralls_settings: NeurallsSettings, text: str, reason: UnitRejection
) -> None:
    path = tmp_path / "unit.toml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(InvalidUnitError) as raised:
        run_unit(path, neuralls_settings)

    assert (raised.value.path, raised.value.reason) == (path, reason)


def test_a_stage_refuses_an_operation_it_does_not_have(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    path = tmp_path / "unit.toml"
    path.write_text('operation = "paper"', encoding="utf-8")

    with pytest.raises(UnknownOperationError) as raised:
        run_unit(path, neuralls_settings)

    assert (raised.value.path, raised.value.operation) == (path, OperationName("paper"))


def test_a_compare_unit_without_a_comparison_is_refused(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    (tmp_path / ".git").mkdir()
    path = tmp_path / "unit.toml"
    config = {"comparison_baseline": {"preconditioners": [{"type": "jacobi"}]}}
    document = unit_document(COMPARE, SubjectUnit(_KEY, "jacobi"), config)
    path.write_text(tomli_w.dumps(document), encoding="utf-8")

    with pytest.raises(NoComparisonsError):
        compare_work.run(path, neuralls_settings)
