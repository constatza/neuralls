"""A tabled figure is recorded with a card that names the table stored beside it."""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from tests.environment_support import SESSION_MACHINE
from tests.figure_support import no_offline_cost

from neuralls.domain.solver.models.group_outcomes import RecipeProfileReport
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.reporting.figure_card import card_name, decode_figure_card
from neuralls.platform.reporting.figure_formats import FigureTarget, figure_files
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.figure_metadata import (
    FigureKind,
    SiblingTable,
    StagedFigure,
    StagedTabledFigure,
)
from neuralls.platform.reporting.figure_planning import figure_plans
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.figure_summaries import figure_summaries
from neuralls.platform.reporting.figure_table import InvalidFigureTableError
from neuralls.platform.reporting.split_records import SPLITS_FILE, encode_split_records
from neuralls.shared.scientific_description.policy import NotationPolicy

GROUP_DIRECTORY = PurePosixPath("group_reports")


def _written_target(directory: Path, stem: str) -> FigureTarget:
    """A target whose files exist, as the figure writer leaves them (empty: images are not tested)."""
    target = FigureTarget(directory, stem)
    for path in target.paths:
        path.write_bytes(b"")
    return target


@pytest.fixture
def recorder(tmp_path: Path, notation: NotationPolicy) -> FigureRecorder:
    (tmp_path / "report").mkdir()
    (tmp_path / "drawn").mkdir()
    return FigureRecorder(tmp_path / "report", notation, SESSION_MACHINE)


def test_the_table_beside_a_figure_is_the_one_its_card_names(
    tmp_path: Path,
    recorder: FigureRecorder,
    profile_report: RecipeProfileReport,
    repeated_timing_presentation: GroupPresentation,
) -> None:
    plan = next(
        plan
        for plan in figure_plans(profile_report, repeated_timing_presentation, "key", {})
        if plan.metadata.kind is FigureKind.ECDF_TIME
        and plan.metadata.metric is MetricId.ONLINE_AMORTIZED_S
    )
    table = figure_summaries(profile_report, no_offline_cost(profile_report))[
        "ecdf_online_amortized"
    ]
    target = _written_target(tmp_path / "drawn", plan.stem)

    recorder.record(GROUP_DIRECTORY, StagedTabledFigure(StagedFigure(plan, target), table))
    recorder.write_index(())

    group = recorder.root / GROUP_DIRECTORY
    card = decode_figure_card(
        tomllib.loads((group / card_name(plan.stem)).read_text(encoding="utf-8"))
    )
    match card.table:
        case SiblingTable(name=name):
            stored = pl.read_parquet(group / name)
        case unreachable:
            raise AssertionError(
                f"a group figure card must name a sibling table, not {unreachable}"
            )
    assert_frame_equal(stored, table)
    assert card.files == figure_files(plan.stem)
    assert {path.name for path in group.iterdir()} == {*card.files, card_name(plan.stem), name}
    assert {path.name for path in recorder.root.iterdir()} == {
        GROUP_DIRECTORY.name,
        FIGURE_INDEX_FILE,
        SPLITS_FILE,
    }


def test_a_table_of_another_kind_than_the_cards_is_not_recorded(
    tmp_path: Path,
    recorder: FigureRecorder,
    profile_report: RecipeProfileReport,
    repeated_timing_presentation: GroupPresentation,
) -> None:
    plan = next(
        plan
        for plan in figure_plans(profile_report, repeated_timing_presentation, "key", {})
        if plan.metadata.kind is FigureKind.ECDF_ITERATIONS
    )
    target = _written_target(tmp_path / "drawn", plan.stem)
    other_kind = figure_summaries(profile_report, no_offline_cost(profile_report))[
        "workload_solve_bars"
    ]

    with pytest.raises(InvalidFigureTableError):
        recorder.record(GROUP_DIRECTORY, StagedTabledFigure(StagedFigure(plan, target), other_kind))


def test_the_index_cites_the_split_records_written_to_the_report_root(
    recorder: FigureRecorder,
    split_records: tuple[DatasetSplitRecord, ...],
) -> None:
    recorder.write_index(split_records)

    assert (recorder.root / SPLITS_FILE).read_bytes() == encode_split_records(split_records)
    assert tomllib.loads((recorder.root / FIGURE_INDEX_FILE).read_text(encoding="utf-8")) == {
        "splits": SPLITS_FILE,
        "figures": [],
    }
