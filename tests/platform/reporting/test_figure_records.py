"""A tabled figure is recorded with a card that names the table stored beside it."""

from __future__ import annotations

import tomllib
from pathlib import Path, PurePosixPath

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from tests.environment_support import SESSION_MACHINE
from tests.figure_support import no_offline_cost
from tests.platform.conftest import SPLIT_DIGEST

from neuralls.domain.solver.models.group_outcomes import RecipeProfileReport
from neuralls.domain.solver.models.group_presentation import GroupPresentation
from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.platform.reporting.figure_card import card_name
from neuralls.platform.reporting.figure_formats import FigureTarget, figure_files
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.figure_metadata import (
    FigureKind,
    StagedFigure,
    StagedTabledFigure,
    TableKind,
)
from neuralls.platform.reporting.figure_planning import figure_plans
from neuralls.platform.reporting.figure_records import FigureRecorder
from neuralls.platform.reporting.figure_summaries import figure_summaries
from neuralls.platform.reporting.figure_table import InvalidFigureTableError, identified_table
from neuralls.platform.reporting.split_records import SPLITS_FILE
from neuralls.platform.reporting.table_identity import GroupIdentity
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
    profile_identity: GroupIdentity,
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

    recorder.record(
        GROUP_DIRECTORY, StagedTabledFigure(StagedFigure(plan, target), table, profile_identity)
    )
    recorder.write_index((), ())

    group = recorder.root / GROUP_DIRECTORY
    card = tomllib.loads((group / card_name(plan.stem)).read_text(encoding="utf-8"))
    name = str(card["table"])
    stored, columns = identified_table(table, TableKind.SERIES, profile_identity)
    assert_frame_equal(pl.read_parquet(group / name), stored)
    index = tomllib.loads((recorder.root / FIGURE_INDEX_FILE).read_text(encoding="utf-8"))
    assert index["tables"] == [
        {
            "path": (GROUP_DIRECTORY / name).as_posix(),
            "kind": "series",
            "method": "method",
            "matrix_set": "matrix_set",
            "rhs_class": "rhs_class",
            "counts": [],
            "facts": {
                "family": {"type": "text"},
                "threshold": {"type": "decimal", "fact": "threshold", "symbol": "θ"},
                "rank": {"type": "integer", "fact": "rank", "symbol": "c"},
                "fit_data": {"type": "text"},
                "fit_data_iteration_count": {
                    "type": "integer",
                    "fact": "iteration_count",
                    "symbol": "k",
                },
                "fit_data_sample_count": {
                    "type": "integer",
                    "fact": "sample_count",
                    "symbol": "N",
                },
            },
            "reference_facts": {},
        }
    ]
    assert columns.facts == profile_identity.facts.columns
    assert card["files"] == list(figure_files(plan.stem))
    assert {path.name for path in group.iterdir()} == {*card["files"], card_name(plan.stem), name}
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
    profile_identity: GroupIdentity,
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
        recorder.record(
            GROUP_DIRECTORY,
            StagedTabledFigure(StagedFigure(plan, target), other_kind, profile_identity),
        )


def test_the_index_cites_the_split_records_written_to_the_report_root(
    recorder: FigureRecorder,
    split_records: tuple[DatasetSplitRecord, ...],
) -> None:
    recorder.write_index(split_records, ())

    assert tomllib.loads((recorder.root / SPLITS_FILE).read_text(encoding="utf-8")) == {
        "datasets": {
            "single": {
                "split_digest": SPLIT_DIGEST,
                "train_rows": 8,
                "validation_rows": 1,
                "test_rows": 1,
                "fit_matrix_ids": [0],
                "test_matrix_ids": [0],
                "separation": "single_matrix_shared",
                "shared_matrix_id": 0,
            },
            "many": {
                "split_digest": SPLIT_DIGEST,
                "train_rows": 8,
                "validation_rows": 0,
                "test_rows": 2,
                "fit_matrix_ids": [0, 1],
                "test_matrix_ids": [2],
                "separation": "matrix_disjoint",
            },
        }
    }
    assert tomllib.loads((recorder.root / FIGURE_INDEX_FILE).read_text(encoding="utf-8")) == {
        "splits": SPLITS_FILE,
        "figures": [],
        "tables": [],
    }
