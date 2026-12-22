"""The figure index is derived from cards and must list exactly the written figures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
from tests.figure_support import figure_card

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.figure_scope import FigureScope, RecipeScope
from neuralls.platform.reporting.figure_card import FigureCard
from neuralls.platform.reporting.figure_formats import FIGURE_FORMATS, FigureFormat, figure_file
from neuralls.platform.reporting.figure_index import (
    CardDescribesOtherFigureError,
    FigureCardMissingError,
    FigureIndexEntry,
    FigureIndexEntryFieldsMissingError,
    IncompleteFigureRecordsError,
    IncompleteFigureRecordsReason,
    InvalidFigureIndexError,
    InvalidFigureIndexReason,
    ReportFile,
    index_of,
    index_payload,
    read_figure_index,
    validate_figure_index,
    verify_figure_records,
    write_figure_index,
)
from neuralls.platform.reporting.figure_metadata import GroupFigureMetadata, MethodFigureMetadata
from neuralls.shared.rhs_recipe import SinusoidalRecipe
from neuralls.shared.scientific_description.policy import NotationPolicy

DIRECTORY = "group_reports"
SPLITS = "splits.toml"
ROOT = "."
CHILD = "matrix_sets/ds"
SCOPES = (ROOT, CHILD)


@pytest.fixture
def scope(dataset_presentation: DatasetPresentation) -> RecipeScope:
    return RecipeScope(dataset_presentation, SinusoidalRecipe(omega=6.28319))


@pytest.fixture
def card_of(
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
    scope: RecipeScope,
    notation: NotationPolicy,
) -> Callable[[str], FigureCard]:
    def build(stem: str) -> FigureCard:
        return figure_card(stem, "Title", metadata_of(scope), notation)

    return build


def _in(scope: str, name: str) -> ReportFile:
    return ReportFile(PurePosixPath(scope, DIRECTORY, name))


def _file(scope: str, stem: str, figure_format: FigureFormat) -> ReportFile:
    return _in(scope, figure_file(stem, figure_format))


def _figure(scope: str, stem: str) -> list[ReportFile]:
    return [_file(scope, stem, figure_format) for figure_format in FIGURE_FORMATS]


def _card(scope: str, stem: str) -> ReportFile:
    return _in(scope, f"{stem}.toml")


def _table(scope: str, stem: str) -> ReportFile:
    return _in(scope, f"{stem}.parquet")


@pytest.fixture
def complete(
    card_of: Callable[[str], FigureCard],
) -> tuple[list[ReportFile], dict[ReportFile, FigureCard]]:
    """Two group figures, one in each of two scopes, sharing a stem, each with card and table."""
    uploaded = [
        location
        for scope in SCOPES
        for location in (
            *_figure(scope, "residual"),
            _card(scope, "residual"),
            _table(scope, "residual"),
        )
    ]
    cards = {_card(scope, "residual"): card_of("residual") for scope in SCOPES}
    return uploaded, cards


def test_index_lists_every_card_with_where_it_is_and_what_it_shows(
    complete: tuple[list[ReportFile], dict[ReportFile, FigureCard]],
) -> None:
    _, cards = complete

    entries = index_of(cards)

    assert {(e.paths, e.card) for e in entries} == {
        ((str(_file(scope, "residual", FigureFormat.PNG)),), str(_card(scope, "residual")))
        for scope in SCOPES
    }
    assert {e.kind for e in entries} == {card.metadata.kind for card in cards.values()}


def test_complete_records_pass_verification(
    complete: tuple[list[ReportFile], dict[ReportFile, FigureCard]],
) -> None:
    uploaded, cards = complete

    verify_figure_records(uploaded, cards, index_of(cards))


def test_a_figure_without_a_card_is_rejected(
    complete: tuple[list[ReportFile], dict[ReportFile, FigureCard]],
) -> None:
    uploaded, cards = complete
    uploaded.extend(_figure(ROOT, "orphan"))

    with pytest.raises(FigureCardMissingError) as error:
        verify_figure_records(uploaded, cards, index_of(cards))
    assert error.value.figure == _in(ROOT, "orphan")


type Cards = dict[ReportFile, FigureCard]
type Records = tuple[list[ReportFile], Cards]
type IndexEdit = Callable[[list[ReportFile], Cards], Sequence[FigureIndexEntry]]


def _drop_a_table(uploaded: list[ReportFile], cards: Cards) -> Sequence[FigureIndexEntry]:
    uploaded.remove(_table(CHILD, "residual"))
    return index_of(cards)


def _drop_a_figure(uploaded: list[ReportFile], cards: Cards) -> Sequence[FigureIndexEntry]:
    for location in _figure(CHILD, "residual"):
        uploaded.remove(location)
    return index_of(cards)


def _index_a_ghost(uploaded: list[ReportFile], cards: Cards) -> Sequence[FigureIndexEntry]:
    ghost = replace(index_of(cards)[0], paths=(str(_in(ROOT, "ghost.png")),))
    return [*index_of(cards), ghost]


def _index_one_figure(uploaded: list[ReportFile], cards: Cards) -> Sequence[FigureIndexEntry]:
    return index_of(cards)[:1]


def _index_other_cards(uploaded: list[ReportFile], cards: Cards) -> Sequence[FigureIndexEntry]:
    return [replace(entry, card=str(_in(ROOT, "other.toml"))) for entry in index_of(cards)]


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_drop_a_table, IncompleteFigureRecordsReason.MISSING_TABLE),
        (_drop_a_figure, IncompleteFigureRecordsReason.CARD_WITHOUT_FIGURE),
        (_index_a_ghost, IncompleteFigureRecordsReason.INDEX_FIGURES_MISMATCH),
        (_index_one_figure, IncompleteFigureRecordsReason.INDEX_FIGURES_MISMATCH),
        (_index_other_cards, IncompleteFigureRecordsReason.INDEX_ENTRY_CARD_MISMATCH),
    ],
    ids=[
        "group-figure-without-its-table",
        "card-without-its-figure",
        "index-entry-without-a-figure",
        "figure-missing-from-the-index",
        "index-entry-naming-a-different-card",
    ],
)
def test_incomplete_figure_records_are_rejected_with_their_reason(
    complete: Records,
    mutate: IndexEdit,
    reason: IncompleteFigureRecordsReason,
) -> None:
    uploaded, cards = complete
    entries = mutate(uploaded, cards)

    with pytest.raises(IncompleteFigureRecordsError) as error:
        verify_figure_records(uploaded, cards, entries)
    assert error.value.reason is reason


def test_a_table_beside_a_history_figure_is_rejected(
    complete: tuple[list[ReportFile], dict[ReportFile, FigureCard]],
    method_metadata_of: Callable[[FigureScope], MethodFigureMetadata],
    scope: RecipeScope,
    notation: NotationPolicy,
) -> None:
    uploaded, cards = complete
    cards[_card(ROOT, "residual")] = figure_card(
        "residual", "Title", method_metadata_of(scope), notation
    )

    with pytest.raises(IncompleteFigureRecordsError) as error:
        verify_figure_records(uploaded, cards, index_of(cards))
    assert error.value.reason is IncompleteFigureRecordsReason.TABLES_MISMATCH


def test_a_card_naming_another_file_is_rejected(
    complete: tuple[list[ReportFile], dict[ReportFile, FigureCard]],
    card_of: Callable[[str], FigureCard],
) -> None:
    uploaded, cards = complete
    cards[_card(ROOT, "residual")] = card_of("energy")

    with pytest.raises(CardDescribesOtherFigureError) as error:
        verify_figure_records(uploaded, cards, index_of(cards))
    assert (error.value.card, error.value.described, error.value.figure) == (
        _card(ROOT, "residual"),
        "energy",
        "residual",
    )


def test_index_round_trips_through_toml_without_card_parameters(
    tmp_path: Path,
    complete: tuple[list[ReportFile], dict[ReportFile, FigureCard]],
) -> None:
    _, cards = complete
    entries = index_of(cards)
    path = tmp_path / "figure_index.toml"

    write_figure_index(path, entries, SPLITS)

    assert read_figure_index(path) == entries
    assert all(
        set(entry) == {"paths", "card", "kind", "level", "scope"}
        for entry in index_payload(entries, SPLITS)["figures"]
    )


def test_index_entry_missing_a_field_is_rejected() -> None:
    with pytest.raises(FigureIndexEntryFieldsMissingError) as no_card:
        validate_figure_index(
            {
                "splits": SPLITS,
                "figures": [
                    {
                        "paths": ["a.png"],
                        "kind": "k",
                        "level": "l",
                        "scope": "s",
                    }
                ],
            }
        )
    assert no_card.value.reason is InvalidFigureIndexReason.ENTRY_MISSING_FIELDS
    assert no_card.value.missing == ("card",)


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"splits": SPLITS}, InvalidFigureIndexReason.NO_FIGURES_ARRAY),
        ({"figures": []}, InvalidFigureIndexReason.NO_SPLIT_CITATION),
    ],
    ids=["no-figures-array", "no-split-citation"],
)
def test_an_index_without_its_figures_or_split_citation_is_rejected(
    payload: dict[str, object], reason: InvalidFigureIndexReason
) -> None:
    with pytest.raises(InvalidFigureIndexError) as error:
        validate_figure_index(payload)
    assert error.value.reason is reason
