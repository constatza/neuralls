"""The figure index is derived from cards and must list exactly the uploaded figures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from tests.environment_support import SESSION_ENVIRONMENT

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.figure_scope import FigureScope, RecipeScope
from neuralls.platform.reporting.figure_card import FigureCard, build_figure_card
from neuralls.platform.reporting.figure_formats import FIGURE_FORMATS, FigureFormat, figure_file
from neuralls.platform.reporting.figure_index import (
    ArtifactLocation,
    CardDescribesOtherFigureError,
    FigureCardMissingError,
    FigureIndexEntry,
    FigureIndexEntryFieldsMissingError,
    IncompleteFigureRecordsError,
    IncompleteFigureRecordsReason,
    InvalidFigureIndexError,
    InvalidFigureIndexReason,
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
from neuralls.shared.types import SessionRunId

DIRECTORY = "group_reports"
SPLITS = "splits.toml"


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
        return build_figure_card(
            stem,
            "Title",
            metadata_of(scope),
            session_run_id="session",
            environment=SESSION_ENVIRONMENT,
            notation=notation,
        )

    return build


def _file(run_id: str, stem: str, figure_format: FigureFormat) -> ArtifactLocation:
    return ArtifactLocation(run_id, f"{DIRECTORY}/{figure_file(stem, figure_format)}")


def _figure(run_id: str, stem: str) -> list[ArtifactLocation]:
    return [_file(run_id, stem, figure_format) for figure_format in FIGURE_FORMATS]


def _card(run_id: str, stem: str) -> ArtifactLocation:
    return ArtifactLocation(run_id, f"{DIRECTORY}/{stem}.toml")


def _table(run_id: str, stem: str) -> ArtifactLocation:
    return ArtifactLocation(run_id, f"{DIRECTORY}/{stem}.parquet")


@pytest.fixture
def complete(
    card_of: Callable[[str], FigureCard],
) -> tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]]:
    """Two group figures, one in each of two runs, sharing a stem, each with card and table."""
    uploaded = [
        location
        for run_id in ("root", "child")
        for location in (
            *_figure(run_id, "residual"),
            _card(run_id, "residual"),
            _table(run_id, "residual"),
        )
    ]
    cards = {_card(run_id, "residual"): card_of("residual") for run_id in ("root", "child")}
    return uploaded, cards


def test_index_lists_every_card_with_where_it_is_and_what_it_shows(
    complete: tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]],
) -> None:
    _, cards = complete

    entries = index_of(cards)

    assert {(e.run_id, e.artifact_paths, e.card) for e in entries} == {
        (
            run_id,
            (f"{DIRECTORY}/residual.png",),
            f"{DIRECTORY}/residual.toml",
        )
        for run_id in ("root", "child")
    }
    assert {e.kind for e in entries} == {card.metadata.kind for card in cards.values()}


def test_complete_records_pass_verification(
    complete: tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]],
) -> None:
    uploaded, cards = complete

    verify_figure_records(uploaded, cards, index_of(cards))


def test_a_figure_without_a_card_is_rejected(
    complete: tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]],
) -> None:
    uploaded, cards = complete
    uploaded.extend(_figure("root", "orphan"))

    with pytest.raises(FigureCardMissingError) as error:
        verify_figure_records(uploaded, cards, index_of(cards))
    assert error.value.figure == ArtifactLocation("root", f"{DIRECTORY}/orphan")


type Cards = dict[ArtifactLocation, FigureCard]
type Records = tuple[list[ArtifactLocation], Cards]
type IndexEdit = Callable[[list[ArtifactLocation], Cards], Sequence[FigureIndexEntry]]


def _drop_a_table(uploaded: list[ArtifactLocation], cards: Cards) -> Sequence[FigureIndexEntry]:
    uploaded.remove(_table("child", "residual"))
    return index_of(cards)


def _drop_a_figure(uploaded: list[ArtifactLocation], cards: Cards) -> Sequence[FigureIndexEntry]:
    for location in _figure("child", "residual"):
        uploaded.remove(location)
    return index_of(cards)


def _index_a_ghost(uploaded: list[ArtifactLocation], cards: Cards) -> Sequence[FigureIndexEntry]:
    ghost = replace(index_of(cards)[0], artifact_paths=(f"{DIRECTORY}/ghost.png",))
    return [*index_of(cards), ghost]


def _index_one_figure(uploaded: list[ArtifactLocation], cards: Cards) -> Sequence[FigureIndexEntry]:
    return index_of(cards)[:1]


def _index_other_cards(
    uploaded: list[ArtifactLocation], cards: Cards
) -> Sequence[FigureIndexEntry]:
    return [replace(entry, card=f"{DIRECTORY}/other.toml") for entry in index_of(cards)]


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
    complete: tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]],
    method_metadata_of: Callable[[FigureScope], MethodFigureMetadata],
    scope: RecipeScope,
    notation: NotationPolicy,
) -> None:
    uploaded, cards = complete
    cards[_card("root", "residual")] = build_figure_card(
        "residual",
        "Title",
        method_metadata_of(scope),
        session_run_id=SessionRunId("session"),
        environment=SESSION_ENVIRONMENT,
        notation=notation,
    )

    with pytest.raises(IncompleteFigureRecordsError) as error:
        verify_figure_records(uploaded, cards, index_of(cards))
    assert error.value.reason is IncompleteFigureRecordsReason.TABLES_MISMATCH


def test_a_card_naming_another_file_is_rejected(
    complete: tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]],
    card_of: Callable[[str], FigureCard],
) -> None:
    uploaded, cards = complete
    cards[_card("root", "residual")] = card_of("energy")

    with pytest.raises(CardDescribesOtherFigureError) as error:
        verify_figure_records(uploaded, cards, index_of(cards))
    assert (error.value.card, error.value.described, error.value.figure) == (
        _card("root", "residual"),
        "energy",
        "residual",
    )


def test_index_round_trips_through_toml_without_card_parameters(
    tmp_path: Path,
    complete: tuple[list[ArtifactLocation], dict[ArtifactLocation, FigureCard]],
) -> None:
    _, cards = complete
    entries = index_of(cards)
    path = tmp_path / "figure_index.toml"

    write_figure_index(path, entries, SPLITS)

    assert read_figure_index(path) == entries
    assert all(
        set(entry) == {"run_id", "artifact_paths", "card", "kind", "level", "scope"}
        for entry in index_payload(entries, SPLITS)["figures"]
    )


def test_index_entry_missing_a_field_is_rejected() -> None:
    with pytest.raises(FigureIndexEntryFieldsMissingError) as no_card:
        validate_figure_index(
            {
                "splits": SPLITS,
                "figures": [
                    {
                        "run_id": "r",
                        "artifact_paths": ["a.png"],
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
