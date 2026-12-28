"""The figure index: one root document locating every figure of a report tree.

The index is derived from the figure cards and holds only where each figure lives, relative to
the report's root directory, and what it is; every parameter stays in the card. It is never
edited by hand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, assert_never

import tomli_w

from neuralls.domain.presentation.fact_columns import (
    FactColumn,
    MethodColumn,
    NameColumn,
    column_type,
)
from neuralls.domain.solver.reporting.report_levels import ReportLevelName
from neuralls.platform.reporting.figure_card import FigureCard, card_name
from neuralls.platform.reporting.figure_formats import split_figure_file
from neuralls.platform.reporting.figure_metadata import (
    TABLE_SUFFIX,
    FigureKind,
    NoTable,
    SharedTable,
    SiblingTable,
)
from neuralls.platform.reporting.table_identity import (
    AcrossMatrixSets,
    OneMatrixSet,
    ScopeColumns,
)
from neuralls.platform.reporting.table_index import TableIndexEntry
from neuralls.shared.errors import ReasonedError

FIGURE_INDEX_FILE = "figure_index.toml"


class IncompleteFigureRecordsReason(StrEnum):
    """Which pair of written figures, cards, tables and index entries disagrees."""

    MISSING_TABLE = "missing_table"
    MISSING_CARD = "missing_card"
    CARD_DESCRIBES_OTHER_FIGURE = "card_describes_other_figure"
    MISSING_FILES = "missing_files"
    TABLES_MISMATCH = "tables_mismatch"
    CARD_WITHOUT_FIGURE = "card_without_figure"
    INDEX_FIGURES_MISMATCH = "index_figures_mismatch"
    INDEX_ENTRY_CARD_MISMATCH = "index_entry_card_mismatch"


class IncompleteFigureRecordsError(ReasonedError[IncompleteFigureRecordsReason], RuntimeError):
    """Written figures, their cards and the index do not describe the same set of figures."""


class FigureFilesMissingError(IncompleteFigureRecordsError):
    """A figure card lists sibling files that were not written.

    Attributes:
        missing: The names that are absent, in the order the message lists them.
    """

    def __init__(self, detail: str, missing: tuple[str, ...]) -> None:
        super().__init__(IncompleteFigureRecordsReason.MISSING_FILES, detail)
        self.missing = missing

    def _constructor_args(self) -> tuple[object, ...]:
        return (self.detail, self.missing)


class FigureCardMissingError(IncompleteFigureRecordsError):
    """A written figure has no written card beside it.

    Attributes:
        figure: The figure without a card.
    """

    def __init__(self, figure: ReportFile) -> None:
        super().__init__(IncompleteFigureRecordsReason.MISSING_CARD, f"figure {figure} has no card")
        self.figure = figure

    def _constructor_args(self) -> tuple[object, ...]:
        return (self.figure,)


class CardDescribesOtherFigureError(IncompleteFigureRecordsError):
    """The card beside a figure describes a figure of another name.

    Attributes:
        card: The card at fault.
        described: The figure stem the card names.
        figure: The figure name the card sits beside.
    """

    def __init__(self, card: ReportFile, described: str, figure: str) -> None:
        super().__init__(
            IncompleteFigureRecordsReason.CARD_DESCRIBES_OTHER_FIGURE,
            f"card {card} describes {described}, not {figure}",
        )
        self.card = card
        self.described = described
        self.figure = figure

    def _constructor_args(self) -> tuple[object, ...]:
        return (self.card, self.described, self.figure)


@dataclass(frozen=True, slots=True)
class ReportFile:
    """A file of a report tree, by its path relative to the report's root directory."""

    path: PurePosixPath

    def __str__(self) -> str:
        """The path as the index writes it, relative to the report root."""
        return self.path.as_posix()

    @property
    def name(self) -> str:
        """The file name."""
        return self.path.name

    def sibling(self, name: str) -> ReportFile:
        """The file ``name`` in the same directory."""
        return ReportFile(self.path.with_name(name))


@dataclass(frozen=True, slots=True)
class FigureIndexEntry:
    """Where one figure's files and its card are, and what the figure is.

    Attributes:
        paths: The figure's files, one per figure format, relative to the report root.
        card: The figure's card, relative to the report root.
        kind: What the figure draws.
        level: The report level of its scope.
        scope: Its scope as plain text.
    """

    paths: tuple[str, ...]
    card: str
    kind: FigureKind
    level: ReportLevelName
    scope: str


def index_of(cards: Mapping[ReportFile, FigureCard]) -> tuple[FigureIndexEntry, ...]:
    """One entry per card, in a deterministic order, locating the files each card names."""
    entries = [
        FigureIndexEntry(
            paths=tuple(str(location.sibling(name)) for name in card.files),
            card=str(location),
            kind=card.metadata.kind,
            level=card.metadata.report_level,
            scope=card.scope_display,
        )
        for location, card in cards.items()
    ]
    return tuple(sorted(entries, key=lambda entry: (entry.level.value, entry.scope, entry.card)))


def _verify_table(figure: ReportFile, card: FigureCard, written: set[ReportFile]) -> None:
    match card.table:
        case SiblingTable(name=name):
            if figure.sibling(name) not in written:
                raise IncompleteFigureRecordsError(
                    IncompleteFigureRecordsReason.MISSING_TABLE,
                    f"figure {figure} has no table",
                )
        case SharedTable() | NoTable():
            pass
        case unreachable:
            assert_never(unreachable)


def verify_figure_records(
    written: Sequence[ReportFile],
    cards: Mapping[ReportFile, FigureCard],
    index: Sequence[FigureIndexEntry],
) -> None:
    """Raise unless every written figure has its card and the index lists exactly those figures.

    A figure is complete when every one of its format files was written and a card with the
    same stem sits in the same directory and names the figure's own stem. A card without
    its figure, or an index entry whose files are not its card's, is as much a bug as a figure
    without a card.
    """
    written_set = set(written)
    files = {location for location in written if split_figure_file(location.name) is not None}
    figures = {
        location.sibling(split[0])
        for location in files
        if (split := split_figure_file(location.name)) is not None
    }
    for figure in sorted(figures, key=str):
        card_location = figure.sibling(card_name(figure.name))
        card = cards.get(card_location)
        if card is None or card_location not in written_set:
            raise FigureCardMissingError(figure)
        if card.stem != figure.name:
            raise CardDescribesOtherFigureError(card_location, card.stem, figure.name)
        missing = [name for name in card.files if figure.sibling(name) not in files]
        if missing:
            raise FigureFilesMissingError(
                f"figure {figure} is missing files: {', '.join(missing)}",
                tuple(missing),
            )
        _verify_table(figure, card, written_set)
    tables = {location for location in written if location.name.endswith(TABLE_SUFFIX)}
    expected_tables = {
        card_location.sibling(table.name)
        for card_location, card in cards.items()
        if isinstance(table := card.table, SiblingTable)
    }
    if tables != expected_tables:
        raise IncompleteFigureRecordsError(
            IncompleteFigureRecordsReason.TABLES_MISMATCH,
            "the written tables are not exactly the group figures'",
        )
    for card_location, card in cards.items():
        if card_location.sibling(card.stem) not in figures:
            raise IncompleteFigureRecordsError(
                IncompleteFigureRecordsReason.CARD_WITHOUT_FIGURE,
                f"card {card_location} has no written figure {card.stem}",
            )
    indexed = [ReportFile(PurePosixPath(path)) for entry in index for path in entry.paths]
    if len(set(indexed)) != len(indexed) or set(indexed) != files:
        raise IncompleteFigureRecordsError(
            IncompleteFigureRecordsReason.INDEX_FIGURES_MISMATCH,
            "the figure index does not list exactly the figures",
        )
    for entry in index:
        card_location = ReportFile(PurePosixPath(entry.card))
        card = cards.get(card_location)
        if card is None or entry.paths != tuple(
            str(card_location.sibling(name)) for name in card.files
        ):
            raise IncompleteFigureRecordsError(
                IncompleteFigureRecordsReason.INDEX_ENTRY_CARD_MISMATCH,
                f"index entry names card {entry.card}, which does not describe its files "
                f"{', '.join(entry.paths)}",
            )


def _figure_entries(entries: Sequence[FigureIndexEntry]) -> list[dict[str, Any]]:
    return [
        {
            "paths": list(entry.paths),
            "card": entry.card,
            "kind": entry.kind.value,
            "level": entry.level.value,
            "scope": entry.scope,
        }
        for entry in entries
    ]


def _column_entry(column: MethodColumn) -> dict[str, str]:
    """What a reader needs of one identifying column: its type and, for a fact, key and symbol."""
    held = {"type": column_type(column).value}
    match column:
        case NameColumn():
            return held
        case FactColumn(fact=fact, symbol=symbol):
            return {**held, "fact": fact.value, "symbol": symbol}
        case unreachable:
            assert_never(unreachable)


def _fact_entries(columns: Sequence[MethodColumn]) -> dict[str, dict[str, str]]:
    return {column.name: _column_entry(column) for column in columns}


def _scope_entry(scope: ScopeColumns) -> dict[str, str]:
    match scope:
        case OneMatrixSet(matrix_set=matrix_set, rhs_class=rhs_class):
            return {"matrix_set": matrix_set, "rhs_class": rhs_class}
        case AcrossMatrixSets(rhs_class=rhs_class):
            return {"rhs_class": rhs_class}
        case unreachable:
            assert_never(unreachable)


def _table_entries(tables: Sequence[TableIndexEntry]) -> list[dict[str, Any]]:
    """One entry per table: the names of its identity columns, each fact with type and symbol.

    A table whose rows span several matrix sets has no ``matrix_set``.
    """
    return [
        {
            "path": table.path,
            "kind": table.kind.value,
            "method": table.columns.method,
            **_scope_entry(table.columns.scope),
            "counts": list(table.columns.counts),
            "facts": _fact_entries(table.columns.facts),
            "reference_facts": _fact_entries(table.columns.reference_facts),
        }
        for table in sorted(tables, key=lambda table: table.path)
    ]


def index_payload(
    entries: Sequence[FigureIndexEntry], tables: Sequence[TableIndexEntry], splits_file: str
) -> dict[str, Any]:
    """The index as TOML-ready data; ``splits_file`` names the split records beside it."""
    return {
        "splits": splits_file,
        "figures": _figure_entries(entries),
        "tables": _table_entries(tables),
    }


def analysis_index_payload(
    entries: Sequence[FigureIndexEntry], tables: Sequence[TableIndexEntry]
) -> dict[str, Any]:
    """The index of an analysis over several reports, which cites no split records.

    Each point's report, cited by the cards, holds the split its systems were held out by.
    """
    return {"figures": _figure_entries(entries), "tables": _table_entries(tables)}


def write_figure_index(
    path: Path,
    entries: Sequence[FigureIndexEntry],
    tables: Sequence[TableIndexEntry],
    splits_file: str,
) -> None:
    """Write the index as TOML, citing the split records stored beside it."""
    path.write_bytes(tomli_w.dumps(index_payload(entries, tables, splits_file)).encode("utf-8"))


def write_analysis_index(
    path: Path, entries: Sequence[FigureIndexEntry], tables: Sequence[TableIndexEntry]
) -> None:
    """Write the index of an analysis's figures and tables as TOML."""
    path.write_bytes(tomli_w.dumps(analysis_index_payload(entries, tables)).encode("utf-8"))
