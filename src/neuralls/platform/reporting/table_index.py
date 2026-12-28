"""What an index states of one stored table: where it is, its kind and its identity columns.

Apart from the index writer, so a module that writes tables names their entries without
importing the figure cards the index is derived from.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from neuralls.platform.reporting.figure_metadata import TableKind
from neuralls.platform.reporting.table_identity import TableColumns


class RootTableKind(StrEnum):
    """The tables stored at the root of a report or of an analysis, beside the index.

    ``SYSTEMS`` is a report's systems view; the three others are the series, slopes and
    break-evens of a scaling analysis. No value is one of `TableKind`'s, so a kind names one
    schema in every index.
    """

    SYSTEMS = "systems"
    SCALING_SERIES = "scaling_series"
    SCALING_SLOPES = "scaling_slopes"
    SCALING_BREAKEVEN = "scaling_breakeven"


type IndexedTableKind = TableKind | RootTableKind
"""What the rows of an indexed table are."""


@dataclass(frozen=True, slots=True)
class TableIndexEntry:
    """Where one stored table is, what it holds and which of its columns hold its identity.

    Attributes:
        path: The table, relative to the root directory the index lies in.
        kind: What its rows are.
        columns: Its identity columns, so a reader finds them without opening the table.
    """

    path: str
    kind: IndexedTableKind
    columns: TableColumns
