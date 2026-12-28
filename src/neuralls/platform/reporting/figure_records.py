"""Each report figure's card and table beside its files, and the index of every figure."""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import assert_never

from neuralls.domain.solver.models.split_record import DatasetSplitRecord
from neuralls.platform.reporting.figure_card import (
    FigureCard,
    build_figure_card,
    card_name,
    write_figure_card,
)
from neuralls.platform.reporting.figure_index import (
    FIGURE_INDEX_FILE,
    FigureIndexEntry,
    ReportFile,
    index_of,
    verify_figure_records,
    write_analysis_index,
    write_figure_index,
)
from neuralls.platform.reporting.figure_metadata import (
    NoTable,
    SharedTable,
    SiblingTable,
    StagedFigure,
    StagedTabledFigure,
    UploadableFigure,
    collision_key,
)
from neuralls.platform.reporting.figure_table import identified_table, write_group_table
from neuralls.platform.reporting.split_records import SPLITS_FILE, encode_split_records
from neuralls.platform.reporting.table_index import TableIndexEntry
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.scientific_description.policy import NotationPolicy


class DuplicateFigureNameError(ValueError):
    """Two figures of one directory would share a file name once made filesystem-safe."""


@dataclass(slots=True)
class FigureRecorder:
    """Places each figure's files under the report's ``root`` with its card and plotted table.

    A figure may be drawn anywhere; its files are copied into the report directory that holds
    it unless they were drawn there. File stems only need to be unique inside one directory;
    the recorder rejects a stem that collides with another in the same directory.
    ``write_index`` checks that every figure has its card and writes the index of all figures
    into ``root``.
    """

    root: Path
    notation: NotationPolicy
    machine: MachineEnvironment
    _taken: dict[PurePosixPath, set[str]] = field(default_factory=dict)
    _written: list[ReportFile] = field(default_factory=list)
    _cards: dict[ReportFile, FigureCard] = field(default_factory=dict)
    _tables: list[TableIndexEntry] = field(default_factory=list)

    def directory(self, relative: PurePosixPath) -> Path:
        """The report directory ``relative`` to the root, created on first request."""
        path = self.root.joinpath(*relative.parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def check_free(self, directory: PurePosixPath, stems: Iterable[str]) -> None:
        """Reject stems that collide with each other or with a figure already in ``directory``."""
        seen = set(self._taken.get(directory, ()))
        for stem in stems:
            key = collision_key(stem)
            if key in seen:
                raise DuplicateFigureNameError(f"duplicate or colliding figure stem: {stem}")
            seen.add(key)

    def record(self, directory: PurePosixPath, figure: UploadableFigure) -> None:
        """Place a figure in ``directory`` with its card and, for a tabled figure, its table.

        The card decides whether the figure has a table; a mismatch with the figure's type
        is a caller error.
        """
        match figure:
            case StagedFigure() as staged:
                card = self._record_with_card(directory, staged)
                match card.table:
                    case NoTable() | SharedTable():
                        pass
                    case SiblingTable():
                        raise ValueError(f"figure {staged.plan.stem} needs its plotted table")
                    case unreachable:
                        assert_never(unreachable)
            case StagedTabledFigure(figure=staged, table=table, identity=identity):
                card = self._record_with_card(directory, staged)
                match card.table:
                    case SiblingTable(name=name, kind=kind):
                        stored, columns = identified_table(table, kind, identity)
                        write_group_table(self.directory(directory) / name, stored)
                        location = ReportFile(directory / name)
                        self._written.append(location)
                        self._tables.append(TableIndexEntry(str(location), kind, columns))
                    case NoTable() | SharedTable():
                        raise ValueError(
                            f"figure {staged.plan.stem} has no plotted table of its own"
                        )
                    case unreachable:
                        assert_never(unreachable)
            case unreachable:
                assert_never(unreachable)

    def _record_with_card(self, directory: PurePosixPath, staged: StagedFigure) -> FigureCard:
        stem = staged.plan.stem
        self.check_free(directory, [stem])
        card = build_figure_card(
            stem,
            staged.plan.title,
            staged.plan.metadata,
            environment=self.machine,
            notation=self.notation,
        )
        target_dir = self.directory(directory)
        write_figure_card(target_dir / card_name(stem), card)
        for path in staged.target.paths:
            placed = target_dir / path.name
            if path.resolve() != placed.resolve():
                shutil.copyfile(path, placed)
        self._taken.setdefault(directory, set()).add(collision_key(stem))
        card_location = ReportFile(directory / card_name(stem))
        self._written.extend(ReportFile(directory / name) for name in card.files)
        self._written.append(card_location)
        self._cards[card_location] = card
        return card

    def write_index(
        self, split_records: Sequence[DatasetSplitRecord], root_tables: Sequence[TableIndexEntry]
    ) -> tuple[FigureIndexEntry, ...]:
        """Check every figure has its card, then write the split records and the index citing them.

        The index lists every group figure's table and ``root_tables``, the tables written at
        the report root beside it, each with its identity columns.
        """
        index = self._verified_index()
        root = self.directory(PurePosixPath("."))
        (root / SPLITS_FILE).write_bytes(encode_split_records(split_records))
        write_figure_index(
            root / FIGURE_INDEX_FILE, index, (*self._tables, *root_tables), SPLITS_FILE
        )
        return index

    def write_analysis_index(
        self, root_tables: Sequence[TableIndexEntry]
    ) -> tuple[FigureIndexEntry, ...]:
        """Check every figure has its card, then write the index of an analysis.

        It lists ``root_tables``, the tables written at the analysis's root beside it.
        """
        index = self._verified_index()
        write_analysis_index(
            self.directory(PurePosixPath(".")) / FIGURE_INDEX_FILE, index, root_tables
        )
        return index

    def _verified_index(self) -> tuple[FigureIndexEntry, ...]:
        index = index_of(self._cards)
        verify_figure_records(self._written, self._cards, index)
        return index
