"""Comparison and session titles: the dataset a comparison ran on, or several of them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from neuralls.domain.presentation.provenance import DatasetPresentation


@dataclass(frozen=True, slots=True)
class ComparisonScopePresentation:
    """What a comparison ran on."""

    dataset: DatasetPresentation


@dataclass(frozen=True, slots=True)
class CollectionTitle:
    """What a session ran on when its comparisons or assignments have different titles.

    Holds at least two distinct titles, so a one-title session never gets a collection.
    """

    parts: tuple[ComparisonScopePresentation, ...]

    def __post_init__(self) -> None:
        """Require at least two distinct titles."""
        if len(set(self.parts)) != len(self.parts) or len(self.parts) < 2:
            raise ValueError("CollectionTitle requires at least two distinct titles")


type SessionTitle = ComparisonScopePresentation | CollectionTitle
"""A batch session's title: its one shared title, or a collection of different ones."""


def session_title(titles: Sequence[ComparisonScopePresentation]) -> SessionTitle:
    """Collapse the titles of a session's runs into the session's own title.

    Raises:
        ValueError: When the session has no title to compose from.
    """
    distinct = tuple(dict.fromkeys(titles))
    match distinct:
        case ():
            raise ValueError("a session needs at least one title")
        case (only,):
            return only
        case _:
            return CollectionTitle(distinct)
