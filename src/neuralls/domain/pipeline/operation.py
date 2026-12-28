"""Names of pipeline operations, and of the subjects their stages and outs are keyed by.

An operation is one kind of stage: its name is the first word of its stages' names, the
``operation`` key of its units, its code file's stem and the directory its results lie under.
A subject is what one stage of it works on, such as a compared method, and is one path segment
in the unit's and the outs' paths.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Final

_OPERATION_PATTERN: Final = re.compile(r"[a-z][a-z0-9_]*")
_NOT_SUBJECT_CHARACTERS: Final = re.compile(r"[^A-Za-z0-9_.-]")

SUBJECT_LIMIT: Final = 96
"""Longest subject segment, in characters.

A result directory ``results/<case>/<config>/compare/<subject>`` with a 50-character
``<case>/<config>`` then leaves room, under Windows' 260-character path limit, for the checkout's
prefix, the longest result file and the suffix of DVC's temporary copy (`path_budget`).
"""

_HASH_LENGTH: Final = 10
_HASH_SEPARATOR: Final = "-"


class OperationNameError(ValueError):
    """Text that is not an operation name.

    Attributes:
        text: The rejected text.
    """

    def __init__(self, text: str) -> None:
        super().__init__(f"Operation name {text!r} must match [a-z][a-z0-9_]*.")
        self.text = text


@dataclass(frozen=True, slots=True)
class OperationName:
    """The name of one kind of stage: a lowercase identifier.

    Raises:
        OperationNameError: When ``value`` is not one.
    """

    value: str

    def __post_init__(self) -> None:
        """Reject text that is not a lowercase identifier."""
        if _OPERATION_PATTERN.fullmatch(self.value) is None:
            raise OperationNameError(self.value)


FAMILY: Final = OperationName("family")
DATASET: Final = OperationName("dataset")
TRAIN: Final = OperationName("train")
COMPARE: Final = OperationName("compare")
REPORT: Final = OperationName("report")
SCALING: Final = OperationName("scaling")


class SubjectNameError(ValueError):
    """Text that cannot name a stage's subject as one path segment.

    Attributes:
        text: The rejected text.
    """

    def __init__(self, text: str) -> None:
        super().__init__(
            f"Subject {text!r} must be non-empty letters, digits, '_', '.' and '-', "
            "and neither '.' nor '..'."
        )
        self.text = text


def subject_segment(name: str) -> str:
    """The path segment of the subject ``name``: the name, or a shortened one with a hash.

    A name longer than `SUBJECT_LIMIT` keeps its first characters and ends with a hash of the
    whole name, so the segment is the same on every machine and two long names that share a
    beginning stay apart.

    Example:
        ``subject_segment("sa")`` is ``"sa"``; a 120-character name gives 85 of its characters,
        ``-`` and 10 hexadecimal digits.

    Raises:
        SubjectNameError: ``name`` is no single path segment every machine accepts.
    """
    if not name or name in (".", "..") or _NOT_SUBJECT_CHARACTERS.search(name) is not None:
        raise SubjectNameError(name)
    if len(name) <= SUBJECT_LIMIT:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:_HASH_LENGTH]
    return f"{name[: SUBJECT_LIMIT - _HASH_LENGTH - len(_HASH_SEPARATOR)]}{_HASH_SEPARATOR}{digest}"
