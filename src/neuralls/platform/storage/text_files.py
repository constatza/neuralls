"""The two ways a stage out that is a text file is written, split by where the file lives.

A checkout out (``results/``, ``fits/``, ``timings/``) is written to a ``.partial`` file beside
it and renamed into place, so an interrupted run leaves the old file or the new one, never a
torn one that DVC would hash as an output. A share-root out (``${roots.*}``: a dataset's split
and manifest) is overwritten in place instead: the data-root share refuses to rename over or
delete a file a past run opened, while it allows rewriting it. Both write UTF-8 with LF line
endings on every OS, because DVC hashes the raw bytes and a Windows newline would change them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from neuralls.shared.constants import LF_NEWLINE

PARTIAL_SUFFIX: Final = ".partial"
"""Suffix of the staging file a checkout out is written to before it is renamed into place."""

TEXT_ENCODING: Final = "utf-8"


def write_checkout_text(path: Path, text: str) -> None:
    """Write ``text`` to the checkout file ``path`` atomically, creating its directory.

    ``path`` either keeps its old content or holds all of ``text``, even after an interrupted
    run: the text goes to ``<path>.partial`` first and `os.replace` moves it over ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + PARTIAL_SUFFIX)
    staging.write_text(text, encoding=TEXT_ENCODING, newline=LF_NEWLINE)
    os.replace(staging, path)


def write_share_text(path: Path, text: str) -> None:
    """Overwrite the data-root file ``path`` with ``text`` in place, never renaming over it.

    An interrupted run can leave a partial file; the stage that writes it reruns and
    overwrites it.
    """
    path.write_text(text, encoding=TEXT_ENCODING, newline=LF_NEWLINE)
