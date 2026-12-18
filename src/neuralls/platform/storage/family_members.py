"""On-disk layout and writer of parametric family member matrices.

A family's members live under its output directory as
``<role>/member-<seed:03d>.npz``, scipy sparse archives that ``read_matrix`` loads. The
seed is the last digit run of the file name, so a dataset config's default
``sample_id_regex`` gives every member the matrix id of its seed.

I/O actions - ``write_member`` writes to disk.
"""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

import scipy.sparse as sp

from neuralls.platform.storage.matrix_readers import NPZ_SUFFIX

MEMBER_STEM_PREFIX = "member-"
"""Leading part of a member file name, before its zero-padded seed."""

PARTIAL_SUFFIX = ".partial"
"""Suffix of the file a member is written to before it is renamed into place."""


class MemberRole(StrEnum):
    """Which side of the train/evaluation separation a member belongs to.

    The value is the member's subdirectory name.
    """

    CONSTRUCTION = "construction"
    HELD_OUT = "held-out"


def member_path(output_dir: Path, role: MemberRole, seed: int) -> Path:
    """Path of the member file of ``seed`` in ``role`` under ``output_dir``."""
    return output_dir / role.value / f"{MEMBER_STEM_PREFIX}{seed:03d}{NPZ_SUFFIX}"


def write_member(path: Path, matrix: sp.csr_array) -> None:
    """Write ``matrix`` to ``path`` as an uncompressed scipy sparse archive.

    Uncompressed, because floating-point values barely compress and every read would
    pay for the inflation.

    The archive is written beside ``path`` and renamed into place, so ``path`` either
    does not exist or holds a complete matrix even after an interrupted run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + PARTIAL_SUFFIX)
    with staging.open("wb") as stream:
        sp.save_npz(stream, matrix, compressed=False)
    os.replace(staging, path)
