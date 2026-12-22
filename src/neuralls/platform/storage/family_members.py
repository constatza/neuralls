"""On-disk layout and writer of parametric family member matrices.

A family's members live under its output directory as
``<role>/member-<seed:03d>.npz``, scipy sparse archives that ``read_matrix`` loads. The
seed is the last digit run of the file name, so a dataset config's default
``sample_id_regex`` gives every member the matrix id of its seed.

I/O actions - ``write_member`` writes to disk.
"""

from __future__ import annotations

import zipfile
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike

from neuralls.platform.storage.matrix_readers import NPZ_SUFFIX

MEMBER_STEM_PREFIX = "member-"
"""Leading part of a member file name, before its zero-padded seed."""

ZIP_ENTRY_DATE_TIME: Final = (1980, 1, 1, 0, 0, 0)
"""Timestamp of every archive entry: the zip epoch, so equal matrices give equal bytes."""

ZIP_ENTRY_EXTERNAL_ATTR: Final = 0o600 << 16
"""Unix mode ``rw-------`` of every entry, the one ``zipfile`` gives an entry it names."""

NPY_SUFFIX: Final = ".npy"
"""Suffix of each array entry inside the archive, as ``numpy.load`` expects it."""


class MemberRole(StrEnum):
    """Which side of the train/evaluation separation a member belongs to.

    The value is the member's subdirectory name.
    """

    CONSTRUCTION = "construction"
    HELD_OUT = "held-out"


def member_path(output_dir: Path, role: MemberRole, seed: int) -> Path:
    """Path of the member file of ``seed`` in ``role`` under ``output_dir``."""
    return output_dir / role.value / f"{MEMBER_STEM_PREFIX}{seed:03d}{NPZ_SUFFIX}"


def _npz_entries(matrix: sp.csr_array) -> dict[str, ArrayLike]:
    """The arrays ``scipy.sparse.save_npz`` stores for a CSR array, in its order.

    ``scipy.sparse.load_npz`` reads them back, ``_is_array`` making it return a
    ``csr_array`` rather than a ``csr_matrix``.
    """
    return {
        "indices": matrix.indices,
        "indptr": matrix.indptr,
        "format": matrix.format.encode("ascii"),
        "shape": matrix.shape,
        "data": matrix.data,
        "_is_array": True,
    }


def write_member(path: Path, matrix: sp.csr_array) -> None:
    """Write ``matrix`` to ``path`` as an uncompressed scipy sparse archive.

    Uncompressed, because floating-point values barely compress and every read would
    pay for the inflation. The archive holds the entries ``scipy.sparse.save_npz`` writes,
    each stamped with the fixed ``ZIP_ENTRY_DATE_TIME`` here rather than by whatever date
    numpy's archive writer picks, so writing the same matrix twice gives the same bytes
    and a content-addressed cache sees an unchanged member as unchanged.

    An existing file is overwritten in place, never deleted or renamed over: a data-root
    share refuses both for a file a past run opened, while it allows an in-place rewrite.
    An interrupted run can leave a partial member, which the next run overwrites.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name, values in _npz_entries(matrix).items():
            entry = zipfile.ZipInfo(name + NPY_SUFFIX, date_time=ZIP_ENTRY_DATE_TIME)
            entry.external_attr = ZIP_ENTRY_EXTERNAL_ATTR
            with archive.open(entry, mode="w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asanyarray(values), allow_pickle=False)


def files_under(output_dir: Path) -> tuple[Path, ...]:
    """Every file below ``output_dir``, sorted; empty when it does not exist."""
    return tuple(sorted(file for file in output_dir.rglob("*") if file.is_file()))
