"""A matrix's identity by its content, comparable across datasets.

A matrix id is local to its dataset: the last digit run of a file name, an enumeration position
or a stack index, so two datasets may give one matrix two ids, or one id to two matrices. The
digest of the raw matrix is the only name both agree on.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.sparse import csr_array

from neuralls.shared.types import SystemMatrix

_HEX_PATTERN: Final = re.compile(r"[0-9a-f]{64}")
_CANONICAL_INTEGER: Final = "<i8"
_CANONICAL_FLOAT: Final = "<f8"


class MalformedMatrixDigestError(ValueError):
    """Text that is not the 64 lowercase hex digits of a matrix digest.

    Attributes:
        text: The text read.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        super().__init__(f"{text!r} is not a matrix digest of 64 lowercase hex digits")


@dataclass(frozen=True, slots=True, order=True)
class MatrixDigest:
    """The sha256 of a raw matrix in its canonical form (`matrix_digest`).

    Attributes:
        hex: The digest, 64 lowercase hex digits.

    Raises:
        MalformedMatrixDigestError: ``hex`` is not 64 lowercase hex digits.
    """

    hex: str

    def __post_init__(self) -> None:
        """Reject anything but 64 lowercase hex digits."""
        if _HEX_PATTERN.fullmatch(self.hex) is None:
            raise MalformedMatrixDigestError(self.hex)


def matrix_digest(matrix: SystemMatrix) -> MatrixDigest:
    """The digest of ``matrix`` by its values alone, whatever layout holds them.

    The canonical form is CSR in float64 with duplicate entries summed, stored zeros dropped and
    column indices ascending, hashed as its shape, row pointers, column indices and values in
    little-endian 64-bit words. Two matrices so hash alike exactly when they have one shape and
    their nonzero entries are bitwise equal in float64: a dense array and a CSR matrix with
    unsorted indices or stored zeros do, and a matrix rounded to float32 only where rounding
    changed no value, so one holding 0.1 has another digest than its float32 copy.

    Args:
        matrix: The raw matrix, before any scaling: two datasets that scale one matrix
            differently must still name it alike.
    """
    canonical = csr_array(matrix, dtype=np.float64, copy=True)
    canonical.sum_duplicates()
    canonical.eliminate_zeros()
    canonical.sort_indices()
    hasher = hashlib.sha256()
    hasher.update(np.asarray(canonical.shape, dtype=_CANONICAL_INTEGER).tobytes())
    hasher.update(canonical.indptr.astype(_CANONICAL_INTEGER).tobytes())
    hasher.update(canonical.indices.astype(_CANONICAL_INTEGER).tobytes())
    hasher.update(canonical.data.astype(_CANONICAL_FLOAT).tobytes())
    return MatrixDigest(hasher.hexdigest())
