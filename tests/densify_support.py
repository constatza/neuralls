"""A counter of ``csr_array`` densifications, for tests whose sparse path must make none.

Each conftest whose tests guard a sparse path re-exports the fixture (the same pattern as
``tests/generation_support.py``); it imports nothing from ``neuralls``, so domain tests may use it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from scipy.sparse import csr_array


@pytest.fixture
def toarray_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count every densification of a ``csr_array``; a sparse path must make none.

    ``todense`` densifies through ``toarray``, so counting ``toarray`` covers both.
    """
    calls: list[int] = []
    original = csr_array.toarray

    def counting_toarray(
        self: csr_array, order: Literal["C", "F"] | None = None, out: np.ndarray | None = None
    ) -> np.ndarray:
        calls.append(1)
        if out is None:
            return original(self, order)
        return original(self, order, out)

    monkeypatch.setattr(csr_array, "toarray", counting_toarray)
    return calls
