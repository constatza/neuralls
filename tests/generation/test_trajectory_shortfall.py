"""A base system whose CG run breaks down before ``stop`` is an error, not a padded row."""

from __future__ import annotations

import numpy as np
import pytest

from neuralls.composition.generation.default_services import make_solver
from neuralls.domain.generation.runner import run_generation
from neuralls.domain.generation.trajectory import TrajectoryShortfallError
from tests.fakes.archive_source import InMemoryArchiveSource
from tests.generation_support import error_trace_rows

ARCHIVE_SOURCE = InMemoryArchiveSource()
STOP = 4


def test_real_solver_converging_early_raises_shortfall_naming_the_system() -> None:
    """A = 2I makes CG exact after one step, so the run breaks down before ``STOP``.

    No stub solver is involved: the default CG solver produces the final state.
    """
    with pytest.raises(TrajectoryShortfallError) as raised:
        error_trace_rows(
            run_generation(
                "residuals",
                2.0 * np.eye(4),
                cfg={"samples": 2, "stop": STOP, "seed": 0},
                solver=make_solver(),
                single_rhs=np.ones(4),
                archive_source=ARCHIVE_SOURCE,
            )
        )

    assert (raised.value.system, raised.value.stop) == (0, STOP)
