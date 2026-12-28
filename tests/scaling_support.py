"""Points of a scaling analysis as their reports list them, for tests that need exact values."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import polars as pl

from neuralls.composition.assignments.scaling_inputs import PointReport
from neuralls.composition.assignments.scaling_points import PointRead
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.presentation.methods import StandaloneMethodPresentation
from neuralls.domain.solver.models.cost import NotApplicable
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.reporting.methods_file import (
    ListedCompleted,
    ListedFailed,
    ListedMethod,
    MethodsFile,
)
from neuralls.shared.digest import Digest
from neuralls.shared.rhs_recipe import RecipeKey, recipe_key
from neuralls.shared.runtime_environment import MachineEnvironment
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.types import PreconditionerName
from tests.environment_support import SESSION_MACHINE
from tests.observation_support import SyntheticRow, solved_row, synthetic_observations
from tests.recipe_support import GAUSSIAN

JACOBI = PreconditionerName("jacobi")
CHEBYSHEV = PreconditionerName("chebyshev")
DESCRIPTIONS = {
    JACOBI: ScientificDescription("Jacobi"),
    CHEBYSHEV: ScientificDescription("Chebyshev"),
}
RESULT_DIGEST = Digest("sha256:" + "c" * 64)
N_MATRICES = 2
CHEBYSHEV_ITERATIONS = 7
RHS_CLASS = recipe_key(GAUSSIAN)
SETUP_S_PER_DOF = 1e-7
"""Every method's setup takes this long per unknown, so its slope against the size is 1."""


def jacobi_iterations(n_dofs: int) -> int:
    """Jacobi's iteration count at ``n_dofs`` unknowns: the square root, so its slope is 1/2."""
    return round(n_dofs**0.5)


def completed(method: PreconditionerName) -> ListedCompleted:
    """``method`` as a report lists it once it completed, with no offline cost."""
    return ListedCompleted(
        method,
        PurePosixPath("results", method),
        RESULT_DIGEST,
        generation=NotApplicable(),
        fit=NotApplicable(),
        offline=NotApplicable(),
        presentation=StandaloneMethodPresentation(DESCRIPTIONS[method]),
    )


def failed(method: PreconditionerName) -> ListedFailed:
    """``method`` as a report lists it once it failed."""
    return ListedFailed(
        method,
        PurePosixPath("results", method),
        RESULT_DIGEST,
        StandaloneMethodPresentation(DESCRIPTIONS[method]),
    )


def point_report(experiment: CaseConfigKey) -> PointReport:
    """The report of ``experiment``, its files named relative to a checkout nothing reads."""
    directory = Path("reports", experiment.case, experiment.config)
    return PointReport(
        experiment,
        RepoPath(PurePosixPath(directory.as_posix())),
        directory / "methods.toml",
        directory / "systems.parquet",
    )


def point_systems(
    rows: Sequence[SyntheticRow],
    n_dofs: int,
    *,
    recipe: RecipeKey = RHS_CLASS,
    held_out: bool = True,
) -> pl.DataFrame:
    """The systems view of ``rows``: one right-hand-side class of ``n_dofs`` unknowns, set up."""
    return synthetic_observations(rows).with_columns(
        recipe=pl.lit(str(recipe)),
        n_dofs=pl.lit(n_dofs, dtype=pl.Int64),
        setup_s=pl.lit(SETUP_S_PER_DOF * n_dofs),
        setup_samples_s=pl.lit([SETUP_S_PER_DOF * n_dofs], dtype=pl.List(pl.Float64)),
        held_out=pl.lit(value=held_out),
    )


def point_read(
    experiment: CaseConfigKey,
    n_dofs: int,
    listed: Sequence[ListedMethod],
    *,
    held_out: bool = True,
    machine: MachineEnvironment = SESSION_MACHINE,
) -> PointRead:
    """A point of ``n_dofs`` unknowns whose completed methods each solved two matrices.

    Jacobi takes ``jacobi_iterations`` iterations and 1e-6 n^1.5 seconds, any other method
    ``CHEBYSHEV_ITERATIONS`` and 3e-5 n.
    """
    rows = [
        solved_row(
            entry.method,
            f"s{matrix}",
            matrix,
            *(
                (1e-6 * n_dofs**1.5, jacobi_iterations(n_dofs))
                if entry.method == JACOBI
                else (3e-5 * n_dofs, CHEBYSHEV_ITERATIONS)
            ),
        )
        for matrix in range(N_MATRICES)
        for entry in listed
        if isinstance(entry, ListedCompleted)
    ]
    return PointRead(
        point_report(experiment),
        MethodsFile(machine, tuple(listed)),
        point_systems(rows, n_dofs, held_out=held_out),
    )
