"""The coarse space a method fitted once, before its timed setups, handed to every build.

A POD method fits a global basis, a learned-local-prolongator method a
`LocalProlongatorFit`; every other method fits nothing here. The builders receive exactly
one of these, and a coarsening asked to build from the wrong one (or from none) raises
`FittedCoarseSpaceMismatchError`, so a fit can never hide inside a timed setup.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torchalg.preconditioners.implementations.pod import LocalProlongatorFit

from neuralls.platform.config.models.coarsening import (
    InlineFitCoarseningConfig,
    LocalPODSACoarseningConfig,
    PODCoarseningConfig,
)


@dataclass(frozen=True, slots=True)
class NoFittedCoarseSpace:
    """The method fitted nothing before its timed setups."""


@dataclass(frozen=True, slots=True, eq=False)
class PODBasis:
    """A global POD basis, ``(n_dofs, rank)``, fitted once from the train-fold snapshots."""

    tensor: torch.Tensor


type FittedCoarseSpace = NoFittedCoarseSpace | PODBasis | LocalProlongatorFit
"""What a method's builds borrow from its one fit: nothing, a POD basis or a local fit."""

NO_FITTED_COARSE_SPACE = NoFittedCoarseSpace()


class FittedCoarseSpaceMismatchError(ValueError):
    """A fitted coarsening was asked to build without the coarse space its method fitted.

    ``expected`` is the type its coarsening needs, ``received`` the type it was handed.
    """

    def __init__(
        self,
        coarsening: InlineFitCoarseningConfig,
        expected: type[PODBasis | LocalProlongatorFit],
        received: FittedCoarseSpace,
    ) -> None:
        self.dataset_dir: Path = coarsening.dataset_dir
        self.expected = expected
        self.received: type[FittedCoarseSpace] = type(received)
        super().__init__(
            f"{coarsening.method} coarsening on dataset_dir={coarsening.dataset_dir!r} needs a "
            f"fitted {expected.__name__}, got {type(received).__name__}; the comparison fits it "
            "once per method (composition/comparison/_method_fit.py) before the timed setups"
        )


def require_pod_basis(coarsening: PODCoarseningConfig, space: FittedCoarseSpace) -> torch.Tensor:
    """The fitted basis of a POD build.

    Raises:
        FittedCoarseSpaceMismatchError: If ``space`` is not a `PODBasis`.
    """
    match space:
        case PODBasis(tensor=basis):
            return basis
        case NoFittedCoarseSpace() | LocalProlongatorFit():
            raise FittedCoarseSpaceMismatchError(coarsening, PODBasis, space)


def require_local_prolongator_fit(
    coarsening: LocalPODSACoarseningConfig, space: FittedCoarseSpace
) -> LocalProlongatorFit:
    """The fitted candidates of a learned-local-prolongator build.

    Raises:
        FittedCoarseSpaceMismatchError: If ``space`` is not a `LocalProlongatorFit`.
    """
    match space:
        case LocalProlongatorFit() as fit:
            return fit
        case NoFittedCoarseSpace() | PODBasis():
            raise FittedCoarseSpaceMismatchError(coarsening, LocalProlongatorFit, space)
