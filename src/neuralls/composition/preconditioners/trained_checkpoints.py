"""The checkpoint file of each trained model a method loads, handed to its build beside its config.

A checkpoint ref names the assignment whose model it loads, never a file: the file is that
archived copy, on this machine, of the checkpoint the assignment's fit record names, which
compare resolves (`composition/comparison/trained_methods.py`). The build reads the file from here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from neuralls.platform.config.models.checkpoint_refs import NeuralCheckpointRef
from neuralls.shared.types import AssignmentId


class UnresolvedCheckpointError(LookupError):
    """A checkpoint ref whose assignment's checkpoint was not handed to the build.

    Attributes:
        assignment: The ref's assignment.
    """

    def __init__(self, assignment: AssignmentId) -> None:
        super().__init__(
            f"No checkpoint was resolved for assignment '{assignment}'; compare resolves a "
            "method's trained models before it builds the method."
        )
        self.assignment = assignment


@dataclass(frozen=True, slots=True)
class TrainedCheckpoints:
    """The checkpoint file of each assignment a method's refs bind.

    Attributes:
        paths: Each assignment's archived checkpoint on this machine.
    """

    paths: Mapping[AssignmentId, Path] = field(default_factory=lambda: MappingProxyType({}))

    def of(self, ref: NeuralCheckpointRef) -> Path:
        """The checkpoint ``ref`` loads.

        Raises:
            UnresolvedCheckpointError: No checkpoint was resolved for its assignment.
        """
        match self.paths.get(ref.assignment):
            case Path() as path:
                return path
            case None:
                raise UnresolvedCheckpointError(ref.assignment)


NO_TRAINED_CHECKPOINTS = TrainedCheckpoints()
"""A build that loads no trained model."""
