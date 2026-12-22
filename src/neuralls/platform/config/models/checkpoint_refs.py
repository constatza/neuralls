"""Checkpoint references: how a config names the trained network it loads."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Protocol, Self, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationInfo,
    field_validator,
)

from neuralls.platform.config.context import ConfigContext, expand_config_path
from neuralls.platform.config.models.fact_roles import IDENTITY_ROLE
from neuralls.platform.config.models.slugs import slug_text
from neuralls.shared.digest import InputConfig
from neuralls.shared.types import AssignmentId


class NeuralCheckpointRef(BaseModel):
    """The trained network a config loads: the model its case's assignment trains.

    Composition (a nested ``identity`` field) would be the usual preference for
    an orthogonal concern like this, but Pydantic composition would force a
    nested TOML sub-table, breaking the existing flat shape of configs that
    already embed these fields. Inheritance keeps the flat shape. Consumers
    that only need to resolve a checkpoint should type against this mixin
    directly rather than against a concrete leaf class.

    The checkpoint file itself is not part of the config: it is the ``model.ckpt`` the
    assignment's ``train-*`` stage writes, on each machine at its own place, so compare hands
    it to the build beside the config (`composition/preconditioners/trained_checkpoints.py`).

    Attributes:
        assignment: The case assignment whose trained model this loads.
        config_path: The job config dlkit rebuilds the network from, when the checkpoint
            alone does not name it.
    """

    assignment: Annotated[AssignmentId, IDENTITY_ROLE]
    config_path: Annotated[Path | None, InputConfig(), IDENTITY_ROLE] = None

    model_config = ConfigDict(extra="forbid", frozen=True)

    def checkpoint_slug(self) -> str:
        """The slug of the bound assignment, the stable logical name of the model."""
        return f"assignment_{slug_text(self.assignment)}"

    @field_validator("config_path", mode="before")
    @classmethod
    def _expand_paths(cls, v: object, info: ValidationInfo) -> object:
        """Expand ${NEURALLS_*} placeholders and resolve the config path.

        Args:
            v: Raw value from config field.
            info: Pydantic validation info carrying context.

        Returns:
            Anchored path string, or original value if not a string.
        """
        if v is None or info.context is None or not isinstance(v, str):
            return v

        return expand_config_path(v, ConfigContext.from_pydantic_context(info.context))


@runtime_checkable
class CheckpointRefBearing(Protocol):
    """A preconditioner config that owns one or more resolvable checkpoint refs.

    The resolver (``composition/comparison/trained_methods.py::resolve_method``)
    resolves every ``NeuralCheckpointRef`` reachable from a preconditioner
    spec the same way, regardless of whether the config *is* a ref
    (``NeuralPreconditionerConfig``) or *has* one nested in a field
    (``AMGPreconditionerConfig.coarsening``, ``NeuralAMGPreconditionerConfig
    .prolongation``/``.restriction``) — implementing this protocol is what
    makes a config participate, with no branching on ``PreconditionerType``
    in the resolver itself.

    Invariant: ``with_resolved_refs`` must accept a tuple of exactly the
    labels and length last returned by ``checkpoint_refs()`` — the resolver
    always round-trips the same set it read, never a different arity.
    """

    def checkpoint_refs(self) -> tuple[tuple[str, NeuralCheckpointRef], ...]:
        """Return every ``(label, ref)`` pair reachable from this config."""
        ...

    def with_resolved_refs(self, resolved: tuple[tuple[str, NeuralCheckpointRef], ...]) -> Self:
        """Rebuild this config with the given resolved refs substituted in."""
        ...
