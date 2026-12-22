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
from neuralls.platform.config.models.dataset_source import DatasetSourceField
from neuralls.platform.config.models.fact_roles import IDENTITY_ROLE
from neuralls.platform.config.models.slugs import slug_text
from neuralls.shared.digest import Cosmetic, InputConfig, InputData


class NeuralCheckpointRef(BaseModel):
    """Shared checkpoint-identity fields for any config that loads a trained network.

    Composition (a nested ``identity`` field) would be the usual preference for
    an orthogonal concern like this, but Pydantic composition would force a
    nested TOML sub-table, breaking the existing flat shape of configs that
    already embed these fields. Inheritance keeps the flat shape. Consumers
    that only need to resolve a checkpoint should type against this mixin
    directly rather than against a concrete leaf class.
    """

    checkpoint_path: Annotated[Path | None, InputData(), IDENTITY_ROLE] = None
    assignment: Annotated[str | None, IDENTITY_ROLE] = None
    config_path: Annotated[Path | None, InputConfig(), IDENTITY_ROLE] = None
    data_source: Annotated[DatasetSourceField | None, IDENTITY_ROLE] = None
    """The dataset config the network was trained on, as ``{path = ...}`` or
    ``{sweep = ..., value = ...}``; its identity is the config's content."""
    resolved_checkpoint_path: Annotated[Path | None, Cosmetic(), IDENTITY_ROLE] = None
    """The trained checkpoint of `assignment` on this machine, set by compare before it builds
    the method (`composition/comparison/trained_methods.py`); never read from a config."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    @property
    def active_checkpoint_path(self) -> Path | None:
        """The checkpoint to load: the resolved trained model when set, else the explicit path."""
        return self.resolved_checkpoint_path or self.checkpoint_path

    def checkpoint_slug(self) -> str:
        """Deterministic slug for whichever checkpoint source this ref sets.

        The assignment (the stable, logical reference) wins over a bare ``checkpoint_path``:
        a trained model's file lies at a machine's own path, which must not rename the method.
        """
        if self.assignment is not None:
            return f"assignment_{slug_text(self.assignment)}"
        if self.checkpoint_path is not None:
            return f"path_{slug_text(self.checkpoint_path.stem)}"
        return "unset"

    @field_validator("checkpoint_path", "config_path", mode="before")
    @classmethod
    def _expand_paths(cls, v: object, info: ValidationInfo) -> object:
        """Expand ${NEURALLS_*} placeholders and resolve checkpoint-related paths.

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
