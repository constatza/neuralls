"""The POD recipe: a ``run.type = "pod"`` job that the comparison fits, not dlkit.

A POD coarse space needs no trainer, precision or data profile: an assignment pairs the
recipe with a dataset, and the comparison fits it once per method from that dataset's
pinned train fold, before the timed setups. So the recipe carries only what the fit reads.
Its ``[pod]`` table is one of two kinds: a global POD basis of the train-fold snapshots
(``kind = "global"``, the default, so a table without ``kind`` is one), or a learned local
prolongator fitted on the train-fold matrices (``kind = "local_sa"``).
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, PositiveInt, Tag, model_validator

from neuralls.platform.config.models.coarsening import (
    ALL_SNAPSHOTS,
    DEFAULT_CG_STEPS,
    DEFAULT_FIT_SEED,
    DEFAULT_SNAPSHOTS_PER_MEMBER,
    SnapshotCount,
    require_ritz_within_snapshots,
)
from neuralls.shared.types import InnerProductKind

POD_RUN_TYPE = "pod"
"""The ``run.type`` that marks a job TOML as a POD recipe."""

GLOBAL_POD_KIND: Final = "global"
"""The ``[pod] kind`` of a global POD basis; a ``[pod]`` table without ``kind`` is one."""

LOCAL_SA_POD_KIND: Final = "local_sa"
"""The ``[pod] kind`` of a learned local prolongator on smoothed aggregation."""

_KIND_FIELD = "kind"


class PODRunSection(BaseModel):
    """The ``[run]`` table of a POD recipe: its kind and nothing else."""

    type: Literal["pod"]
    model_config = ConfigDict(extra="forbid", frozen=True)


class GlobalPODSection(BaseModel):
    """A ``[pod]`` table fitting one global basis: its mode count, inner product and cut."""

    kind: Literal["global"] = GLOBAL_POD_KIND
    rank: PositiveInt
    inner_product: InnerProductKind = InnerProductKind.EUCLIDEAN
    n_snapshots: SnapshotCount = ALL_SNAPSHOTS
    model_config = ConfigDict(extra="forbid", frozen=True)


class LocalSAPODSection(BaseModel):
    """A ``[pod]`` table fitting a learned local prolongator on the train-fold matrices.

    ``n_levels`` is the multigrid depth of the method, used by the members' SA setups and by
    every held-out build; it has no default, because the right depth depends on the family's
    size. The other fields are those of ``LocalPODSACoarseningConfig``, which documents them.
    """

    kind: Literal["local_sa"]
    n_levels: int = Field(ge=2)
    ritz_per_member: PositiveInt
    eta: float = Field(gt=0.0, le=1.0)
    theta: float = Field(gt=0.0, lt=1.0)
    snapshots_per_member: PositiveInt = DEFAULT_SNAPSHOTS_PER_MEMBER
    cg_steps: PositiveInt = DEFAULT_CG_STEPS
    seed: int = DEFAULT_FIT_SEED
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _ritz_within_snapshots(self) -> LocalSAPODSection:
        """Refuse a Ritz count the snapshots cannot span."""
        require_ritz_within_snapshots(self.ritz_per_member, self.snapshots_per_member)
        return self


def _pod_section_kind(value: object) -> str:
    """The section's ``kind``, from raw TOML or a built section; absent means global."""
    if isinstance(value, dict):
        return str(value.get(_KIND_FIELD, GLOBAL_POD_KIND))
    return str(getattr(value, _KIND_FIELD, GLOBAL_POD_KIND))


PODSection = Annotated[
    Annotated[GlobalPODSection, Tag(GLOBAL_POD_KIND)]
    | Annotated[LocalSAPODSection, Tag(LOCAL_SA_POD_KIND)],
    Discriminator(_pod_section_kind),
]
"""The ``[pod]`` table: a global basis or a learned local prolongator, by ``kind``."""


class PODJobConfig(BaseModel):
    """One POD recipe job TOML (``[run] type = "pod"`` plus ``[pod]``)."""

    run: PODRunSection
    pod: PODSection
    model_config = ConfigDict(extra="forbid", frozen=True)
