"""The ``family-*`` stages: one per family config, shared by every experiment."""

from __future__ import annotations

from typing import Final

from neuralls.composition.pipeline.loaded import LoadedCheckout, LoadedFamily
from neuralls.composition.pipeline.operations.contract import (
    DataOperation,
    MachineUse,
    PlannedOut,
    StagePlan,
)
from neuralls.composition.pipeline.stage_paths import data_out_path, unit_location
from neuralls.composition.work import family as work
from neuralls.domain.pipeline.operation import FAMILY
from neuralls.domain.pipeline.paths import RootedPath
from neuralls.domain.pipeline.stage import StageName, UncachedOut
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.pipeline_files import data_unit_path
from neuralls.platform.config.unit_file import SharedUnit, unit_document
from neuralls.platform.config.unit_writer import family_unit_document


class FamilyOutLayoutError(ValueError):
    """A family writing anywhere but ``${roots.raw}/families/<its config's stem>``.

    Attributes:
        stage: The family stage.
        out: Where its config writes.
        expected: Where a family of its name writes.
    """

    def __init__(self, stage: StageName, out: RootedPath, expected: RootedPath) -> None:
        super().__init__(
            f"Stage {stage.value!r} writes '{out.render()}'; a family writes its members to "
            f"'{expected.render()}', named by its config file."
        )
        self.stage = stage
        self.out = out
        self.expected = expected


def _longest_member(family: LoadedFamily) -> str:
    """The longest path of a member file below the family's directory."""
    members = (*family.construction, *family.held_out)
    return max((path.relative_to(family.directory).as_posix() for path in members), key=len)


def _plan(family: LoadedFamily, roots: SymbolicRoots) -> StagePlan:
    name = StageName.sanitize(f"{FAMILY.value}-{family.name}")
    unit = data_unit_path(FAMILY, family.name)
    out = data_out_path(family.directory, roots, name)
    if out != family.out:
        raise FamilyOutLayoutError(name, out, family.out)
    return StagePlan(
        name=name,
        unit=unit,
        document=unit_document(
            FAMILY, SharedUnit(), family_unit_document(family.config, unit_location(unit, roots))
        ),
        inputs=(),
        outs=(PlannedOut(UncachedOut(out), _longest_member(family)),),
        machine=MachineUse.FREE,
    )


def plans(checkout: LoadedCheckout) -> tuple[StagePlan, ...]:
    """One stage per family, writing every member under its directory.

    Raises:
        FamilyOutLayoutError: A family writes elsewhere than its directory under the families
            directory.
        OutOutsideDataRootsError: A family writes inside the checkout.
    """
    return tuple(_plan(family, checkout.roots) for family in checkout.families)


OPERATION: Final = DataOperation(FAMILY, work.run, plans)
