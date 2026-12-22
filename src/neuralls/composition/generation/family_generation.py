"""Write every member matrix of one family config to disk.

Every member is written, replacing a file already there: whether an existing member is
current is DVC's job, not this function's.
"""

from __future__ import annotations

from pathlib import Path

from neuralls.domain.generation.families import build_member
from neuralls.platform.config.models.family import FamilyConfigFile, MembersSection
from neuralls.platform.storage.family_members import MemberRole, member_path, write_member


def _seeds_by_role(members: MembersSection) -> tuple[tuple[MemberRole, tuple[int, ...]], ...]:
    return (
        (MemberRole.CONSTRUCTION, members.construction_seeds),
        (MemberRole.HELD_OUT, members.held_out_seeds),
    )


def generate_family(config: FamilyConfigFile) -> tuple[Path, ...]:
    """Build and write each member of ``config``; return the written files in order."""
    family = config.matrix_family()
    written: list[Path] = []
    for role, seeds in _seeds_by_role(config.members):
        for seed in seeds:
            path = member_path(config.output.dir, role, seed)
            write_member(path, build_member(family, seed))
            written.append(path)
    return tuple(written)
