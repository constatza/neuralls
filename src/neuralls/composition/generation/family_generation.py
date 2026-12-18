"""Write every member matrix of one family config to disk.

Member files are skipped when they exist, unless forced: ``save_npz`` archives carry zip
timestamps, so rewriting an unchanged member changes its bytes and with them the identity
of every dataset generated from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neuralls.domain.generation.families import build_member
from neuralls.platform.config.models.family import FamilyConfigFile, MembersSection
from neuralls.platform.storage.family_members import MemberRole, member_path, write_member


@dataclass(frozen=True, slots=True)
class FamilyGenerationResult:
    """Member files of one family config, in generation order."""

    written: tuple[Path, ...]
    skipped: tuple[Path, ...]
    """Files that already existed and were kept because generation was not forced."""


def _seeds_by_role(members: MembersSection) -> tuple[tuple[MemberRole, tuple[int, ...]], ...]:
    return (
        (MemberRole.CONSTRUCTION, members.construction_seeds),
        (MemberRole.HELD_OUT, members.held_out_seeds),
    )


def generate_family(config: FamilyConfigFile, *, force: bool) -> FamilyGenerationResult:
    """Build and write each member of ``config`` whose file is missing (every one if ``force``)."""
    family = config.matrix_family()
    written: list[Path] = []
    skipped: list[Path] = []
    for role, seeds in _seeds_by_role(config.members):
        for seed in seeds:
            path = member_path(config.output.dir, role, seed)
            if path.exists() and not force:
                skipped.append(path)
                continue
            write_member(path, build_member(family, seed))
            written.append(path)
    return FamilyGenerationResult(written=tuple(written), skipped=tuple(skipped))
