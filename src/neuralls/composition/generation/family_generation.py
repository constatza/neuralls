"""Write every member matrix of one family config to disk.

Every member is written, overwriting a file already there in place: whether an existing
member is current is DVC's job, not this function's. Nothing is deleted, because a data-root
share refuses to delete a file a past run opened; a family that would leave a file of an
earlier run behind fails instead.
"""

from __future__ import annotations

from pathlib import Path

from neuralls.domain.generation.families.members import build_member
from neuralls.platform.config.models.family import FamilyConfigFile, MembersSection
from neuralls.platform.storage.family_members import (
    MemberRole,
    files_under,
    member_path,
    write_member,
)


class StaleFamilyMembersError(ValueError):
    """Files under a family's output directory that the family no longer writes.

    Left in place they would stay in the family's output, read by every dataset globbing it.

    Attributes:
        output_dir: The family's output directory.
        stale: Each such file, relative to ``output_dir``, sorted.
    """

    def __init__(self, output_dir: Path, stale: tuple[Path, ...]) -> None:
        listed = ", ".join(path.as_posix() for path in stale)
        super().__init__(
            f"'{output_dir}' holds files the family no longer writes: {listed}. Delete them "
            "(or choose another output directory) before generating the family."
        )
        self.output_dir = output_dir
        self.stale = stale


def _seeds_by_role(members: MembersSection) -> tuple[tuple[MemberRole, tuple[int, ...]], ...]:
    return (
        (MemberRole.CONSTRUCTION, members.construction_seeds),
        (MemberRole.HELD_OUT, members.held_out_seeds),
    )


def _member_paths(config: FamilyConfigFile) -> tuple[tuple[int, Path], ...]:
    return tuple(
        (seed, member_path(config.output.dir, role, seed))
        for role, seeds in _seeds_by_role(config.members)
        for seed in seeds
    )


def family_member_files(config: FamilyConfigFile) -> tuple[Path, ...]:
    """Every member file ``config`` writes, in order, once its output directory holds no other.

    Raises:
        StaleFamilyMembersError: The output directory holds a file no member of ``config``
            writes.
    """
    members = tuple(path for _, path in _member_paths(config))
    expected = set(members)
    output_dir = config.output.dir
    stale = tuple(
        path.relative_to(output_dir) for path in files_under(output_dir) if path not in expected
    )
    if stale:
        raise StaleFamilyMembersError(output_dir, stale)
    return members


def generate_family(config: FamilyConfigFile) -> tuple[Path, ...]:
    """Build and write each member of ``config``; return the written files in order.

    Raises:
        StaleFamilyMembersError: The output directory holds a file no member of ``config``
            writes; nothing is written.
    """
    family_member_files(config)
    family = config.matrix_family()
    members = _member_paths(config)
    for seed, path in members:
        write_member(path, build_member(family, seed))
    return tuple(path for _, path in members)
