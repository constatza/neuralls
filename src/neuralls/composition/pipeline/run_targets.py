"""The addresses ``neuralls run`` takes, and the DVC target each stands for.

An address names a rendered ``dvc.yaml``: ``<case>/<config>`` for an experiment's, ``data`` for
the shared one, ``all`` for every one. A glob after it narrows it to the stages whose name
matches: ``ani-64k/default:compare-*``. Nothing here knows which stage is stale or runs first;
DVC decides both.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Final

from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.pipeline_files import DATA_DIR, DATA_FILE, EXPERIMENTS_DIR

type StagesByFile = Mapping[RepoPath, tuple[StageName, ...]]
"""The stages of every rendered ``dvc.yaml``."""

ALL: Final = "all"
DATA: Final = DATA_DIR.path.name
_GLOB_SEPARATOR: Final = ":"
_EVERY_STAGE: Final = "*"


class UnknownAddressError(ValueError):
    """An address that names no rendered ``dvc.yaml``.

    Attributes:
        address: The address, without its stage glob.
        known: Every valid address.
    """

    def __init__(self, address: str, known: tuple[str, ...]) -> None:
        super().__init__(f"No experiment {address!r}; the addresses are {', '.join(known)}.")
        self.address = address
        self.known = known


class NoMatchingStageError(ValueError):
    """A stage glob that matches no stage of the address it narrows.

    Attributes:
        address: The address, without its stage glob.
        pattern: The glob.
        stages: The names of the address's stages.
    """

    def __init__(self, address: str, pattern: str, stages: tuple[str, ...]) -> None:
        super().__init__(
            f"No stage of {address!r} matches {pattern!r}; its stages are {', '.join(stages)}."
        )
        self.address = address
        self.pattern = pattern
        self.stages = stages


@dataclass(frozen=True, slots=True)
class RunTarget:
    """The stages of one ``dvc.yaml`` whose name matches a glob.

    Attributes:
        address: The file's address.
        file: The file.
        pattern: The glob, ``*`` for the whole file.
        stages: The stages it matches, at least one, in the file's order.
    """

    address: str
    file: RepoPath
    pattern: str
    stages: tuple[StageName, ...]

    def dvc_target(self) -> str:
        """The target ``dvc repro --glob`` takes: ``<file>:<glob>``.

        The glob, not the stages it matches: a Windows command line holds 32767 characters,
        fewer than the names of every stage of the checkout.
        """
        return f"{self.file.render()}{_GLOB_SEPARATOR}{self.pattern}"

    def stage_addresses(self) -> tuple[str, ...]:
        """The address of each stage, as ``neuralls run`` takes it."""
        return tuple(f"{self.address}{_GLOB_SEPARATOR}{stage.value}" for stage in self.stages)


def file_address(file: RepoPath) -> str:
    """The address of a rendered ``dvc.yaml``."""
    if file == DATA_FILE:
        return DATA
    return file.path.parent.relative_to(EXPERIMENTS_DIR.path).as_posix()


def known_addresses(files: StagesByFile) -> tuple[str, ...]:
    """Every address that names a file, `ALL` first."""
    return (ALL, *(file_address(file) for file in files))


def run_targets(text: str, files: StagesByFile) -> tuple[RunTarget, ...]:
    """What ``text``, ``<address>`` or ``<address>:<stage glob>``, selects, one target per file.

    Raises:
        UnknownAddressError: ``text`` names no file of ``files``.
        NoMatchingStageError: The glob matches no stage of any file the address names.
    """
    address, separator, glob = text.partition(_GLOB_SEPARATOR)
    pattern = glob if separator else _EVERY_STAGE
    named = {file: stages for file, stages in files.items() if address in (ALL, file_address(file))}
    if not named:
        raise UnknownAddressError(address, known_addresses(files))
    targets = tuple(
        RunTarget(file_address(file), file, pattern, matched)
        for file, stages in named.items()
        if (matched := tuple(stage for stage in stages if fnmatchcase(stage.value, pattern)))
    )
    if not targets:
        names = dict.fromkeys(stage.value for stages in named.values() for stage in stages)
        raise NoMatchingStageError(address, pattern, tuple(names))
    return targets
