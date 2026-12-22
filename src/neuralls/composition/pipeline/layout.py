"""Where the rendered pipeline's files sit in the checkout, and the closed set of unit kinds.

Every stage runs ``neuralls stage <unit>``, and the unit's kind is the directory it sits in
(``pipeline/units/<kind>/...``), so the command needs no kind argument and a unit file names
its runner by where the renderer wrote it.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Final, assert_never

from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.platform.config.settings import RootVariable

DVC_FILE: Final = RepoPath(PurePosixPath("dvc.yaml"))
PIPELINE_DIR: Final = PurePosixPath("pipeline")
UNITS_DIR: Final = RepoPath(PIPELINE_DIR / "units")
CODE_DIR: Final = RepoPath(PIPELINE_DIR / "code")
RUNTIME_VERSIONS_FILE: Final = RepoPath(PIPELINE_DIR / "runtime-versions.toml")
MACHINE_VARS_FILE: Final = RepoPath(PIPELINE_DIR / "machine.yaml")
"""Each machine's git-ignored data roots and facts; ``dvc.yaml`` reads it as ``vars``."""
TOML_SUFFIX: Final = ".toml"
FAMILIES_DIR: Final = RootedPath(DataRoot.RAW, PurePosixPath("families"))
"""Where every family writes its members, each into the directory its config's stem names.

A dataset source below it reads some family's members, so the render can tell a source whose
family has no config (a deleted or misplaced one) from a hand-placed raw file.
"""


class UnitKind(StrEnum):
    """A stage kind.

    Its value names the kind's unit directory under ``pipeline/units`` and its code file under
    ``pipeline/code``.
    """

    FAMILY = "family"
    DATASET = "dataset"
    TRAIN = "train"
    COMPARE = "compare"
    REPORT = "report"


class UnitPathRejection(StrEnum):
    """Why a path is not a unit file."""

    NOT_UNDER_UNITS = "a unit file lies in a kind directory under pipeline/units"
    UNKNOWN_KIND = "the directory under pipeline/units names no unit kind"
    NOT_A_TRAIN_UNIT = "a train unit lies at pipeline/units/train/<case>/<config>/<assignment>.toml"
    NOT_A_COMPARE_UNIT = (
        "a compare unit lies at pipeline/units/compare/<case>/<config>/<method>.toml"
    )
    NOT_A_REPORT_UNIT = "a report unit lies at pipeline/units/report/<case>/<config>.toml"


class UnitPathError(ValueError):
    """A path ``neuralls stage`` cannot run.

    Attributes:
        path: The path, relative to the checkout.
        reason: Why it is not a unit file.
    """

    def __init__(self, path: RepoPath, reason: UnitPathRejection) -> None:
        super().__init__(f"{path.render()!r} is not a pipeline unit: {reason}.")
        self.path = path
        self.reason = reason


def unit_path(kind: UnitKind, name: str) -> RepoPath:
    """``pipeline/units/<kind>/<name>.toml``."""
    return RepoPath(UNITS_DIR.path / kind.value / f"{name}{TOML_SUFFIX}")


def family_out(name: str) -> RootedPath:
    """``${roots.raw}/families/<name>``: where the family ``name`` writes its members."""
    return RootedPath(FAMILIES_DIR.root, FAMILIES_DIR.relative / name)


def code_path(kind: UnitKind) -> RepoPath:
    """``pipeline/code/<kind>.toml``: the code dep of every stage of ``kind``."""
    return RepoPath(CODE_DIR.path / f"{kind.value}{TOML_SUFFIX}")


def unit_kind_of(path: RepoPath) -> UnitKind:
    """The kind of the unit at ``path``: the directory below ``pipeline/units``.

    Raises:
        UnitPathError: ``path`` is not a file in a directory under ``pipeline/units``, or that
            directory names no kind.
    """
    units = UNITS_DIR.path.parts
    parts = path.path.parts
    if len(parts) <= len(units) + 1 or parts[: len(units)] != units:
        raise UnitPathError(path, UnitPathRejection.NOT_UNDER_UNITS)
    directory = parts[len(units)]
    try:
        return UnitKind(directory)
    except ValueError as error:
        raise UnitPathError(path, UnitPathRejection.UNKNOWN_KIND) from error


def data_root(variable: RootVariable) -> DataRoot:
    """The data root ``variable`` sets, as ``dvc.yaml`` names it (``${roots.<root>}``)."""
    match variable:
        case RootVariable.RAW_DIR:
            return DataRoot.RAW
        case RootVariable.PROCESSED_DIR:
            return DataRoot.PROCESSED
        case RootVariable.OUTPUT_DIR:
            return DataRoot.OUTPUT
        case RootVariable.ARCHIVE_DIR:
            return DataRoot.ARCHIVE
        case unreachable:
            assert_never(unreachable)
