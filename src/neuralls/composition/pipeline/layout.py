"""Where the rendered pipeline's files sit in the checkout, besides each ``dvc.yaml`` itself.

``pipeline/data`` and each ``pipeline/experiments/<case>/<config>`` hold a ``dvc.yaml``
(`platform/config/pipeline_files.py`) and, under ``units/<operation>``, the unit of each of its
stages. A unit states what runs it, so its place carries no meaning a stage reads. The files
every ``dvc.yaml`` shares lie in ``pipeline`` itself.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Final, assert_never

from neuralls.domain.pipeline.operation import OperationName, subject_segment
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import DATA_DIR, PIPELINE_DIR, experiment_dir
from neuralls.platform.config.settings import RootVariable

CODE_DIR: Final = RepoPath(PIPELINE_DIR / "code")
RUNTIME_VERSIONS_FILE: Final = RepoPath(PIPELINE_DIR / "runtime-versions.toml")
MACHINE_VARS_FILE: Final = RepoPath(PIPELINE_DIR / "machine.yaml")
"""Each machine's git-ignored data roots and facts; every ``dvc.yaml`` reads it as ``vars``."""
TOML_SUFFIX: Final = ".toml"
_UNITS_DIRNAME: Final = "units"
FAMILIES_DIR: Final = RootedPath(DataRoot.RAW, PurePosixPath("families"))
"""Where every family writes its members, each into the directory its config's stem names.

A dataset source below it reads some family's members, so the render can tell a source whose
family has no config (a deleted or misplaced one) from a hand-placed raw file.
"""


def data_unit_path(operation: OperationName, name: str) -> RepoPath:
    """``pipeline/data/units/<operation>/<name>.toml``."""
    return RepoPath(DATA_DIR.path / _UNITS_DIRNAME / operation.value / f"{name}{TOML_SUFFIX}")


def subject_unit_path(key: CaseConfigKey, operation: OperationName, subject: str) -> RepoPath:
    """``units/<operation>/<subject>.toml`` of the experiment ``key``."""
    return RepoPath(
        experiment_dir(key).path
        / _UNITS_DIRNAME
        / operation.value
        / f"{subject_segment(subject)}{TOML_SUFFIX}"
    )


def experiment_unit_path(key: CaseConfigKey, operation: OperationName) -> RepoPath:
    """``units/<operation>.toml`` of the experiment ``key``."""
    return RepoPath(experiment_dir(key).path / _UNITS_DIRNAME / f"{operation.value}{TOML_SUFFIX}")


def family_out(name: str) -> RootedPath:
    """``${roots.raw}/families/<name>``: where the family ``name`` writes its members."""
    return RootedPath(FAMILIES_DIR.root, FAMILIES_DIR.relative / name)


def code_path(operation: OperationName) -> RepoPath:
    """``pipeline/code/<operation>.toml``: the code dep of every stage of ``operation``."""
    return RepoPath(CODE_DIR.path / f"{operation.value}{TOML_SUFFIX}")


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
