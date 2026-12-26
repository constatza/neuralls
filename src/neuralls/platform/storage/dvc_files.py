"""Read the ``dvc.yaml`` files of a checkout: which exist, and the stages each declares."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Final

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import StageName, StageNameError
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.pipeline_files import DVC_FILENAME, PIPELINE_DIR, experiment_file

_ANY_DVC_FILE: Final = f"**/{DVC_FILENAME}"


class InvalidDvcFileError(ValueError):
    """A ``dvc.yaml`` whose stages cannot be read.

    Attributes:
        path: The file.
        detail: What is wrong with it.
    """

    def __init__(self, path: Path, detail: str) -> None:
        super().__init__(f"'{path}' is not a rendered DVC file ({detail})")
        self.path = path
        self.detail = detail


class _DvcFile(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    stages: dict[str, object]


def _stage_names(path: Path) -> tuple[StageName, ...]:
    try:
        document = _DvcFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return tuple(StageName(name) for name in document.stages)
    except (yaml.YAMLError, ValidationError, StageNameError) as error:
        raise InvalidDvcFileError(path, str(error)) from error


def read_experiment_stages(checkout: Path, key: CaseConfigKey) -> frozenset[StageName]:
    """The stages the experiment's ``dvc.yaml`` declares; none when its config is gone.

    Raises:
        InvalidDvcFileError: The file is no YAML or declares no stages by name.
    """
    path = checkout.joinpath(*experiment_file(key).path.parts)
    return frozenset(_stage_names(path)) if path.is_file() else frozenset()


def read_dvc_files(checkout: Path) -> dict[RepoPath, tuple[StageName, ...]]:
    """The stages of every ``dvc.yaml`` under the checkout's ``pipeline``, by file, both in order.

    Raises:
        InvalidDvcFileError: A file is no YAML or declares no stages by name.
    """
    return {
        RepoPath(PurePosixPath(path.relative_to(checkout).as_posix())): _stage_names(path)
        for path in sorted(checkout.joinpath(*PIPELINE_DIR.parts).glob(_ANY_DVC_FILE))
    }
