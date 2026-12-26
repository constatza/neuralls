"""Where each ``dvc.yaml`` of the checkout lies, and the address of an experiment's stages.

``pipeline/data/dvc.yaml`` holds the family and dataset stages, which experiments share; each
experiment has its own file, ``pipeline/experiments/<case>/<config>/dvc.yaml``, so it has its own
lock and one command runs it. A stage's name is unique only in its file, so any code that names a
stage of an experiment names it with its file (`StageAddress`).
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Final

from neuralls.domain.pipeline.operation import DATASET, OperationName, subject_segment
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.revision import DVC_LOCK_FILENAME
from neuralls.domain.pipeline.stage import StageAddress, StageName
from neuralls.platform.config.case_path import CaseConfigKey

PIPELINE_DIR: Final = PurePosixPath("pipeline")
DATA_DIR: Final = RepoPath(PIPELINE_DIR / "data")
UNITS_DIRNAME: Final = "units"
TOML_SUFFIX: Final = ".toml"
_JOB_UNITS_DIRNAME: Final = "job"
EXPERIMENTS_DIR: Final = RepoPath(PIPELINE_DIR / "experiments")
DVC_FILENAME: Final = "dvc.yaml"
DATA_FILE: Final = RepoPath(DATA_DIR.path / DVC_FILENAME)
DATA_LOCK: Final = RepoPath(DATA_DIR.path / DVC_LOCK_FILENAME)


def data_unit_path(operation: OperationName, name: str) -> RepoPath:
    """``pipeline/data/units/<operation>/<name>.toml``."""
    return RepoPath(DATA_DIR.path / UNITS_DIRNAME / operation.value / f"{name}{TOML_SUFFIX}")


def dataset_unit_path(dataset_id: str) -> RepoPath:
    """The unit of the stage generating ``dataset_id``, which every stage using it reads."""
    return data_unit_path(DATASET, dataset_id)


def job_unit_path(job_id: str) -> RepoPath:
    """``pipeline/data/units/job/<id>.toml``: the job ``job_id`` with its profiles merged in.

    It is no stage's unit, only a dep of the stages that load the job, so it has no header and
    dlkit loads it as it lies.

    Raises:
        SubjectNameError: ``job_id`` is no single path segment every machine accepts.
    """
    name = f"{subject_segment(job_id)}{TOML_SUFFIX}"
    return RepoPath(DATA_DIR.path / UNITS_DIRNAME / _JOB_UNITS_DIRNAME / name)


def experiment_dir(key: CaseConfigKey) -> RepoPath:
    """``pipeline/experiments/<case>/<config>``."""
    return RepoPath(EXPERIMENTS_DIR.path / key.case / key.config)


def experiment_file(key: CaseConfigKey) -> RepoPath:
    """The ``dvc.yaml`` of the experiment ``key``."""
    return RepoPath(experiment_dir(key).path / DVC_FILENAME)


def experiment_lock(key: CaseConfigKey) -> RepoPath:
    """The ``dvc.lock`` DVC writes beside `experiment_file`."""
    return RepoPath(experiment_dir(key).path / DVC_LOCK_FILENAME)


def subject_stage(operation: OperationName, subject: str) -> StageName:
    """``<operation>-<subject>``, for a stage that is one of several of its operation."""
    return StageName.sanitize(f"{operation.value}-{subject_segment(subject)}")


def is_subject_stage(stage: StageName, operation: OperationName) -> bool:
    """Whether ``stage`` is one `subject_stage` names for ``operation``."""
    return stage.value.startswith(f"{operation.value}-")


def whole_stage(operation: OperationName) -> StageName:
    """``<operation>``, for the one stage of its operation in an experiment."""
    return StageName.sanitize(operation.value)


def subject_address(key: CaseConfigKey, operation: OperationName, subject: str) -> StageAddress:
    """The stage of the experiment ``key`` that runs ``operation`` on ``subject``."""
    return StageAddress(experiment_file(key), subject_stage(operation, subject))
