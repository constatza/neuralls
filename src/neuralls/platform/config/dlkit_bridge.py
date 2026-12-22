"""Thin adapter from neuralls job paths to DLKit lower-case job configs and POD recipes."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from dlkit.common.errors import ConfigValidationError
from dlkit.infrastructure.config.factories import load_job
from dlkit.infrastructure.config.job_config import (
    ConvergenceJobConfig,
    FitJobConfig,
    InferenceJobConfig,
    MultiRunJobConfig,
    SearchJobConfig,
    TrainingJobConfig,
)

from neuralls.platform.config.models.pod_job import POD_RUN_TYPE, PODJobConfig
from neuralls.platform.config.resolution import resolve_registry_path
from neuralls.platform.config.settings import NeurallsSettings

type DlkitJobSettings = TrainingJobConfig | InferenceJobConfig | SearchJobConfig
type AnyJobSettings = DlkitJobSettings | PODJobConfig

DLKIT_PROFILE_KEYS: Final = ("model", "data", "training", "tracking", "plots")
"""The ``[run]`` keys whose string value names a profile file dlkit merges into the job.

A copy of dlkit's private ``factories._PROFILE_KEYS``, which ``load_job`` reads; a profile
path is relative to the job file's directory. ``tests/io/configuration`` pins the copy to dlkit's,
so a key dlkit adds fails a test instead of silently dropping a stage dep.
"""

DLKIT_PATCH_PREFIX: Final = "DLKIT"
"""The prefix, matched case-insensitively, of the environment variables dlkit patches jobs from."""
DLKIT_PATCH_DELIMITER: Final = "__"
"""The separator of a patch variable's path: ``DLKIT_TRAINING__loss`` sets ``training.loss``."""


class DlkitOverridesError(ValueError):
    """dlkit job patch variables are set, which dlkit would merge into every job it loads.

    Attributes:
        variables: The set variables, sorted.
    """

    def __init__(self, variables: tuple[str, ...]) -> None:
        super().__init__(
            f"dlkit merges {', '.join(variables)} into every job it loads, so the job files "
            "would not be the whole input of a stage; unset them."
        )
        self.variables = variables


def is_dlkit_job_patch(name: str) -> bool:
    """Whether dlkit's ``load_job`` merges the environment variable ``name`` into a job.

    dlkit reads a variable as a job patch when its name starts with `DLKIT_PATCH_PREFIX` in
    any case and the rest holds `DLKIT_PATCH_DELIMITER` (``DLKIT_RUN__seed``); a variable such
    as ``DLKIT_LOG_LEVEL`` or ``DLKIT_ROOT_DIR`` steers dlkit's own logging and paths, not a
    job.
    """
    prefix = DLKIT_PATCH_PREFIX
    return name.upper().startswith(prefix) and DLKIT_PATCH_DELIMITER in name[len(prefix) :]


def require_no_dlkit_overrides(environment: Mapping[str, str]) -> None:
    """Fail when ``environment`` sets a variable dlkit patches jobs from (`is_dlkit_job_patch`).

    A stage that loads a dlkit job (train, compare and report) declares the job and its
    profile files as its inputs; a patch variable would change the job without changing a dep.

    Raises:
        DlkitOverridesError: Naming every such variable.
    """
    variables = tuple(sorted(name for name in environment if is_dlkit_job_patch(name)))
    if variables:
        raise DlkitOverridesError(variables)


def load_job_config(path: Path, settings: NeurallsSettings) -> AnyJobSettings:
    """Load one job: a POD recipe, or a lower-case DLKit job through DLKit's native loader.

    A ``run.type = "pod"`` file is a neuralls recipe that dlkit never runs (the
    comparison fits the basis), so it is validated here into ``PODJobConfig``.
    Every other type goes to ``load_job()``. Legacy uppercase manifests are not
    special-cased: they have no ``[run]`` section, so DLKit's own validation
    already fails fast with ``ConfigValidationError: No run.type found...``.

    ``load_job()``'s return type also covers ``ConvergenceJobConfig``/
    ``MultiRunJobConfig`` (sweep-level configs, not one job) and dlkit's one-shot
    ``FitJobConfig``, which no neuralls workflow runs; all three are rejected,
    since this function's contract is one train, search, predict or POD job.

    Raises:
        ConfigValidationError: *path* is a sweep-level or dlkit fit config.
        pydantic.ValidationError: *path* is a POD recipe with a missing or unknown key.
    """
    del settings
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    match raw:
        case {"run": {"type": str() as run_type}} if run_type == POD_RUN_TYPE:
            return PODJobConfig.model_validate(raw)
        case _:
            return _load_dlkit_job(path)


def _load_dlkit_job(path: Path) -> DlkitJobSettings:
    """Load one single-job DLKit config, rejecting the kinds no neuralls workflow runs."""
    loaded = load_job(path)
    if isinstance(loaded, (ConvergenceJobConfig, MultiRunJobConfig, FitJobConfig)):
        raise ConfigValidationError(
            f"{path} is a {type(loaded).__name__}, not a single job config — "
            "load_job_config() only loads train/predict/search/pod jobs."
        )
    return loaded


def job_profile_files(path: Path) -> tuple[Path, ...]:
    """The profile files the dlkit job at ``path`` merges, in `DLKIT_PROFILE_KEYS` order.

    Each is a ``[run]`` profile key's string value, resolved against the job's directory as
    dlkit resolves it; a job without a ``[run]`` table merges none.
    """
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    match raw:
        case {"run": dict() as run}:
            return tuple(
                resolve_registry_path(path.parent, value)
                for key in DLKIT_PROFILE_KEYS
                if isinstance(value := run.get(key), str)
            )
        case _:
            return ()
