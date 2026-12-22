"""What dlkit reads into a job beyond the job file: its profile files and patch variables.

Every stage that loads a dlkit job declares the profiles as deps, so a profile key missed here
is an edit to a profile that never reruns a stage.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w
from dlkit.infrastructure.config import factories

from neuralls.platform.config.dlkit_bridge import (
    DLKIT_PROFILE_KEYS,
    DlkitOverridesError,
    job_profile_files,
    require_no_dlkit_overrides,
)

_PROFILES_IN_REVERSE_KEY_ORDER = {
    key: f"../profiles/{key}.toml" for key in reversed(DLKIT_PROFILE_KEYS)
}


def test_job_profile_files_are_the_run_tables_string_keys_in_key_order(tmp_path: Path) -> None:
    """A profile path resolves against the job's directory; a table under a key is inline."""
    jobs = [
        {"run": {"type": "train", **_PROFILES_IN_REVERSE_KEY_ORDER}},
        {"run": {"type": "train", "model": "../profiles/model.toml", "data": {"class": "Flex"}}},
        {"model": {"class": "Net"}},
    ]
    (tmp_path / "jobs").mkdir()
    job_path = tmp_path / "jobs" / "job.toml"

    def profile_files(job: dict[str, object]) -> tuple[Path, ...]:
        job_path.write_text(tomli_w.dumps(job), encoding="utf-8")
        return job_profile_files(job_path)

    assert [profile_files(job) for job in jobs] == [
        tuple(tmp_path / "profiles" / f"{key}.toml" for key in profiles)
        for profiles in (DLKIT_PROFILE_KEYS, ("model",), ())
    ]


def test_profile_keys_are_dlkits() -> None:
    """The keys are a copy of dlkit's private list: a key dlkit adds must fail here."""
    assert DLKIT_PROFILE_KEYS == factories._PROFILE_KEYS


def test_only_the_variables_dlkit_patches_jobs_from_are_refused() -> None:
    """dlkit's own settings (``DLKIT_ROOT_DIR``, ``DLKIT_LOG_LEVEL``) change no job."""
    environment = {
        "PATH": "/bin",
        "DLKIT_ROOT_DIR": "/runs",
        "DLKIT_LOG_LEVEL": "DEBUG",
        "DLKIT_TRAINING__loss": "mse",
        "dlkit_run__seed": "1",
    }

    with pytest.raises(DlkitOverridesError) as refused:
        require_no_dlkit_overrides(environment)

    assert refused.value.variables == ("DLKIT_TRAINING__loss", "dlkit_run__seed")
