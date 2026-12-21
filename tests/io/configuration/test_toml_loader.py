"""Tests for typed TOML loader functions."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralls.platform.config.loaders import (
    load_case_config,
    load_data_config,
)
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings


def test_load_data_config_requires_id(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """Dataset configs without an id fail validation."""
    config_file = tmp_path / "data.toml"
    config_file.write_text(
        """
[source]
matrix_path = "matrix.txt"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_data_config(DatasetFile(config_file), neuralls_settings)


def test_load_case_config_requires_dataset_id_in_the_dataset_config(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A dataset config without an id leaves its [[datasets]] entry without one: an error."""
    dataset_cfg = tmp_path / "dataset.toml"
    dataset_cfg.write_text(
        '[source]\nmatrix_path = "${NEURALLS_PROCESSED_DIR}/matrix.mtx"\n', encoding="utf-8"
    )
    config_file = tmp_path / "experiments.toml"
    config_file.write_text(
        f"""
[[datasets]]
path = "{dataset_cfg.as_posix()}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_case_config(config_file, neuralls_settings)


_ACCEPTED_SWEEP_CASES = {
    "dataset-sweep": (
        """
[[dataset_sweeps]]
label = "samples"
sweep = "datasets/gaussian-cg.sweep.toml"
values = [10, 20]
""",
        ["sweep-ds-10", "sweep-ds-20"],
    ),
    "sweep-member-entry": (
        """
[[datasets]]
sweep = "datasets/gaussian-cg.sweep.toml"
value = 20
""",
        ["sweep-ds-20"],
    ),
}


@pytest.mark.parametrize(
    ("case_body", "expected_ids"),
    list(_ACCEPTED_SWEEP_CASES.values()),
    ids=list(_ACCEPTED_SWEEP_CASES),
)
def test_load_case_config_names_sweep_members_without_writing_files(
    tmp_path: Path,
    sweep_dataset_dir: Path,
    neuralls_settings: NeurallsSettings,
    case_body: str,
    expected_ids: list[str],
) -> None:
    """A sweep member's id comes from its spec rendered in memory; no file is written."""
    config_file = tmp_path / "case.toml"
    config_file.write_text(case_body, encoding="utf-8")
    files_before = sorted(tmp_path.rglob("*"))

    config = load_case_config(config_file, neuralls_settings)

    assert [d.id for d in config.datasets] == expected_ids
    assert [load_data_config(d.source, neuralls_settings).id for d in config.datasets] == (
        expected_ids
    )
    assert sorted(tmp_path.rglob("*")) == files_before


_REJECTED_SWEEP_CASES = {
    "empty-job-list": """
[[dataset_sweeps]]
label = "samples"
sweep = "datasets/gaussian-cg.sweep.toml"
values = [10]

[[assignment_sweeps]]
dataset_sweep = "samples"
job = []
""",
    "unknown-dataset-sweep-label": """
[[jobs]]
id = "pod"
path = "jobs/dummy-job.toml"

[[assignment_sweeps]]
dataset_sweep = "typo"
job = "pod"
""",
    "value-not-in-the-spec": """
[[dataset_sweeps]]
label = "samples"
sweep = "datasets/gaussian-cg.sweep.toml"
values = [10, 30]
""",
    "explicit-dataset-id": """
[[datasets]]
id = "alias"
sweep = "datasets/gaussian-cg.sweep.toml"
value = 10
""",
}


@pytest.mark.parametrize(
    "case_body", list(_REJECTED_SWEEP_CASES.values()), ids=list(_REJECTED_SWEEP_CASES)
)
def test_load_case_config_rejects_invalid_sweep(
    tmp_path: Path, sweep_dataset_dir: Path, neuralls_settings: NeurallsSettings, case_body: str
) -> None:
    config_file = tmp_path / "case.toml"
    config_file.write_text(case_body, encoding="utf-8")

    with pytest.raises(ValueError):
        load_case_config(config_file, neuralls_settings)


def test_load_case_config_assignment_sweep_job_list_crosses_every_job(
    tmp_path: Path,
    sweep_dataset_dir: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A list-valued 'job' crosses every job with every dataset in the sweep."""
    config_file = tmp_path / "case.toml"
    config_file.write_text(
        """
[[dataset_sweeps]]
label = "samples"
sweep = "datasets/gaussian-cg.sweep.toml"
values = [10, 20]

[[jobs]]
id = "rank100"
path = "jobs/dummy-job.toml"

[[jobs]]
id = "rank200"
path = "jobs/dummy-job.toml"

[[assignment_sweeps]]
dataset_sweep = "samples"
job = ["rank100", "rank200"]
""",
        encoding="utf-8",
    )
    config = load_case_config(config_file, neuralls_settings)
    assert [(a.dataset_id, a.job_id) for a in config.assignments] == [
        ("sweep-ds-10", "rank100"),
        ("sweep-ds-20", "rank100"),
        ("sweep-ds-10", "rank200"),
        ("sweep-ds-20", "rank200"),
    ]


def test_load_case_config_dataset_sweeps_duplicate_id_still_rejected(
    tmp_path: Path,
    sweep_dataset_dir: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A sweep member named twice is caught by the registry's duplicate-id check."""
    config_file = tmp_path / "case.toml"
    config_file.write_text(
        """
[[datasets]]
sweep = "datasets/gaussian-cg.sweep.toml"
value = 10

[[dataset_sweeps]]
label = "samples"
sweep = "datasets/gaussian-cg.sweep.toml"
values = [10, 20]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_case_config(config_file, neuralls_settings)


def test_load_case_config_sweep_expansion_matches_hand_written_equivalent(
    tmp_path: Path,
    sweep_dataset_dir: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A sweep-expressed case loads to the same datasets/assignments as the member-by-member form."""
    swept_config = tmp_path / "swept.toml"
    swept_config.write_text(
        """
[[jobs]]
id = "pod"
path = "jobs/dummy-job.toml"

[[dataset_sweeps]]
label = "samples"
sweep = "datasets/gaussian-cg.sweep.toml"
values = [10, 20]

[[assignment_sweeps]]
dataset_sweep = "samples"
job = "pod"
""",
        encoding="utf-8",
    )
    hand_written_config = tmp_path / "hand_written.toml"
    hand_written_config.write_text(
        """
[[jobs]]
id = "pod"
path = "jobs/dummy-job.toml"

[[datasets]]
sweep = "datasets/gaussian-cg.sweep.toml"
value = 10

[[datasets]]
sweep = "datasets/gaussian-cg.sweep.toml"
value = 20

[[assignments]]
dataset = "sweep-ds-10"
job = "pod"

[[assignments]]
dataset = "sweep-ds-20"
job = "pod"
""",
        encoding="utf-8",
    )
    swept = load_case_config(swept_config, neuralls_settings)
    hand_written = load_case_config(hand_written_config, neuralls_settings)
    assert swept.datasets == hand_written.datasets
    assert [(a.dataset_id, a.job_id) for a in swept.assignments] == [
        (a.dataset_id, a.job_id) for a in hand_written.assignments
    ]
