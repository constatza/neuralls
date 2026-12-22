"""Integration tests for lower-case DLKit job loading, run naming and experiment assembly."""

from __future__ import annotations

from pathlib import Path

import pytest
from dlkit.infrastructure.config.job_config import SearchJobConfig, TrainingJobConfig

from neuralls.composition.assignments.assembler import AssignmentIdentity, load_assignment
from neuralls.platform.config.dlkit_bridge import load_job_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings


def _write_model_profile(
    path: Path,
    *,
    model_name: str,
) -> Path:
    path.write_text(
        f"""
[model]
name = "{model_name}"

[data]
name = "FlexibleDataset"
batch_size = 64

[data.module]
name = "ArrayDataModule"
""",
        encoding="utf-8",
    )
    return path


def _write_job_config(
    path: Path,
    *,
    model_profile_path: Path,
    run_type: str = "train",
    experiment_name: str | None = "test-model",
) -> Path:
    experiment_block = f'[experiment]\nname = "{experiment_name}"\n\n' if experiment_name else ""
    path.write_text(
        f"""
[run]
type = "{run_type}"
seed = 42
model = "{model_profile_path.relative_to(path.parent).as_posix()}"
data = "{model_profile_path.relative_to(path.parent).as_posix()}"

{experiment_block}[training.trainer]
max_epochs = 1

[training.optimizer.default_optimizer]
name = "AdamW"
lr = 1e-3
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def sample_data_config(tmp_path: Path) -> Path:
    """Create a minimal data config TOML."""
    config_path = tmp_path / "data.toml"
    matrix_path = tmp_path / "test_matrix.txt"
    config_path.write_text(
        f"""
id = "test-data"

[source]
matrix_path = "{matrix_path.as_posix()}"

[generation]
scaling = {{ kind = "gershgorin", dimension_factor = "sqrt_n" }}
""",
        encoding="utf-8",
    )
    return config_path


_SEARCH_SPACE = """

[search]
space."training.optimizer.default_optimizer.lr" = { type = "float", low = 1e-4, high = 1e-2 }
"""


def test_load_job_config_dispatches_on_run_type(
    tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """A search job loads as SearchJobConfig and a train job stays TrainingJobConfig."""
    model_profile = _write_model_profile(tmp_path / "profile.toml", model_name="TestModel")
    loaded = {}
    for run_type, extra in (("search", _SEARCH_SPACE), ("train", "")):
        config_path = _write_job_config(
            tmp_path / f"{run_type}-model.toml",
            model_profile_path=model_profile,
            run_type=run_type,
            experiment_name=f"{run_type}-model",
        )
        config_path.write_text(config_path.read_text(encoding="utf-8") + extra, encoding="utf-8")
        loaded[run_type] = type(load_job_config(config_path, neuralls_settings))

    assert loaded == {"search": SearchJobConfig, "train": TrainingJobConfig}


def test_run_id_is_the_experiment_then_model_name_then_job_stem(
    sample_data_config: Path, tmp_path: Path, neuralls_settings: NeurallsSettings
) -> None:
    """The assignment and its workspace run take the first name the job declares."""
    jobs = [
        ("Model_release-alpha", "TestModel", "special-model"),
        (None, "OnlyModelName", "model_only"),
        (None, "", "bad-model"),
    ]
    run_ids = []
    for experiment_name, model_name, job_stem in jobs:
        model_profile = _write_model_profile(
            tmp_path / f"{job_stem}-profile.toml", model_name=model_name
        )
        job = _write_job_config(
            tmp_path / f"{job_stem}.toml",
            model_profile_path=model_profile,
            experiment_name=experiment_name,
        )
        experiment = load_assignment(
            job,
            DatasetFile(sample_data_config),
            neuralls_settings=neuralls_settings,
            output_root=tmp_path / "output",
            identity=AssignmentIdentity(dataset_registry_id=sample_data_config.stem),
        )
        run_ids.append((experiment.spec.assignment_id, experiment.workspace.run_id))

    assert run_ids == [
        ("Model_release-alpha",) * 2,
        ("OnlyModelName",) * 2,
        ("bad-model",) * 2,
    ]
