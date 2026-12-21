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
def sample_model_config(tmp_path: Path) -> Path:
    """Create a minimal lower-case DLKit job config TOML."""
    model_profile = _write_model_profile(
        tmp_path / "test-model-profile.toml", model_name="TestModel"
    )
    return _write_job_config(tmp_path / "model.toml", model_profile_path=model_profile)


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


@pytest.mark.parametrize(
    ("run_type", "extra", "expected_type"),
    [("search", _SEARCH_SPACE, SearchJobConfig), ("train", "", TrainingJobConfig)],
    ids=["search", "train"],
)
def test_load_job_config_dispatches_on_run_type(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    run_type: str,
    extra: str,
    expected_type: type[SearchJobConfig | TrainingJobConfig],
) -> None:
    """A search job loads as SearchJobConfig and a train job stays TrainingJobConfig."""
    model_profile = _write_model_profile(tmp_path / "profile.toml", model_name="TestModel")
    config_path = _write_job_config(
        tmp_path / f"{run_type}-model.toml",
        model_profile_path=model_profile,
        run_type=run_type,
        experiment_name=f"{run_type}-model",
    )
    config_path.write_text(config_path.read_text(encoding="utf-8") + extra, encoding="utf-8")

    assert type(load_job_config(config_path, neuralls_settings)) is expected_type


@pytest.mark.parametrize(
    ("experiment_name", "model_name", "job_stem", "expected_run_id"),
    [
        ("Model_release-alpha", "TestModel", "special-model", "Model_release-alpha"),
        (None, "OnlyModelName", "model_only", "OnlyModelName"),
        (None, "", "bad-model", "bad-model"),
    ],
    ids=["experiment-name", "model-name", "job-stem"],
)
def test_run_id_is_the_experiment_then_model_name_then_job_stem(
    sample_data_config: Path,
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    experiment_name: str | None,
    model_name: str,
    job_stem: str,
    expected_run_id: str,
) -> None:
    """The assignment and its workspace run take the first name the job declares."""
    model_profile = _write_model_profile(tmp_path / "profile.toml", model_name=model_name)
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

    assert experiment.spec.assignment_id == expected_run_id
    assert experiment.workspace.run_id == expected_run_id


def test_workspace_fields(
    sample_model_config: Path,
    sample_data_config: Path,
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """Workspace paths are rooted under the dataset config's own id, not the
    case-registry alias — deliberately passing a different alias here
    (the filename stem, "data") than the dataset config's own id
    ("test-data") to guard against the two drifting apart on disk."""
    output_root = tmp_path / "output"
    output_root.mkdir()

    experiment = load_assignment(
        sample_model_config,
        DatasetFile(sample_data_config),
        neuralls_settings=neuralls_settings,
        output_root=output_root,
        identity=AssignmentIdentity(dataset_registry_id=sample_data_config.stem),
    )

    expected_root = output_root / "test-data" / "test-model"
    assert experiment.workspace.dataset_id == "test-data"
    assert experiment.workspace.run_id == "test-model"
    assert experiment.workspace.root_dir == expected_root
    assert experiment.workspace.checkpoint_dir == expected_root / "checkpoints"
    assert experiment.workspace.checkpoint_dir.exists()
    assert experiment.workspace.figures_dir.exists()
    assert experiment.workspace.predictions_dir.exists()


def test_settings_integration(
    sample_model_config: Path,
    sample_data_config: Path,
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """Training settings are patched with the workspace root."""
    output_root = tmp_path / "output"
    output_root.mkdir()

    experiment = load_assignment(
        sample_model_config,
        DatasetFile(sample_data_config),
        neuralls_settings=neuralls_settings,
        output_root=output_root,
        identity=AssignmentIdentity(dataset_registry_id=sample_data_config.stem),
    )

    assert (
        Path(experiment.settings.training.trainer.default_root_dir) == experiment.workspace.root_dir
    )
