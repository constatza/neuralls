"""Config loading smoke tests for training sections."""

from __future__ import annotations

import tomllib
from pathlib import Path

from neuralls.composition.assignments.assembler import AssignmentIdentity, load_assignment
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings

MINIMAL_FFNN_CONFIG = """
[run]
type = "train"
seed = 42
model = "model-profile.toml"
data = "model-profile.toml"

[training.trainer]
max_epochs = 1
[[training.trainer.callbacks]]
name = "EarlyStopping"
[[training.metrics]]
name = "RelativeVectorNormError"
"""


def test_training_sections_round_trip(tmp_path: Path, neuralls_settings: NeurallsSettings) -> None:
    """Ensure load_assignment preserves trainer callbacks/metrics from a temporary file."""
    # Create necessary directories that dlkit expects
    (tmp_path / "output").mkdir()

    config_content = MINIMAL_FFNN_CONFIG

    # Setup temporary config file
    config_path = tmp_path / "linear.toml"
    config_path.write_text(config_content, encoding="utf-8")

    profile_content = """
[model]
name = "ScaleEquivariantFFNN"

[data]
name = "FlexibleDataset"

[data.module]
name = "ArrayDataModule"
"""
    model_profile = tmp_path / "model-profile.toml"
    model_profile.write_text(profile_content, encoding="utf-8")

    with config_path.open("rb") as fh:
        raw_config = tomllib.load(fh)

    raw_training = raw_config.get("training", {})
    raw_trainer = raw_training.get("trainer", {})
    raw_callbacks = tuple(raw_trainer.get("callbacks", ()))
    expected_callback_names = tuple(cb.get("name") for cb in raw_callbacks)

    raw_metrics = tuple(raw_training.get("metrics", ()))
    expected_metric_names = tuple(m.get("name") for m in raw_metrics)

    # Create dummy data config
    data_path = tmp_path / "data.toml"
    data_path.write_text(
        'id="dummy_dataset"\n[source]\nmatrix_path="matrix.txt"\n', encoding="utf-8"
    )

    experiment = load_assignment(
        config_path,
        data_source=DatasetFile(data_path),
        neuralls_settings=neuralls_settings,
        output_root=tmp_path / "output",
        identity=AssignmentIdentity(dataset_registry_id=data_path.stem),
    )
    settings = experiment.settings
    training = settings.training
    assert training is not None, "training section missing"
    assert settings.data is not None, "data section missing"

    actual_callback_names = tuple(cb.name for cb in training.trainer.callbacks)
    assert actual_callback_names[: len(expected_callback_names)] == expected_callback_names
    assert actual_callback_names[-1] == "RetainedCheckpointCopy"

    actual_metric_names = tuple(metric.name for metric in training.metrics)
    assert actual_metric_names == expected_metric_names

    dataset_name = tomllib.loads(profile_content).get("data", {}).get("name")
    assert settings.data.name == dataset_name
