"""Tests for `pod_color_key`, the plot colour key of POD comparisons.

A POD sweep over many fit datasets in one comparison plot needs a colour key per
entry beyond just its family — see
`neuralls.platform.reporting.series_style.resolve_styles`. These pin what
`pod_color_key` extracts from a raw preconditioner config, and that it stays
`None` for anything that isn't POD.
"""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.comparison.models import canonical_method_config
from neuralls.platform.config.models.coarsening import (
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
    parse_preconditioner_config,
)
from neuralls.platform.config.models.preconditioner_family import (
    pod_color_key,
    preconditioner_family,
)
from neuralls.platform.reporting.benchmark_events import METHOD_NAME_KEY

POD_DATASET_DIR = Path("workspace") / "gaussian-cg0-rectangular-high-condition"
"""A stand-in POD fit-dataset directory (no validator requires it exist yet)."""

JACOBI = StandardPreconditionerConfig(type=PreconditionerType.JACOBI)
"""A non-AMG preconditioner config — no coarsening/dataset concept at all."""


def test_a_pod_color_key_is_its_fit_dataset_and_other_configs_have_none() -> None:
    pod = AMGPreconditionerConfig(
        coarsening=PODCoarseningConfig(dataset_dir=POD_DATASET_DIR, rank=8)
    )
    neural_pod = AMGPreconditionerConfig(
        coarsening=NeuralPODCoarseningConfig(
            dataset_dir=POD_DATASET_DIR, input_names=("params",), assignment="pod"
        )
    )

    assert [pod_color_key(config) for config in (pod, neural_pod, JACOBI)] == [
        str(POD_DATASET_DIR),
        str(POD_DATASET_DIR),
        None,
    ]


def _stored(config: PreconditionerConfig) -> PreconditionerConfig:
    """The config as a report sees it: parsed back from the persisted canonical form."""
    persisted = canonical_method_config(config)
    del persisted[METHOD_NAME_KEY]
    return parse_preconditioner_config(persisted)


def _pod(directory: Path) -> AMGPreconditionerConfig:
    return AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=directory, rank=8))


def test_stored_config_keeps_family_and_missing_keys() -> None:
    """Family survives the persisted form; non-POD configs stay unkeyed."""
    pod = _pod(POD_DATASET_DIR)
    neural_pod = AMGPreconditionerConfig(
        coarsening=NeuralPODCoarseningConfig(
            dataset_dir=POD_DATASET_DIR, input_names=("params",), assignment="pod"
        )
    )
    for config in (pod, neural_pod, JACOBI):
        assert preconditioner_family(_stored(config)) == preconditioner_family(config)
    assert pod_color_key(_stored(JACOBI)) is None


def test_stored_config_color_key_is_the_fit_datasets_id() -> None:
    """The persisted config names its fit dataset by id, wherever the machine keeps it."""
    assert pod_color_key(_stored(_pod(Path("processed", "gaussian")))) == "gaussian"
