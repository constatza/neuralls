"""Schema validation tests for NeuralPODCoarseningConfig.

Only schema/validity is tested here (per project convention: no tests
asserting on specific values inside a checked-in TOML) — parsing, discriminated
union resolution, the rank's mode-count rule, and the POD inner product's rules.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.coarsening import (
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)

WORKSPACE = Path("workspace")


@pytest.fixture
def neural_pod_fields() -> dict[str, object]:
    """Every field a NeuralPODCoarseningConfig needs besides its rank."""
    return {
        "dataset_dir": WORKSPACE / "params-dataset",
        "assignment": "net",
        "input_names": ("young_modulus",),
    }


def test_a_pod_rank_is_a_positive_mode_count(neural_pod_fields: dict[str, object]) -> None:
    """A rank is the coarse dimension, so a fraction, a float or zero is rejected."""

    def rejected_at(
        build: type[PODCoarseningConfig | NeuralPODCoarseningConfig], raw: dict
    ) -> list:
        with pytest.raises(ValidationError) as error:
            build.model_validate(raw)
        return [item["loc"] for item in error.value.errors()]

    ranks = (0.99, 10.0, 0)
    locations = [
        rejected_at(PODCoarseningConfig, {"dataset_dir": WORKSPACE, "rank": rank}) for rank in ranks
    ] + [
        rejected_at(NeuralPODCoarseningConfig, {**neural_pod_fields, "rank": rank})
        for rank in ranks
    ]

    assert locations == [[("rank",)]] * 6


def test_a_pod_slug_names_its_fit_and_the_dataset_it_is_fitted_on() -> None:
    """The inner product, cut and fit dataset each separate two otherwise equal POD methods."""
    expected = {
        "pod_rank10_n-1_data_fit": {},
        "pod_rank10_n-1_energy_data_fit": {"inner_product": "energy"},
        "pod_rank10_n5_data_fit": {"n_snapshots": 5},
    }

    assert {
        PODCoarseningConfig.model_validate(
            {"dataset_dir": WORKSPACE / "fit", "rank": 10, **fields}
        ).slug(): fields
        for fields in expected.values()
    } == expected


def test_a_pod_config_rejects_a_bad_cut_and_any_checkpoint_identity() -> None:
    """-1 keeps every snapshot; a POD basis is fitted in the comparison, never checkpointed."""

    def rejected_fields(fields: dict[str, object]) -> set:
        with pytest.raises(ValidationError) as error:
            PODCoarseningConfig.model_validate({"dataset_dir": WORKSPACE, **fields})
        return {item["loc"][:1] for item in error.value.errors()}

    cases = [{"n_snapshots": 0}, {"n_snapshots": -2}, {"assignment": "fit_job_1"}]

    assert [rejected_fields(fields) for fields in cases] == [
        {("n_snapshots",)},
        {("n_snapshots",)},
        {("assignment",)},
    ]
