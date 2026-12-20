"""The facts codec round-trips typed values and validates on decode."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from neuralls.domain.presentation.methods import DatasetQualifiedMethodPresentation
from neuralls.domain.presentation.provenance import (
    DatasetGenerationProvenance,
    DatasetPresentation,
    DatasetSourceProvenance,
    DerivedSeed,
    ExplicitSeed,
    NoSeed,
    StrategyProvenance,
)
from neuralls.platform.storage.facts_codec import (
    StalePayloadReason,
    StalePresentationPayloadError,
    decode_dataset_presentation,
    decode_facts,
    decode_method_presentation,
    decode_recipe,
    encode_dataset_presentation,
    encode_facts,
    encode_method_presentation,
    encode_recipe,
)
from neuralls.shared.rhs_recipe import (
    DatasetRecipe,
    GaussianRecipe,
    RandomlyMasked,
    RawLhsRecipe,
    RawRhsRecipe,
    RawSourceIdentity,
    RhsRecipe,
    SinusoidalRecipe,
)
from neuralls.shared.scientific_description.catalog import (
    BETA,
    MODEL_ARCHITECTURE,
    PROBE_DISTRIBUTION,
    make_fact,
)
from neuralls.shared.scientific_description.models import (
    ScientificDescription,
    ValidatedLabel,
)
from neuralls.shared.system_scaling import DimensionFactor, GershgorinScaling
from neuralls.shared.types import GenerationStrategyKind


@pytest.fixture
def dataset() -> DatasetPresentation:
    """A two-strategy dataset exercising every fact kind."""
    return DatasetPresentation(
        source=DatasetSourceProvenance(
            ScientificDescription(
                "Spectral 3D field",
                facts=(make_fact(MODEL_ARCHITECTURE, ValidatedLabel("Net")),),
            )
        ),
        generation=DatasetGenerationProvenance(
            strategies=(
                StrategyProvenance(
                    GenerationStrategyKind.JACOBI_PROBES,
                    rows=5000,
                    parameters=(make_fact(PROBE_DISTRIBUTION, "gaussian"),),
                    seed=ExplicitSeed(7),
                ),
                StrategyProvenance(
                    GenerationStrategyKind.NORMAL,
                    rows=10,
                    parameters=(make_fact(BETA, 0.125),),
                    seed=DerivedSeed(),
                ),
                StrategyProvenance(
                    GenerationStrategyKind.KRYLOV, rows=3, parameters=(), seed=NoSeed()
                ),
            ),
            generated_rows=5013,
            scaling=GershgorinScaling(dimension_factor=DimensionFactor.ONE),
            root_seed=99,
        ),
    )


def test_dataset_presentation_round_trips_exactly(dataset: DatasetPresentation) -> None:
    assert decode_dataset_presentation(encode_dataset_presentation(dataset)) == dataset


def _relabelled(value: str) -> list[dict[str, object]]:
    payload = encode_facts((make_fact(MODEL_ARCHITECTURE, ValidatedLabel("Net")),))
    payload[0]["value"] = value
    return payload


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ([{"key": "mystery", "kind": "integer", "value": 1}], KeyError),
        (_relabelled("bad_name"), ValueError),
    ],
    ids=["unregistered-key", "label-revalidated"],
)
def test_facts_are_revalidated_on_decode(
    payload: list[dict[str, object]], error: type[Exception]
) -> None:
    with pytest.raises(error):
        decode_facts(payload)


def _set_scaling_kind(generation: dict[str, Any]) -> None:
    generation["scaling"] = {"kind": "l2"}


def _disagree_with_the_total(generation: dict[str, Any]) -> None:
    """Kills: trusting a stored total over the per-strategy rows."""
    generation["strategies"][0]["rows"] = 4999


def _set_seed_kind(generation: dict[str, Any]) -> None:
    generation["strategies"][0]["seed"] = {"kind": "random"}


@pytest.mark.parametrize(
    ("corrupt", "error", "pattern"),
    [
        (_set_scaling_kind, ValidationError, None),
        (_disagree_with_the_total, ValueError, "sum to"),
        (_set_seed_kind, ValueError, "seed kind"),
    ],
    ids=["unknown-scaling-kind", "rows-disagree-with-total", "unknown-seed-kind"],
)
def test_a_corrupt_dataset_presentation_is_rejected_on_decode(
    dataset: DatasetPresentation,
    corrupt: Callable[[dict[str, Any]], None],
    error: type[Exception],
    pattern: str | None,
) -> None:
    payload = encode_dataset_presentation(dataset)
    corrupt(payload["generation"])

    with pytest.raises(error, match=pattern):
        decode_dataset_presentation(payload)


def test_rows_and_seeds_are_stored_once_and_the_count_is_not_a_fact(
    dataset: DatasetPresentation,
) -> None:
    payload = encode_dataset_presentation(dataset)
    strategies = payload["generation"]["strategies"]

    assert [strategy["rows"] for strategy in strategies] == [5000, 10, 3]
    assert [strategy["seed"]["kind"] for strategy in strategies] == ["explicit", "derived", "none"]
    assert strategies[0]["seed"]["value"] == 7
    assert payload["generation"]["root_seed"] == 99
    assert [strategy["parameters"] for strategy in strategies] == [
        [{"key": "probe_distribution", "kind": "text", "value": "gaussian"}],
        [{"key": "beta", "kind": "decimal", "value": 0.125}],
        [],
    ]


@pytest.mark.parametrize(
    "recipe",
    [
        GaussianRecipe(-1.5, 2e-05, RandomlyMasked(0.1)),
        SinusoidalRecipe(6.283185307179586),
        RawLhsRecipe(RawSourceIdentity(3, "0123456789abcdef")),
        RawRhsRecipe(RawSourceIdentity(0, "ff"), RandomlyMasked(0.5)),
        DatasetRecipe(),
    ],
)
def test_recipe_round_trips_exactly_through_json(recipe: RhsRecipe) -> None:
    assert decode_recipe(json.loads(json.dumps(encode_recipe(recipe)))) == recipe


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"kind": "uniform", "mask": {"kind": "none"}}, "Unknown recipe kind 'uniform'"),
        ({"kind": "dataset", "mask": {"kind": "banded"}}, "Unknown recipe mask kind 'banded'"),
    ],
    ids=["kind", "mask"],
)
def test_an_unknown_recipe_kind_or_mask_is_rejected_on_decode(
    payload: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        decode_recipe(payload)


def test_a_qualified_method_stored_before_fit_rows_is_rejected_as_stale(
    dataset: DatasetPresentation,
) -> None:
    payload = encode_method_presentation(
        DatasetQualifiedMethodPresentation(ScientificDescription("POD"), dataset, fit_rows=10)
    )
    del payload["fit_rows"]

    with pytest.raises(StalePresentationPayloadError) as error:
        decode_method_presentation(payload)

    assert error.value.reason is StalePayloadReason.PREDATES_FIT_ROWS
