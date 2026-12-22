"""A persisted method config reads back into the config it was written from."""

from __future__ import annotations

import tomllib

import tomli_w

from neuralls.composition.comparison.models import canonical_method_config
from neuralls.platform.config.models.preconditioner import (
    NeuralPreconditionerConfig,
    parse_preconditioner_config,
)
from neuralls.platform.reporting.benchmark_events import METHOD_NAME_KEY


def test_a_persisted_neural_method_reads_back_as_written() -> None:
    config = NeuralPreconditionerConfig(assignment="a", extra_input_names=("params",))

    stored = tomllib.loads(tomli_w.dumps(canonical_method_config(config)))
    stored.pop(METHOD_NAME_KEY)

    assert parse_preconditioner_config(stored) == config
