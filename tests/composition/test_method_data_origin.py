"""A comparison method's data origin: fitted inside the comparison, or none."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.comparison.method_data_origin import (
    InlineFit,
    NoFitData,
    resolve_method_data_origin,
)
from neuralls.platform.config.models.coarsening import (
    AggregationCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    IC0PreconditionerConfig,
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)


@pytest.mark.parametrize(
    "cfg",
    [
        StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
        StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
        IC0PreconditionerConfig(),
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()),
    ],
)
def test_bare_methods_have_no_fit_data(cfg: PreconditionerConfig) -> None:
    assert isinstance(resolve_method_data_origin(cfg), NoFitData)


def test_pod_is_fitted_inline_from_its_snapshot_dataset() -> None:
    cfg = AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=Path("fit-dataset")))
    assert resolve_method_data_origin(cfg) == InlineFit(
        PODCoarseningConfig(dataset_dir=Path("fit-dataset"))
    )
