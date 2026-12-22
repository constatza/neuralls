"""A comparison method's data source from its config: fitted inside the comparison, or none."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.comparison.method_data_origin import (
    InlineFit,
    NoFitData,
    method_data_source,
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
from tests.comparison_support import no_trained_model


def test_bare_methods_have_no_fit_data() -> None:
    bare: tuple[PreconditionerConfig, ...] = (
        StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
        IC0PreconditionerConfig(),
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()),
    )
    assert [method_data_source(cfg, no_trained_model) for cfg in bare] == [NoFitData()] * 3


def test_pod_is_fitted_inline_from_its_snapshot_dataset() -> None:
    cfg = AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=Path("fit-dataset")))
    assert method_data_source(cfg, no_trained_model) == InlineFit(
        PODCoarseningConfig(dataset_dir=Path("fit-dataset"))
    )
