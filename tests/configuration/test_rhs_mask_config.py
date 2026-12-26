"""The RHS mask is a sum type carried by every RHS source kind."""

from __future__ import annotations

from pydantic import TypeAdapter, ValidationError

from neuralls.platform.config.models.comparison import (
    RHS_SOURCE_MODEL_BY_KIND,
    ComparisonRhsSourceModel,
    GaussianRhsSourceModel,
    RandomMask,
)
from neuralls.shared.types import ComparisonRhsSourceKind

_SOURCE = TypeAdapter(ComparisonRhsSourceModel)

_REQUIRED_PARAMS: dict[ComparisonRhsSourceKind, dict[str, object]] = {
    ComparisonRhsSourceKind.GAUSSIAN: {},
    ComparisonRhsSourceKind.SINUSOIDAL: {"omega": 6.28},
    ComparisonRhsSourceKind.RAW_LHS: {"path": "/x", "row_kind": "standard"},
    ComparisonRhsSourceKind.RAW_RHS: {"path": "/x", "row_kind": "standard"},
    ComparisonRhsSourceKind.DATASET: {},
}


def test_a_density_is_in_zero_to_a_half() -> None:
    def accepted(density: float) -> bool:
        try:
            RandomMask(density=density)
        except ValidationError:
            return False
        return True

    densities = (0.0, -0.1, 0.5, 0.51, 1.0)

    assert [accepted(density) for density in densities] == [False, False, True, False, False]


def test_every_kind_accepts_a_mask() -> None:
    assert set(_REQUIRED_PARAMS) == set(RHS_SOURCE_MODEL_BY_KIND)
    for kind, params in _REQUIRED_PARAMS.items():
        source = _SOURCE.validate_python(
            {"kind": kind, **params, "mask": {"kind": "random", "density": 0.2}}
        )

        assert source.mask == RandomMask(density=0.2), kind


def test_a_dumped_mask_validates_back_to_the_same_source() -> None:
    source = GaussianRhsSourceModel(mask=RandomMask(density=0.3))

    dumped = source.model_dump(exclude={"kind"})

    assert dumped["mask"] == {"kind": "random", "density": 0.3}
    assert GaussianRhsSourceModel.model_validate({"kind": "gaussian", **dumped}) == source
