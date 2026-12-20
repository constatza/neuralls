"""``FigureStyleConfig`` keeps ordered sample limits and rejects out-of-range values."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.shared.constants import MAX_LABEL_ROTATION_DEG


@pytest.mark.parametrize(
    ("box", "violin"), [(1, 1), (5, 5), (3, 40)], ids=["one-one", "equal", "ordered"]
)
def test_sample_limits_in_order_are_kept(box: int, violin: int) -> None:
    config = FigureStyleConfig(min_box_samples=box, min_violin_samples=violin)

    assert (config.min_box_samples, config.min_violin_samples) == (box, violin)


@pytest.mark.parametrize(
    ("box", "violin"),
    [(0, 30), (5, 0), (31, 30)],
    ids=["box-below-one", "violin-below-one", "out-of-order"],
)
def test_sample_limits_out_of_order_or_below_one_are_rejected(box: int, violin: int) -> None:
    with pytest.raises(ValidationError):
        FigureStyleConfig(min_box_samples=box, min_violin_samples=violin)


@pytest.mark.parametrize("degrees", [-0.1, MAX_LABEL_ROTATION_DEG + 0.1])
def test_rotation_outside_bounds_is_rejected(degrees: float) -> None:
    with pytest.raises(ValidationError):
        FigureStyleConfig.model_validate({"label_rotation_deg": degrees})
