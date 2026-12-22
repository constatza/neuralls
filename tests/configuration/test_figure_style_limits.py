"""``FigureStyleConfig`` keeps ordered sample limits and rejects out-of-range values."""

from __future__ import annotations

from pydantic import ValidationError

from neuralls.platform.config.models.figure_style import FigureStyleConfig
from neuralls.shared.constants import MAX_LABEL_ROTATION_DEG


def _accepted(fields: dict[str, float]) -> bool:
    try:
        FigureStyleConfig.model_validate(fields)
    except ValidationError:
        return False
    return True


def test_sample_limits_and_rotation_must_be_in_range_and_order() -> None:
    cases = {
        "one-one": ({"min_box_samples": 1, "min_violin_samples": 1}, True),
        "ordered": ({"min_box_samples": 3, "min_violin_samples": 40}, True),
        "box-below-one": ({"min_box_samples": 0, "min_violin_samples": 30}, False),
        "violin-below-one": ({"min_box_samples": 5, "min_violin_samples": 0}, False),
        "out-of-order": ({"min_box_samples": 31, "min_violin_samples": 30}, False),
        "rotation-negative": ({"label_rotation_deg": -0.1}, False),
        "rotation-too-large": ({"label_rotation_deg": MAX_LABEL_ROTATION_DEG + 0.1}, False),
    }

    assert {name: _accepted(fields) for name, (fields, _) in cases.items()} == {
        name: accepted for name, (_, accepted) in cases.items()
    }
