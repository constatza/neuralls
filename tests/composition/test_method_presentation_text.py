"""A method's legend and its stored facts come from its typed presentation, never from ids."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.assignments.presentation_preflight import (
    prepare_comparison_presentation,
)
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.render import render_title
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.reporting.figure_text import method_legend
from neuralls.shared.scientific_description.policy import LEGEND_PROFILE, NotationPolicy
from tests.fakes.fit_data import FakeFitData
from tests.fakes.split_store import InMemorySplitStore

PLAIN = NotationPolicy.default()
FIT_DIR = Path("pod-fit")
DATASET_TEXT = "Test problem | CG Errors (k=20, N=100)"


@pytest.mark.parametrize(
    ("kind", "expected"),
    [(PreconditionerType.IDENTITY, "Identity"), (PreconditionerType.JACOBI, "Jacobi")],
)
def test_bare_method_legend_and_run_name_keep_comparison_scope_separate(
    kind: PreconditionerType,
    expected: str,
    dataset_presentation: DatasetPresentation,
) -> None:
    cfg = StandardPreconditionerConfig(type=kind)
    prepared = prepare_comparison_presentation(
        [cfg],
        {cfg.name: NoFitData()},
        ComparisonScopePresentation(dataset_presentation),
        lambda path: pytest.fail("unexpected fit dataset read"),
        InMemorySplitStore(),
        fit_data=FakeFitData(),
    )
    method = prepared.methods[0].compact
    assert method_legend({cfg.name: method}, PLAIN).label(cfg.name) == expected
    assert render_title(prepared.scope, LEGEND_PROFILE, PLAIN).text == DATASET_TEXT
