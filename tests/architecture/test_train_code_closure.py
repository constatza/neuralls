"""The train stage's code dep holds no compare or dataset-generation code.

``pipeline/code/train.toml`` lists every module a ``train-*`` stage can execute, and DVC
retrains when one changes. A compare-only or generation-only module there makes an edit to the
comparison or to a generation strategy retrain every model. ``neuralls pipeline render --check``
keeps the file equal to the rendered closure.
"""

from __future__ import annotations

import tomllib

import pytest
from tests.architecture_support import REPO_ROOT

TRAIN_CLOSURE = REPO_ROOT / "pipeline" / "code" / "train.toml"

NON_TRAIN_MODULES = (
    "neuralls.composition.solvers",
    "neuralls.domain.solver.comparison",
    "neuralls.domain.solver.comparison_summary",
    "neuralls.domain.generation.orchestration",
    "neuralls.domain.generation.runner",
    "neuralls.domain.generation.strategies",
)
"""Compare and generation modules; a package excludes its submodules too."""


@pytest.mark.parametrize("module", NON_TRAIN_MODULES)
def test_train_closure_excludes_non_train_module(module: str) -> None:
    with TRAIN_CLOSURE.open("rb") as handle:
        modules = tomllib.load(handle)["modules"]
    leaked = sorted(name for name in modules if name == module or name.startswith(f"{module}."))
    assert leaked == []
