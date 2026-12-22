"""The train stage's code dep holds no compare code.

``pipeline/code/train.toml`` lists every module a ``train-*`` stage can execute, and DVC
retrains when one changes. A compare-only module there makes an edit to the comparison retrain
every model. ``neuralls pipeline render --check`` keeps the file equal to the rendered closure.
"""

from __future__ import annotations

import tomllib

import pytest
from tests.architecture_support import REPO_ROOT

TRAIN_CLOSURE = REPO_ROOT / "pipeline" / "code" / "train.toml"

COMPARE_ONLY_MODULES = (
    "neuralls.composition.solvers",
    "neuralls.domain.solver.comparison",
    "neuralls.domain.solver.comparison_summary",
)


@pytest.mark.parametrize("compare_module", COMPARE_ONLY_MODULES)
def test_train_closure_excludes_compare_module(compare_module: str) -> None:
    with TRAIN_CLOSURE.open("rb") as handle:
        modules = tomllib.load(handle)["modules"]
    leaked = sorted(
        module
        for module in modules
        if module == compare_module or module.startswith(f"{compare_module}.")
    )
    assert leaked == []
