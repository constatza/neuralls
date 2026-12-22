"""A revision is marked dirty only by a change to code, configs or the rendered pipeline."""

from __future__ import annotations

import pytest

from neuralls.domain.pipeline.revision import checkout_revision_of

HEAD = "0fb17398" * 5


@pytest.mark.parametrize(
    ("porcelain", "revision"),
    [
        pytest.param([" M src/a.py"], f"{HEAD}-dirty", id="modified-source"),
        pytest.param(["?? pipeline/units/x.toml"], f"{HEAD}-dirty", id="untracked-unit"),
        pytest.param([" M dvc.lock"], HEAD, id="lock"),
        pytest.param(["?? results/x/"], HEAD, id="untracked-results"),
        pytest.param([], HEAD, id="clean"),
    ],
)
def test_only_code_paths_mark_a_revision_dirty(porcelain: list[str], revision: str) -> None:
    assert checkout_revision_of(HEAD, porcelain) == revision
