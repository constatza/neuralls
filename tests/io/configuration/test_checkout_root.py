"""A config's checkout root is the nearest ancestor holding ``.git``."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.platform.config import checkout
from neuralls.platform.config.checkout import (
    CheckoutNotFoundError,
    CheckoutRoot,
    find_checkout_root,
)


@pytest.mark.parametrize("marker_is_file", [False, True], ids=["clone", "worktree"])
def test_the_nearest_ancestor_with_git_is_the_root(tmp_path: Path, marker_is_file: bool) -> None:
    outer = tmp_path / "outer"
    inner = outer / "repo"
    (outer / ".git").mkdir(parents=True)
    marker = inner / ".git"
    inner.mkdir()
    if marker_is_file:
        marker.write_text("gitdir: elsewhere\n", encoding="utf-8")
    else:
        marker.mkdir()

    config = inner / "configs" / "cases" / "case.toml"

    assert find_checkout_root(config) == CheckoutRoot(inner.resolve())


def test_a_config_outside_any_checkout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pytest's basetemp may itself lie inside a git checkout, so the marker searched for is one
    # no ancestor of it holds.
    monkeypatch.setattr(checkout, "GIT_MARKER", f".git-absent-{tmp_path.name}")
    config = tmp_path / "configs" / "case.toml"

    with pytest.raises(CheckoutNotFoundError) as error:
        find_checkout_root(config)

    assert error.value.config_path == config.resolve()
