"""Render a toy checkout from in-memory configs, as `neuralls pipeline render` renders this one."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path

import tomli_w

from neuralls.composition.pipeline.checkout_render import render_checkout
from neuralls.composition.pipeline.render import RenderedPipeline
from neuralls.composition.pipeline.workspace import write_workspace
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace
from tests.architecture_support import REPO_ROOT


def render_toy_checkout(
    root: Path, configs: Mapping[str, Mapping[str, object]]
) -> RenderedPipeline:
    """Write ``configs``, each under its path below ``configs/``, and render them into ``root``.

    The package source and ``uv.lock``, which every render reads, are copies of this checkout's.
    """
    for name, table in configs.items():
        path = root / "configs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tomli_w.dumps(table), encoding="utf-8")
    shutil.copytree(
        REPO_ROOT / "src" / "neuralls",
        root / "src" / "neuralls",
        ignore=shutil.ignore_patterns("__pycache__"),
        dirs_exist_ok=True,
    )
    shutil.copy(REPO_ROOT / "uv.lock", root)
    rendered = render_checkout(SymbolicRoots.for_checkout(root))
    write_workspace(rendered, FsPipelineWorkspace(root))
    return rendered
