"""Tests for lower-case DLKit experiment configuration loading."""

from __future__ import annotations

from pathlib import Path

from neuralls.platform.config.dlkit_bridge import load_job_config
from neuralls.platform.config.models.pod_job import (
    GlobalPODSection,
    PODJobConfig,
    PODRunSection,
)
from neuralls.shared.types import InnerProductKind

_POD_RECIPE = """\
[run]
type = "pod"

[pod]
rank = 8
inner_product = "energy"
"""


def test_a_pod_recipe_loads_as_a_pod_job(tmp_path: Path, neuralls_settings) -> None:
    """A `run.type = "pod"` job is a neuralls recipe, validated without dlkit."""
    job_path = tmp_path / "pod.toml"
    job_path.write_text(_POD_RECIPE, encoding="utf-8")

    assert load_job_config(job_path, neuralls_settings) == PODJobConfig(
        run=PODRunSection(type="pod"),
        pod=GlobalPODSection(rank=8, inner_product=InnerProductKind.ENERGY),
    )
