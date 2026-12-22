"""A rendered ``family-*`` and ``dataset-*`` pipeline run by real ``dvc`` in a scratch checkout.

The checkout holds one toy family and one dataset globbing its construction members. Each
``dvc`` and stage command runs in a subprocess whose data roots are under ``tmp_path`` and
whose user config directory is empty, so no profile of the machine running the test is read.
Run with ``uv run --group pipeline pytest -m integration``: ``dvc`` is in the ``pipeline``
dependency group.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pytest

import neuralls
from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.render import LoadedCase, LoadedFamily, render_pipeline
from neuralls.composition.pipeline.runtime_versions import (
    PackagePin,
    ReleasePin,
    RuntimePackage,
    RuntimeVersions,
)
from neuralls.composition.pipeline.workspace import write_workspace
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import load_symbolic_data_config, load_symbolic_family_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace

pytest.importorskip("dvc", reason="dvc is in the `pipeline` dependency group")

LAUNCHER = (sys.executable, "-m", "neuralls")
DVC = (sys.executable, "-m", "dvc")
FAMILY = "fam"
DATASET = "ds"
FAMILY_STAGE = f"family-{FAMILY}"
DATASET_STAGE = f"dataset-{DATASET}"
FAMILY_CONFIG = Path("configs", "families", f"{FAMILY}.toml")
DATASET_CONFIG = Path("configs", "datasets", f"{DATASET}.toml")
_AMBIENT_VARIABLES = ("NEURALLS_PROFILE", "MLFLOW_TRACKING_URI", "NEURALLS_ENV_FILE")

FAMILY_TOML = f"""
[family]
kind = "rotated_anisotropy"
side = 9
eps = 1e-3
angle_deg = [20.0, 40.0]

[members]
construction_seeds = [0, 1]
held_out_seeds = [100]

[output]
dir = "${{NEURALLS_RAW_DIR}}/families/{FAMILY}"
"""


def _dataset_toml(test_ratio: float) -> str:
    return f"""
id = "{DATASET}"

[source]
problem = "Toy anisotropy"
matrix_path = "${{NEURALLS_RAW_DIR}}/families/{FAMILY}/construction/*.npz"

[generation]
seed = 7

[[generation.strategy]]
name = "neutral_ones"
samples = 4

[split]
test_ratio = {test_ratio}
val_ratio = 0.0

[output]
dataset_format = "hdf5"
"""


@dataclass(frozen=True, slots=True)
class Checkout:
    """A scratch checkout with its data roots and the environment its commands run in."""

    root: Path
    data: Path
    env: Mapping[str, str]

    def run(self, *command: str) -> str:
        done = subprocess.run(
            command,
            cwd=self.root,
            env=dict(self.env),
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    def dvc(self, *args: str) -> str:
        return self.run(*DVC, *args)

    def stale_stages(self) -> set[str]:
        return set(json.loads(self.dvc("status", "--json")))

    def outs(self) -> dict[Path, bytes]:
        """Every data file the pipeline wrote, by path."""
        return {path: path.read_bytes() for path in sorted(self.data.rglob("*")) if path.is_file()}

    def mtimes(self) -> dict[Path, int]:
        return {path: path.stat().st_mtime_ns for path in self.outs()}


def _render(root: Path) -> None:
    """Render the checkout's family and dataset as ``neuralls pipeline render`` would."""
    roots = SymbolicRoots.for_checkout(root)
    family = load_symbolic_family_config(root / FAMILY_CONFIG, roots)
    dataset = load_symbolic_data_config(DatasetFile(root / DATASET_CONFIG), roots)
    rendered = render_pipeline(
        (LoadedCase(RepoPath(PurePosixPath("configs/cases/case.toml")), (dataset,)),),
        (LoadedFamily(RepoPath(PurePosixPath(FAMILY_CONFIG.as_posix())), family),),
        read_source_tree(Path(neuralls.__file__).parent),
        RuntimeVersions((PackagePin(RuntimePackage.NUMPY, ReleasePin("2.3.5")),)),
        LAUNCHER,
        roots,
    )
    write_workspace(rendered, FsPipelineWorkspace(roots.repo_root))


def _write_dataset_config(root: Path, test_ratio: float) -> None:
    (root / DATASET_CONFIG).write_text(_dataset_toml(test_ratio), encoding="utf-8")


def _environment(tmp_path: Path, data: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _AMBIENT_VARIABLES}
    return env | {
        "XDG_CONFIG_HOME": str(tmp_path / "user-config"),
        "NEURALLS_RAW_DIR": str(data / "raw"),
        "NEURALLS_PROCESSED_DIR": str(data / "processed"),
        "NEURALLS_OUTPUT_DIR": str(data / "output"),
        "CUDA_VISIBLE_DEVICES": "",
        "DVC_NO_ANALYTICS": "1",
    }


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    """A git checkout with DVC (no SCM), one family and one dataset, rendered, machine written."""
    root = tmp_path / "checkout"
    data = tmp_path / "data"
    (root / FAMILY_CONFIG).parent.mkdir(parents=True)
    (root / DATASET_CONFIG).parent.mkdir(parents=True)
    (root / FAMILY_CONFIG).write_text(FAMILY_TOML, encoding="utf-8")
    _write_dataset_config(root, test_ratio=0.0)
    _render(root)
    checkout = Checkout(root, data, _environment(tmp_path, data))
    checkout.run("git", "init", "--quiet")
    checkout.dvc("init", "--no-scm", "--quiet")
    checkout.dvc("config", "core.site_cache_dir", str(tmp_path / "dvc-site-cache"))
    checkout.run(*LAUNCHER, "pipeline", "machine", "--threads", "1")
    return checkout


@pytest.mark.integration
def test_dvc_builds_skips_reruns_only_what_changed_and_regenerates_byte_equal(
    checkout: Checkout,
) -> None:
    checkout.dvc("repro")
    first = checkout.outs()
    processed = checkout.data / "processed" / DATASET
    assert {path.relative_to(checkout.data).as_posix() for path in first} == {
        f"raw/families/{FAMILY}/construction/member-000.npz",
        f"raw/families/{FAMILY}/construction/member-001.npz",
        f"raw/families/{FAMILY}/held-out/member-100.npz",
        f"processed/{DATASET}/dataset.h5",
        f"processed/{DATASET}/split.json",
        f"processed/{DATASET}/manifest.json",
    }
    assert checkout.stale_stages() == set()

    built = checkout.mtimes()
    checkout.dvc("repro")
    assert checkout.mtimes() == built

    checkout.dvc("repro", "--force")
    assert checkout.outs() == first

    _write_dataset_config(checkout.root, test_ratio=0.5)
    _render(checkout.root)
    assert checkout.stale_stages() == {DATASET_STAGE}
    family_files = {
        path: mtime for path, mtime in checkout.mtimes().items() if processed not in path.parents
    }
    checkout.dvc("repro")
    assert {
        path: mtime for path, mtime in checkout.mtimes().items() if processed not in path.parents
    } == family_files
    assert (processed / "split.json").read_bytes() != first[processed / "split.json"]
    assert checkout.stale_stages() == set()
