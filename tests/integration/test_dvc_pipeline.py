"""A rendered ``family-*``, ``dataset-*``, ``compare-*`` and ``report-*`` pipeline run by real
``dvc`` in a scratch checkout.

The checkout holds one toy family, one dataset globbing its construction members and one case
comparing a POD-CG method fitted on the dataset's train fold over its test fold. Each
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
from neuralls.composition.pipeline.checkout_render import load_case
from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.render import LoadedFamily, render_pipeline
from neuralls.composition.pipeline.runtime_versions import (
    PackagePin,
    ReleasePin,
    RuntimePackage,
    RuntimeVersions,
)
from neuralls.composition.pipeline.workspace import write_workspace
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import load_symbolic_family_config
from neuralls.platform.reporting.method_outcome import MethodCompleted
from neuralls.platform.reporting.report_sink import METHODS_FILE
from neuralls.platform.reporting.result_directory import read_outcome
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
JOB_CONFIG = Path("configs", "jobs", "pod.toml")
CASE_CONFIG = Path("configs", "cases", "toy", "default.toml")
COMPARE_PREFIX = "compare-toy-default-"
"""Every compare stage of the case; its one method's name ends the stage name."""
REPORT_STAGE = "report-toy-default"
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


JOB_TOML = """
[run]
type = "pod"

[pod]
rank = 1
"""


def _case_toml(rtol: float) -> str:
    return f"""
[comparison_baseline]
rtol = {rtol}
max_iterations = 50
fit_device = "cpu"
timing = {{ repeats = 1, warmup = 0 }}

[[datasets]]
path = "../../datasets/{DATASET}.toml"

[[jobs]]
id = "pod"
path = "../../jobs/pod.toml"

[[assignments]]
dataset = "{DATASET}"
job = "pod"

[[comparison_sweeps]]
id_prefix = "gaussian"
matrix_dataset = "{DATASET}"
selector = {{ kind = "first_n", n = 1 }}
rhs_source = {{ kind = "gaussian" }}
seed = 1
"""


def _dataset_toml(samples: int) -> str:
    return f"""
id = "{DATASET}"

[source]
problem = "Toy anisotropy"
matrix_path = "${{NEURALLS_RAW_DIR}}/families/{FAMILY}/construction/*.npz"

[generation]
seed = 7

[[generation.strategy]]
name = "neutral_ones"
samples = {samples}

[split]
test_ratio = 0.5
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

    def result_dirs(self) -> dict[Path, int]:
        """Every compare result directory, with its outcome file's modification time."""
        return {
            outcome.parent: outcome.stat().st_mtime_ns
            for outcome in sorted((self.root / "results").rglob("outcome.toml"))
        }

    def mtimes(self) -> dict[Path, int]:
        return {path: path.stat().st_mtime_ns for path in self.outs()}

    def report_mtime(self) -> int:
        """When the case's report directory was last written: its ``methods.toml``'s time."""
        return (self.root / "reports" / "toy" / "default" / METHODS_FILE).stat().st_mtime_ns


def _render(root: Path) -> None:
    """Render the checkout's family and case as ``neuralls pipeline render`` would."""
    roots = SymbolicRoots.for_checkout(root)
    family = load_symbolic_family_config(roots.repo_root / FAMILY_CONFIG, roots)
    rendered = render_pipeline(
        (load_case(roots.repo_root / CASE_CONFIG, roots),),
        (LoadedFamily(RepoPath(PurePosixPath(FAMILY_CONFIG.as_posix())), family),),
        read_source_tree(Path(neuralls.__file__).parent),
        RuntimeVersions((PackagePin(RuntimePackage.NUMPY, ReleasePin("2.3.5")),)),
        LAUNCHER,
        roots,
    )
    write_workspace(rendered, FsPipelineWorkspace(roots.repo_root))


def _write(root: Path, config: Path, text: str) -> None:
    (root / config).write_text(text, encoding="utf-8")


def _environment(tmp_path: Path, data: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _AMBIENT_VARIABLES}
    return env | {
        "XDG_CONFIG_HOME": str(tmp_path / "user-config"),
        "NEURALLS_RAW_DIR": str(data / "raw"),
        "NEURALLS_PROCESSED_DIR": str(data / "processed"),
        "NEURALLS_OUTPUT_DIR": str(data / "output"),
        "NEURALLS_ARCHIVE_DIR": str(data / "archive"),
        "CUDA_VISIBLE_DEVICES": "",
        "DVC_NO_ANALYTICS": "1",
    }


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    """A git checkout with DVC (no SCM), a family, a dataset and a case, rendered, machine written."""
    root = tmp_path / "checkout"
    data = tmp_path / "data"
    for config in (FAMILY_CONFIG, DATASET_CONFIG, JOB_CONFIG, CASE_CONFIG):
        (root / config).parent.mkdir(parents=True, exist_ok=True)
    _write(root, FAMILY_CONFIG, FAMILY_TOML)
    _write(root, DATASET_CONFIG, _dataset_toml(samples=4))
    _write(root, JOB_CONFIG, JOB_TOML)
    _write(root, CASE_CONFIG, _case_toml(rtol=1e-6))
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
    [result] = checkout.result_dirs()
    assert result.parent == checkout.root / "results" / "toy" / "default"
    assert isinstance(read_outcome(result), MethodCompleted)
    compare_stage = StageName.sanitize(f"{COMPARE_PREFIX}{result.name}").value
    assert checkout.stale_stages() == set()

    built = checkout.mtimes()
    compared = checkout.result_dirs()
    reported = checkout.report_mtime()
    checkout.dvc("repro")
    assert (checkout.mtimes(), checkout.result_dirs(), checkout.report_mtime()) == (
        built,
        compared,
        reported,
    )

    # The solver settings are in the method's compare unit only; its new result reruns the
    # report, which reads it.
    _write(checkout.root, CASE_CONFIG, _case_toml(rtol=1e-8))
    _render(checkout.root)
    assert checkout.stale_stages() == {compare_stage}
    checkout.dvc("repro")
    assert checkout.mtimes() == built
    rerun = checkout.result_dirs()
    assert rerun.keys() == compared.keys()
    assert rerun != compared
    assert checkout.report_mtime() != reported
    assert checkout.stale_stages() == set()

    # A regenerated dataset is byte-equal, but its generation took another wall time, which
    # the report charges the POD fit a share of: the report reruns, the compare stage does not.
    compared = checkout.result_dirs()
    reported = checkout.report_mtime()
    checkout.dvc("repro", "--force", DATASET_STAGE)
    assert checkout.outs() == first
    assert checkout.stale_stages() == {REPORT_STAGE}
    checkout.dvc("repro")
    assert checkout.result_dirs() == compared
    assert checkout.report_mtime() != reported

    _write(checkout.root, DATASET_CONFIG, _dataset_toml(samples=6))
    _render(checkout.root)
    assert checkout.stale_stages() == {DATASET_STAGE, compare_stage, REPORT_STAGE}
    family_files = {
        path: mtime for path, mtime in checkout.mtimes().items() if processed not in path.parents
    }
    checkout.dvc("repro", DATASET_STAGE)
    assert {
        path: mtime for path, mtime in checkout.mtimes().items() if processed not in path.parents
    } == family_files
    assert (processed / "split.json").read_bytes() != first[processed / "split.json"]
    assert checkout.stale_stages() == {compare_stage, REPORT_STAGE}
