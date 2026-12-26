"""DVC runs a rendered checkout: each experiment from its own file, their shared data once."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import scipy.sparse as sp
import tomli_w
from tests.architecture_support import REPO_ROOT
from typer.testing import CliRunner

from neuralls.cli.main import app
from neuralls.composition.pipeline.checkout_render import write_rendered_checkout
from neuralls.composition.pipeline.machine import write_machine
from neuralls.domain.pipeline.lock import DvcLock, ExperimentLocks
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.pipeline_files import experiment_file
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dvc_lock import read_experiment_locks

pytest.importorskip("dvc")
pytestmark = pytest.mark.integration

ONE, TWO = CaseConfigKey("toy", "one"), CaseConfigKey("toy", "two")
N_MATRICES = 20
SIZE = 12
DATASET = {
    "id": "toy",
    "source": {"problem": "Toy", "matrix_path": "${NEURALLS_RAW_DIR}/matrices/a_*.npz"},
    "generation": {"strategy": [{"name": "neutral_ones", "samples": N_MATRICES}]},
    "output": {"dataset_format": "hdf5"},
}


DATA_STAGE = "pipeline/data/dvc.yaml:dataset-toy"
STARTED_STAGE = re.compile(r"^Running stage '([^']+)'", re.MULTILINE)
DVC_FAILURE = 255
"""``dvc repro``'s exit code when a stage fails, whatever the stage's own."""


def _stages(key: CaseConfigKey) -> list[str]:
    return [f"{experiment_file(key).render()}:{name}" for name in ("compare-jacobi", "report")]


def _case(max_iterations: int) -> dict[str, object]:
    return {
        "comparison_baseline": {
            "rtol": 1e-6,
            "max_iterations": max_iterations,
            "preconditioners": [{"name": "jacobi", "type": "jacobi"}],
        },
        "datasets": [{"path": "../../datasets/toy.toml"}],
        "comparison_sweeps": [
            {
                "id_prefix": "sweep",
                "matrix_dataset": "toy",
                "rhs_source": {"kind": "gaussian"},
                "seed": 0,
                "selector": {"kind": "first_n", "n": 1},
            }
        ],
    }


@pytest.fixture
def raw_matrices(tmp_path: Path) -> Path:
    """The machine's raw root's directory of a few SPD matrices."""
    matrices = tmp_path / "raw" / "matrices"
    matrices.mkdir(parents=True)
    for index in range(N_MATRICES):
        matrix = sp.diags([-1.0, 3.0 + index, -1.0], [-1, 0, 1], shape=(SIZE, SIZE))
        sp.save_npz(matrices / f"a_{index}.npz", matrix.tocsr())
    return matrices


@pytest.fixture
def machine_settings(tmp_path: Path, raw_matrices: Path) -> NeurallsSettings:
    """The machine's data roots."""
    return NeurallsSettings(
        raw_dir=raw_matrices.parent,
        processed_dir=tmp_path / "processed",
        output_dir=tmp_path / "output",
        archive_dir=tmp_path / "archive",
    )


@pytest.fixture
def checkout(
    tmp_path: Path, machine_settings: NeurallsSettings, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The working directory: a git and DVC checkout of cases ``toy/one`` and ``toy/two``,
    rendered, on the machine of `machine_settings`."""
    root = tmp_path / "checkout"
    configs = root / "configs"
    (configs / "datasets").mkdir(parents=True)
    (configs / "cases" / "toy").mkdir(parents=True)
    (configs / "datasets" / "toy.toml").write_text(tomli_w.dumps(DATASET), encoding="utf-8")
    for key, max_iterations in ((ONE, 20), (TWO, 30)):
        (configs / "cases" / f"{key}.toml").write_text(
            tomli_w.dumps(_case(max_iterations)), encoding="utf-8"
        )
    shutil.copytree(
        REPO_ROOT / "src" / "neuralls",
        root / "src" / "neuralls",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy(REPO_ROOT / "uv.lock", root)
    for name in tuple(os.environ):
        if name.startswith("NEURALLS_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEURALLS_RAW_DIR", str(machine_settings.raw_dir))
    monkeypatch.setenv("NEURALLS_PROCESSED_DIR", str(machine_settings.processed_dir))
    monkeypatch.setenv("NEURALLS_OUTPUT_DIR", str(machine_settings.output_dir))
    monkeypatch.setenv("NEURALLS_ARCHIVE_DIR", str(machine_settings.archive_dir))
    monkeypatch.chdir(root)
    for command in (("git", "init", "-q"), (sys.executable, "-m", "dvc", "init", "-q")):
        subprocess.run(command, check=True)
    write_rendered_checkout(root)
    write_machine(CheckoutRoot(root), machine_settings, 1)
    return root


@pytest.fixture
def neuralls_run(
    checkout: Path, capfd: pytest.CaptureFixture[str], request: pytest.FixtureRequest
) -> Callable[..., tuple[int, list[str]]]:
    """``neuralls run <arguments>`` in the checkout: its exit code and the stages DVC started."""

    def run(*arguments: str) -> tuple[int, list[str]]:
        result = CliRunner().invoke(app, ["run", *arguments])
        printed = capfd.readouterr()
        report = f"{result.output}\n{printed.out}\n{printed.err}"
        request.node.add_report_section("call", f"neuralls run {' '.join(arguments)}", report)
        return result.exit_code, STARTED_STAGE.findall(printed.out)

    return run


def _locked(checkout: Path, key: CaseConfigKey) -> tuple[set[str], set[str]]:
    """The stages the experiment's lock and the data lock record."""
    match read_experiment_locks(checkout, key):
        case ExperimentLocks(experiment=DvcLock() as experiment, data=DvcLock() as data):
            return (
                {name.value for name in experiment.stages},
                {name.value for name in data.stages},
            )
        case missing:
            raise AssertionError(missing)


def test_run_reproduces_an_experiment_and_the_data_it_shares(
    checkout: Path,
    raw_matrices: Path,
    neuralls_run: Callable[..., tuple[int, list[str]]],
) -> None:
    """The first run builds the data stage from the other file, the second experiment reuses it,
    and a run with nothing stale starts nothing. DVC fails a stage that leaves an out unwritten,
    so each run also proves that the outs an operation declares are the ones its work writes. A
    stage that fails ends the run with DVC's exit code."""
    matrix = raw_matrices / "a_0.npz"
    content = matrix.read_bytes()
    matrix.write_bytes(b"no archive")
    assert neuralls_run("toy/one") == (DVC_FAILURE, [DATA_STAGE])
    matrix.write_bytes(content)

    assert neuralls_run("toy/one") == (0, [DATA_STAGE, *_stages(ONE)])
    assert _locked(checkout, ONE) == ({"compare-jacobi", "report"}, {"dataset-toy"})
    assert not (checkout / "results" / "toy" / "two").exists()

    assert neuralls_run("toy/two") == (0, _stages(TWO))
    assert _locked(checkout, TWO) == ({"compare-jacobi", "report"}, {"dataset-toy"})

    assert neuralls_run("all") == (0, [])
    assert neuralls_run("all", "--dry") == (0, [])
    assert neuralls_run("toy/one:compare-*", "-f", "-s", "--dry") == (0, _stages(ONE)[:1])
