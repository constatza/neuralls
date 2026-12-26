"""DVC runs a rendered checkout: each experiment from its own file, their shared data once."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import scipy.sparse as sp
import tomli_w
from tests.architecture_support import REPO_ROOT

from neuralls.composition.pipeline.checkout_render import load_case
from neuralls.composition.pipeline.code_closure import read_source_tree
from neuralls.composition.pipeline.loaded import LoadedCheckout
from neuralls.composition.pipeline.machine import write_machine
from neuralls.composition.pipeline.render import PRODUCTION_LAUNCHER, render_pipeline
from neuralls.composition.pipeline.runtime_versions import read_runtime_versions
from neuralls.composition.pipeline.workspace import write_workspace
from neuralls.domain.pipeline.lock import DvcLock, ExperimentLocks
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.pipeline_files import experiment_file
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dvc_lock import read_experiment_locks
from neuralls.platform.storage.pipeline_workspace import FsPipelineWorkspace

pytest.importorskip("dvc")
pytestmark = [pytest.mark.integration, pytest.mark.slow]

ONE, TWO = CaseConfigKey("toy", "one"), CaseConfigKey("toy", "two")
N_MATRICES = 20
SIZE = 12
DATASET = {
    "id": "toy",
    "source": {"problem": "Toy", "matrix_path": "${NEURALLS_RAW_DIR}/matrices/a_*.npz"},
    "generation": {"strategy": [{"name": "neutral_ones", "samples": N_MATRICES}]},
    "output": {"dataset_format": "hdf5"},
}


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
def machine_settings(tmp_path: Path) -> NeurallsSettings:
    """A machine whose raw root holds a few SPD matrices."""
    raw = tmp_path / "raw"
    (raw / "matrices").mkdir(parents=True)
    for index in range(N_MATRICES):
        matrix = sp.diags([-1.0, 3.0 + index, -1.0], [-1, 0, 1], shape=(SIZE, SIZE))
        sp.save_npz(raw / "matrices" / f"a_{index}.npz", matrix.tocsr())
    return NeurallsSettings(
        raw_dir=raw,
        processed_dir=tmp_path / "processed",
        output_dir=tmp_path / "output",
        archive_dir=tmp_path / "archive",
    )


@pytest.fixture
def run_dvc(tmp_path: Path, machine_settings: NeurallsSettings) -> Callable[..., None]:
    """Run ``dvc`` or ``git`` at the checkout root, on the machine of `machine_settings` alone."""
    bin_dir = Path(sys.executable).parent
    env = {
        **{key: value for key, value in os.environ.items() if not key.startswith("NEURALLS_")},
        "PATH": os.pathsep.join((str(bin_dir), os.environ["PATH"])),
        "HOME": str(tmp_path / "home"),
        "NEURALLS_RAW_DIR": str(machine_settings.raw_dir),
        "NEURALLS_PROCESSED_DIR": str(machine_settings.processed_dir),
        "NEURALLS_OUTPUT_DIR": str(machine_settings.output_dir),
        "NEURALLS_ARCHIVE_DIR": str(machine_settings.archive_dir),
    }

    def run(*command: str) -> None:
        done = subprocess.run(
            command,
            cwd=tmp_path / "checkout",
            env=env,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        assert done.returncode == 0, f"{done.stdout}\n{done.stderr}"

    return run


@pytest.fixture
def checkout(
    tmp_path: Path, machine_settings: NeurallsSettings, run_dvc: Callable[..., None]
) -> Path:
    """A git and DVC checkout holding the rendered pipeline of cases ``toy/one`` and ``toy/two``."""
    root = tmp_path / "checkout"
    configs = root / "configs"
    (configs / "datasets").mkdir(parents=True)
    (configs / "cases" / "toy").mkdir(parents=True)
    (configs / "datasets" / "toy.toml").write_text(tomli_w.dumps(DATASET), encoding="utf-8")
    roots = SymbolicRoots.for_checkout(root)
    cases = []
    for key, max_iterations in ((ONE, 20), (TWO, 30)):
        path = configs / "cases" / f"{key}.toml"
        path.write_text(tomli_w.dumps(_case(max_iterations)), encoding="utf-8")
        cases.append(load_case(path, roots))
    rendered = render_pipeline(
        cases,
        LoadedCheckout.of(cases, (), roots),
        read_source_tree(REPO_ROOT / "src" / "neuralls"),
        read_runtime_versions(REPO_ROOT / "uv.lock"),
        PRODUCTION_LAUNCHER,
    )
    write_workspace(rendered, FsPipelineWorkspace(root))
    run_dvc("git", "init", "-q")
    run_dvc("dvc", "init", "-q")
    write_machine(CheckoutRoot(root), machine_settings, 1)
    return root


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


def test_an_experiment_file_runs_the_data_stage_it_needs_and_a_second_one_reuses_it(
    checkout: Path, machine_settings: NeurallsSettings, run_dvc: Callable[..., None]
) -> None:
    """DVC fails a stage that leaves an out unwritten, so each run also proves that the outs an
    operation declares are the ones its work writes."""
    dataset = machine_settings.processed_dir / "toy" / "dataset.h5"

    run_dvc("dvc", "repro", experiment_file(ONE).render())
    built = dataset.stat().st_mtime_ns
    assert _locked(checkout, ONE) == ({"compare-jacobi", "report"}, {"dataset-toy"})
    assert not (checkout / "results" / "toy" / "two").exists()

    run_dvc("dvc", "repro", experiment_file(TWO).render())
    assert _locked(checkout, TWO) == ({"compare-jacobi", "report"}, {"dataset-toy"})
    assert dataset.stat().st_mtime_ns == built
