"""DVC runs a rendered checkout: each experiment from its own file, their shared data once."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path, PurePath, PurePosixPath

import pytest
import scipy.sparse as sp
from tests.fakes.publish_store import RecordingPublishStore
from tests.fakes.run_writer import RecordingRunWriter
from tests.toy_checkout_support import render_toy_checkout
from typer.testing import CliRunner

from neuralls.cli.main import app
from neuralls.composition.pipeline.machine import write_machine
from neuralls.composition.publishing.locked_outs import ChangedOutError
from neuralls.composition.publishing.publish import (
    Published,
    PublishOutcome,
    PublishTracking,
    publish_report,
)
from neuralls.composition.publishing.verified_report import RemovedStage, Superseded
from neuralls.domain.pipeline.lock import DvcLock, ExperimentLocks, NewerInput
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.revision import LockModified
from neuralls.domain.pipeline.stage import StageAddress, StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.pipeline_files import DATA_FILE, experiment_file
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import fallback_store
from neuralls.platform.reporting.methods_file import METHODS_FILE
from neuralls.platform.reporting.report_layout import report_location
from neuralls.platform.storage.dvc_files import read_experiment_stages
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


DATA_STAGE = StageAddress(DATA_FILE, StageName("dataset-toy"))
STARTED_STAGE = re.compile(r"^Running stage '([^']+):([^':]+)'", re.MULTILINE)
"""The ``dvc.yaml`` and the name of a stage DVC says it runs."""
DVC_FAILURE = 255
"""``dvc repro``'s exit code when a stage fails, whatever the stage's own."""


def _stages(key: CaseConfigKey) -> list[StageAddress]:
    return [
        StageAddress(experiment_file(key), StageName(name)) for name in ("compare-jacobi", "report")
    ]


def _started_stages(printed: str) -> list[StageAddress]:
    """The stages DVC printed that it runs, in order.

    DVC prints a stage's ``dvc.yaml`` with the separator of the platform it runs on, a
    backslash on Windows, so the printed file is read as a path of this platform and
    compared as the checkout-relative path it names, never as text.
    """
    return [
        StageAddress(RepoPath(PurePosixPath(PurePath(file).as_posix())), StageName(name))
        for file, name in STARTED_STAGE.findall(printed)
    ]


def _case(max_iterations: int, method: str = "jacobi") -> dict[str, object]:
    return {
        "comparison_baseline": {
            "rtol": 1e-6,
            "max_iterations": max_iterations,
            "preconditioners": [{"type": method}],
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
    render_toy_checkout(
        root,
        {
            "datasets/toy.toml": DATASET,
            f"cases/{ONE}.toml": _case(max_iterations=20),
            f"cases/{TWO}.toml": _case(max_iterations=30),
        },
    )
    for name in tuple(os.environ):
        if name.startswith("NEURALLS_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEURALLS_RAW_DIR", str(machine_settings.raw_dir))
    monkeypatch.setenv("NEURALLS_PROCESSED_DIR", str(machine_settings.processed_dir))
    monkeypatch.setenv("NEURALLS_OUTPUT_DIR", str(machine_settings.output_dir))
    monkeypatch.setenv("NEURALLS_ARCHIVE_DIR", str(machine_settings.archive_dir))
    monkeypatch.chdir(root)
    author = ("-c", "user.name=toy", "-c", "user.email=toy@example.com")
    for command in (
        ("git", "init", "-q"),
        ("git", *author, "commit", "-q", "--allow-empty", "-m", "toy"),
        (sys.executable, "-m", "dvc", "init", "-q"),
    ):
        subprocess.run(command, check=True)
    write_machine(CheckoutRoot(root), machine_settings, 1)
    return root


@pytest.fixture
def neuralls_run(
    checkout: Path, capfd: pytest.CaptureFixture[str], request: pytest.FixtureRequest
) -> Callable[..., tuple[int, list[StageAddress]]]:
    """``neuralls run <arguments>`` in the checkout: its exit code and the stages DVC started."""

    def run(*arguments: str) -> tuple[int, list[StageAddress]]:
        result = CliRunner().invoke(app, ["run", *arguments])
        printed = capfd.readouterr()
        report = f"{result.output}\n{printed.out}\n{printed.err}"
        request.node.add_report_section("call", f"neuralls run {' '.join(arguments)}", report)
        return result.exit_code, _started_stages(printed.out)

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


def _publish(checkout: Path, key: CaseConfigKey) -> tuple[PublishOutcome, list[str]]:
    """Publish the experiment's report into memory; what it did and the methods it logged."""
    writer = RecordingRunWriter()
    outcome = publish_report(
        checkout / report_location(key),
        CheckoutRoot(checkout),
        lambda: PublishTracking(RecordingPublishStore(writer), writer),
        datetime(2026, 12, 22),
        LockModified(),
        read_experiment_locks(checkout, key),
        read_experiment_stages(checkout, key),
    )
    methods = [run.tags["method_id"] for run in writer.runs.values() if "method_id" in run.tags]
    return outcome, methods


def test_run_reproduces_an_experiment_and_the_data_it_shares(
    checkout: Path,
    raw_matrices: Path,
    machine_settings: NeurallsSettings,
    neuralls_run: Callable[..., tuple[int, list[StageAddress]]],
) -> None:
    """The first run builds the data stage from the other file, the second experiment reuses it,
    and a run with nothing stale starts nothing. DVC fails a stage that leaves an out unwritten,
    so each run also proves that the outs an operation declares are the ones its work writes. A
    stage that fails ends the run with DVC's exit code. What a run wrote is what its lock records,
    so its report can be published, until a compare or the data runs again without the report, or a
    method it lists leaves the case."""
    matrix = raw_matrices / "a_0.npz"
    content = matrix.read_bytes()
    matrix.write_bytes(b"no archive")
    assert neuralls_run("toy/one") == (DVC_FAILURE, [DATA_STAGE])
    matrix.write_bytes(content)

    assert neuralls_run("toy/one") == (0, [DATA_STAGE, *_stages(ONE)])
    assert _locked(checkout, ONE) == ({"compare-jacobi", "report"}, {"dataset-toy"})
    assert not (checkout / "results" / "toy" / "two").exists()
    assert _publish(checkout, ONE) == (Published("run-1"), ["jacobi"])

    assert neuralls_run("toy/two") == (0, _stages(TWO))
    assert _locked(checkout, TWO) == ({"compare-jacobi", "report"}, {"dataset-toy"})

    assert neuralls_run("all") == (0, [])
    assert neuralls_run("all", "--dry") == (0, [])
    assert neuralls_run("toy/one:compare-*", "-f", "-s", "--dry") == (0, _stages(ONE)[:1])

    assert neuralls_run("toy/one:compare-*", "-f", "-s") == (0, _stages(ONE)[:1])
    compare, report = StageName("compare-jacobi"), StageName("report")
    retimed = NewerInput(report, compare, "results/toy/one/compare/jacobi")
    assert _publish(checkout, ONE) == (Superseded(retimed), [])
    skipped = CliRunner().invoke(app, ["publish", str(checkout / report_location(ONE))])
    assert skipped.exit_code == 0, skipped.output
    assert not fallback_store(machine_settings.output_dir).db.exists()

    matrix.write_bytes((raw_matrices / "a_1.npz").read_bytes())
    assert neuralls_run("data", "-f") == (0, [DATA_STAGE])
    dataset = (machine_settings.processed_dir / "toy" / "dataset.h5").as_posix()
    rebuilt = NewerInput(compare, StageName("dataset-toy"), dataset)
    assert _publish(checkout, TWO) == (Superseded(rebuilt), [])

    render_toy_checkout(
        checkout, {f"cases/{TWO}.toml": _case(max_iterations=30, method="identity")}
    )
    shutil.rmtree(checkout / "results" / "toy" / "two" / "compare" / "jacobi")
    assert _publish(checkout, TWO) == (Superseded(RemovedStage(compare)), [])
    skipped = CliRunner().invoke(app, ["publish", str(checkout / report_location(TWO))])
    assert skipped.exit_code == 0, skipped.output
    (checkout / report_location(TWO) / METHODS_FILE).write_text("", encoding="utf-8")
    with pytest.raises(ChangedOutError):
        _publish(checkout, TWO)
