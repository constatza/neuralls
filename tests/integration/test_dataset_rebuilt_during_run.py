"""A dataset every checkout shares is rebuilt while a run uses it, or after one made something of it.

HDF5's lock refuses such a rebuild where the file system supports it. The rebuild is forced here
by copying another build's files over the dataset, as if the lock did nothing: the run must see
that its dataset changed and keep none of its output, and a model or result made before the
rebuild is refused. dlkit's sweep is stood in for by one that
records its runs in a real store; everything neuralls does around it is real.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import numpy as np
import pytest
import tomli_w
from dlkit.common import ChildPlannedEvent, ChildSuccess, LifecycleHooks
from dlkit.common.results import MultiRunResult
from dlkit.common.results import TrainingResult as DlkitTrainingResult
from dlkit.engine.workflows.multi_run import MultiRunSpec
from mlflow.tracking import MlflowClient
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

from neuralls.composition.assignments import (
    comparison_execute,
    comparison_report,
    evaluation,
    training_batch,
)
from neuralls.composition.assignments.case_models import case_trained_models
from neuralls.composition.assignments.comparison_batch import run_comparison_batch
from neuralls.composition.assignments.comparison_report import StaleResultDataError, run_case_report
from neuralls.composition.assignments.evaluation import eval_batch
from neuralls.composition.assignments.training_batch import Trained, TrainingFailed, train_case
from neuralls.composition.comparison._preconditioner_setup import RealizedFactCaptureError
from neuralls.composition.comparison.trained_methods import (
    StaleFitReason,
    StaleFitRecordError,
    recorded_model,
)
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.domain.pipeline.operation import COMPARE, TRAIN
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.domain.solver.models.fit_record import FitRecord, Untracked
from neuralls.platform.config.case_path import CaseConfigKey, CaseConfigPath
from neuralls.platform.config.loaders import TRACKING_CONFIG, load_case_config
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.pipeline_files import subject_address
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.result_envelope import OUTCOME_FILE
from neuralls.platform.storage.dataset_hold import DatasetChangedError
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.manifest_io import read_dataset_version
from neuralls.platform.storage.trained_model import (
    TrainedModelFiles,
    TrainedModels,
    checkpoint_archive,
    checkpoint_md5,
    read_fit_record,
    write_fit_record,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME
from neuralls.shared.digest import content_digest
from neuralls.shared.types import AssignmentId, DatasetId, MatrixId, PreconditionerName
from neuralls.shared.workflow_failures import (
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
)

pytestmark = pytest.mark.integration

ASSIGNMENT = AssignmentId("net")
DATASET = DatasetId("shared")
SEED = 42
OTHER_SEED = 7
DIMENSION = 3
BASELINE = {
    "rtol": 1e-6,
    "atol": 1e-14,
    "max_iterations": 20,
    "stopping_criterion": "residual_norm",
    "m_max": 5,
    "system_scaling": {"kind": "none"},
}
TRAIN_JOB = {
    "run": {"type": "train", "seed": SEED, "precision": "64"},
    "model": {
        "class": "ScaleEquivariantFFNN",
        "module_path": "dlkit.nn",
        "hidden_size": 2,
        "num_layers": 1,
    },
    "data": {
        "class": "FlexibleDataset",
        "module": {"class": "ArrayDataModule"},
        "batch_size": 2,
    },
    "training": {"trainer": {"max_epochs": 1, "accelerator": "cpu"}},
}

type Rebuild = Callable[[], None]


@dataclass(frozen=True, slots=True)
class SharedDataset:
    """The dataset the run uses and where a rebuild of it takes its files from."""

    directory: Path
    config: Path
    replacement: Path

    def rebuild(self) -> None:
        """Copy the replacement over the dataset in place, as a build no lock refused leaves it."""
        for name in (HDF5_FILENAME, SPLIT_FILENAME, DATASET_MANIFEST_FILENAME):
            (self.directory / name).write_bytes((self.replacement / name).read_bytes())


@pytest.fixture
def settings(
    tracked_settings: NeurallsSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> NeurallsSettings:
    """Per-test roots, tracking store and checkpoint archive."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return tracked_settings.model_copy(update={"archive_dir": tmp_path / "archive"})


@pytest.fixture
def cases(tmp_path: Path) -> Path:
    """The case directory of a git checkout holding the shared tracking config."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    tracking_config = root.joinpath(*TRACKING_CONFIG.parts)
    tracking_config.parent.mkdir(parents=True)
    tracking_config.write_text('[tracking]\nbackend = "mlflow"\n', encoding="utf-8")
    directory = root / "cases"
    (directory / "datasets").mkdir(parents=True)
    (directory / "jobs").mkdir()
    return directory


@pytest.fixture(params=["data_seed", "split_seed"])
def changed_seed(request: pytest.FixtureRequest) -> str:
    """Which seed the rebuild of the dataset changes."""
    return request.param


@pytest.fixture
def dataset(
    cases: Path, tmp_path: Path, settings: NeurallsSettings, changed_seed: str
) -> SharedDataset:
    """The generated dataset of the case, and its rebuild with one other seed."""
    raw = tmp_path / "raw"
    raw.mkdir()
    matrix = np.random.default_rng(0).random((DIMENSION, DIMENSION))
    np.savetxt(raw / "matrix.txt", matrix.T @ matrix + np.eye(DIMENSION))

    def generate(path: Path, data_dir: Path, seeds: dict[str, int]) -> Path:
        document = {
            "id": str(DATASET),
            "source": {"matrix_path": str(raw / "matrix.txt"), "problem": "Test problem"},
            "generation": {
                "scaling": {"kind": "none"},
                "seed": seeds["data_seed"],
                "strategy": [{"name": "random", "samples": 20}],
            },
            "split": {"seed": seeds["split_seed"]},
            "output": {"data_dir": str(data_dir)},
        }
        path.write_text(tomli_w.dumps(document), encoding="utf-8")
        return process_data_from_config(
            DatasetFile(path), settings, InMemoryGenerationTimingStore()
        )

    seeds = {"data_seed": SEED, "split_seed": SEED}
    config = cases / "datasets" / f"{DATASET}.toml"
    directory = generate(config, settings.processed_dir, seeds)
    replacement = generate(
        tmp_path / "rebuild.toml", tmp_path / "rebuilt", seeds | {changed_seed: OTHER_SEED}
    )
    return SharedDataset(directory, config, replacement)


@pytest.fixture
def network_case(cases: Path, dataset: SharedDataset) -> CaseConfigPath:
    """``cases/network.toml``: one network trained on the dataset."""
    (cases / "jobs" / "net.toml").write_text(tomli_w.dumps(TRAIN_JOB), encoding="utf-8")
    path = cases / "network.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "datasets": [{"path": f"datasets/{dataset.config.name}"}],
                "jobs": [{"id": "net", "path": "jobs/net.toml", "architecture": "Tiny Net"}],
                "assignments": [{"id": str(ASSIGNMENT), "dataset": str(DATASET), "job": "net"}],
            }
        ),
        encoding="utf-8",
    )
    return CaseConfigPath.resolve(path)


@pytest.fixture
def comparison_case(cases: Path, dataset: SharedDataset) -> CaseConfigPath:
    """``cases/comparison.toml``: Jacobi on the dataset's matrix."""
    path = cases / "comparison.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "comparison_baseline": BASELINE
                | {"preconditioners": [{"name": "jacobi", "type": "jacobi"}]},
                "datasets": [{"path": f"datasets/{dataset.config.name}"}],
                "comparisons": [
                    {"matrix_dataset": str(DATASET), "rhs_source": {"kind": "gaussian"}, "seed": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    return CaseConfigPath.resolve(path)


@pytest.fixture
def previous_model(
    network_case: CaseConfigPath, dataset: SharedDataset, settings: NeurallsSettings
) -> TrainedModelFiles:
    """The network's checkpoint, archived copy and fit record from an earlier training."""
    checkout = network_case.path.parent.parent
    files = TrainedModels(network_case.key, settings.output_dir, checkout).files(ASSIGNMENT)
    files.checkpoint.parent.mkdir(parents=True)
    files.checkpoint.write_bytes(b"previous")
    md5 = checkpoint_md5(files.checkpoint)
    checkpoint_archive(settings).keep(files.checkpoint, md5)
    write_fit_record(
        files.fit_record,
        FitRecord(
            wall_time_s=1.0,
            dataset=DATASET,
            folds=FitFolds.TRAIN_AND_VALIDATION,
            data_digest=read_dataset_version(dataset.directory).data_digest,
            split_digest=content_digest(dataset.directory / SPLIT_FILENAME),
            extra_feature_names=(),
            checkpoint=md5,
            tracking=Untracked(),
        ),
    )
    return files


@pytest.fixture
def tracking(mlflow_tracking_uri: str) -> MlflowClient:
    """A client of the session's store."""
    return MlflowClient(tracking_uri=mlflow_tracking_uri)


def _sweep(
    tracking: MlflowClient, result: Callable[[str], object], *, during: Rebuild
) -> Callable[..., MultiRunResult]:
    """A sweep of one finished child, its runs recorded as dlkit does; ``during`` runs inside it."""

    def run(spec: MultiRunSpec, *, hooks: LifecycleHooks | None = None) -> MultiRunResult:
        (child,) = spec.children
        experiment = tracking.create_experiment(spec.experiment_name, artifact_location="unused:/")
        parent_run, child_run = (tracking.create_run(experiment).info.run_id for _ in range(2))
        if hooks is not None and hooks.on_child_planned is not None:
            hooks.on_child_planned(
                ChildPlannedEvent(
                    child_id=child.id,
                    label=child.label,
                    run_name="net",
                    tags={},
                    params={},
                    metadata={},
                )
            )
        during()
        success = ChildSuccess(
            child_id=child.id, label=child.label, run_id=child_run, result=result(child_run)
        )
        if hooks is not None and hooks.on_child_completed is not None:
            hooks.on_child_completed(success)
        tracking.set_terminated(child_run)
        return MultiRunResult(parent_run_id=parent_run, children=(success,))

    return run


def _fail_the_method(*_args: object, **_kwargs: object) -> NoReturn:
    """Stop Jacobi at a failure of its own, which its result records."""
    raise RealizedFactCaptureError(
        ComparisonMatrixFailureContext(
            phase=ComparisonMatrixPhase.REALIZED_FACT_CAPTURE,
            method=PreconditionerName("jacobi"),
            dataset=DATASET,
            matrix_id=MatrixId(0),
        ),
        RuntimeError("no facts"),
    )


def _run_statuses(tracking: MlflowClient, case: CaseConfigPath) -> list[str]:
    experiment = tracking.get_experiment_by_name(case.key.experiment_name)
    assert experiment is not None
    return [run.info.status for run in tracking.search_runs([experiment.experiment_id])]


@pytest.fixture
def training_result(tmp_path: Path) -> Callable[[str], DlkitTrainingResult]:
    """What the finished network training returns: a checkpoint on disk."""
    checkpoint = tmp_path / "epoch.ckpt"
    checkpoint.write_bytes(b"new weights")
    return lambda _run_id: DlkitTrainingResult(
        model_state=None,
        metrics={},
        artifacts={"best_checkpoint": checkpoint},
        duration_seconds=0.0,
    )


def test_a_training_whose_dataset_was_rebuilt_keeps_the_previous_model(
    network_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    previous_model: TrainedModelFiles,
    tracking: MlflowClient,
    training_result: Callable[[str], DlkitTrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = (
        previous_model.checkpoint.read_bytes(),
        previous_model.fit_record.read_bytes(),
    )
    monkeypatch.setattr(
        training_batch,
        "run_multirun_spec",
        _sweep(tracking, training_result, during=dataset.rebuild),
    )

    outcomes = train_case(network_case, settings)

    assert outcomes == (TrainingFailed(ASSIGNMENT, str(DatasetChangedError(dataset.directory))),)
    assert (
        previous_model.checkpoint.read_bytes(),
        previous_model.fit_record.read_bytes(),
    ) == previous
    assert _run_statuses(tracking, network_case) == ["FAILED", "FAILED"]


@pytest.mark.usefixtures("previous_model")
def test_an_evaluation_whose_dataset_was_rebuilt_is_failed_and_saves_nothing(
    network_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    tracking: MlflowClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def result(run_id: str) -> object:
        return SimpleNamespace(mlflow_run_id=run_id, metrics={"mae": 0.1}, figures={})

    monkeypatch.setattr(
        evaluation, "run_multirun_spec", _sweep(tracking, result, during=dataset.rebuild)
    )

    batch = eval_batch(load_case_config(network_case.path, settings), network_case, settings)

    assert (batch.results, batch.failed, batch.output_dir.exists()) == ([], (ASSIGNMENT,), False)
    assert _run_statuses(tracking, network_case) == ["FAILED", "FAILED"]


def test_a_model_trained_before_a_rebuild_is_refused(
    network_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    previous_model: TrainedModelFiles,
    changed_seed: str,
) -> None:
    checkout = network_case.path.parent.parent
    model = case_trained_models(
        load_case_config(network_case.path, settings),
        network_case.config_dir,
        settings,
        TrainedModels(network_case.key, settings.output_dir, checkout),
    )(ASSIGNMENT)
    assert recorded_model(model).record == read_fit_record(previous_model.fit_record)
    split = (dataset.directory / SPLIT_FILENAME).read_bytes()

    dataset.rebuild()

    with pytest.raises(StaleFitRecordError) as stale:
        recorded_model(model)
    same_split = (dataset.directory / SPLIT_FILENAME).read_bytes() == split
    assert (same_split, stale.value.reason, stale.value.train_stage) == (
        changed_seed == "data_seed",
        StaleFitReason.OTHER_DATA if changed_seed == "data_seed" else StaleFitReason.OTHER_SPLIT,
        subject_address(CaseConfigKey("cases", "network"), TRAIN, "net"),
    )


@pytest.mark.figure_placeholders
@pytest.mark.parametrize("method_fails", [False, True], ids=["completed", "failed"])
def test_a_result_made_before_a_rebuild_is_refused_by_the_report(
    comparison_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
    method_fails: bool,
) -> None:
    if method_fails:
        monkeypatch.setattr(comparison_execute, "execute_method_workload", _fail_the_method)
    (compared,) = run_comparison_batch(comparison_case, settings)
    solved_on = read_dataset_version(dataset.directory)

    dataset.rebuild()

    with pytest.raises(StaleResultDataError) as stale:
        run_case_report(comparison_case, settings)
    assert (stale.value.directory, stale.value.datasets, stale.value.compare_stage) == (
        compared.directory,
        (solved_on,),
        subject_address(CaseConfigKey("cases", "comparison"), COMPARE, "jacobi"),
    )


@pytest.mark.parametrize("method_fails", [False, True], ids=["completes", "fails"])
def test_a_compared_method_whose_dataset_was_rebuilt_is_an_error_without_an_outcome(
    comparison_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
    method_fails: bool,
) -> None:
    execute = comparison_execute.execute_method_workload

    def execute_over_a_rebuild(*args: object, **kwargs: object) -> object:
        workload = execute(*args, **kwargs)
        dataset.rebuild()
        if method_fails:
            _fail_the_method()
        return workload

    monkeypatch.setattr(comparison_execute, "execute_method_workload", execute_over_a_rebuild)

    with pytest.raises(DatasetChangedError) as changed:
        run_comparison_batch(comparison_case, settings)

    result = (
        comparison_case.path.parent.parent
        / "results"
        / "cases"
        / "comparison"
        / "compare"
        / "jacobi"
    )
    assert (changed.value.dataset_dir, (result / OUTCOME_FILE).exists()) == (
        dataset.directory,
        False,
    )


@pytest.mark.figure_placeholders
@pytest.mark.parametrize("changed_seed", ["split_seed"], indirect=True)
def test_a_report_whose_dataset_was_rebuilt_writes_no_figure_index(
    comparison_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_comparison_batch(comparison_case, settings)
    monkeypatch.setattr(
        comparison_report, "report_all_levels", lambda *_args, **_kwargs: dataset.rebuild()
    )

    with pytest.raises(DatasetChangedError) as changed:
        run_case_report(comparison_case, settings)

    report = comparison_case.path.parent.parent / "reports" / "cases" / "comparison"
    assert (changed.value.dataset_dir, (report / FIGURE_INDEX_FILE).exists()) == (
        dataset.directory,
        False,
    )


_REGENERATE = """
import json, sys
from pathlib import Path
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dataset_hold import DatasetInUseError
from neuralls.platform.storage.generation_timing import FsGenerationTimingStore
config, processed, output, checkout = map(Path, sys.argv[1:])
settings = NeurallsSettings(processed_dir=processed, output_dir=output)
try:
    timings = FsGenerationTimingStore(CheckoutRoot(checkout))
    process_data_from_config(DatasetFile(config), settings, timings)
except DatasetInUseError as refused:
    print(json.dumps(str(refused.dataset_dir)))
"""
"""Another checkout's generation of the dataset; prints the directory it was refused."""


@pytest.mark.parametrize("changed_seed", ["data_seed"], indirect=True)
def test_a_rebuild_by_another_process_is_refused_while_a_training_runs(
    network_case: CaseConfigPath,
    dataset: SharedDataset,
    settings: NeurallsSettings,
    tracking: MlflowClient,
    training_result: Callable[[str], DlkitTrainingResult],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    before = content_digest(dataset.directory)
    refused: list[str] = []

    def regenerate_elsewhere() -> None:
        roots = (settings.processed_dir, settings.output_dir, tmp_path / "other-checkout")
        ended = subprocess.run(
            [sys.executable, "-c", _REGENERATE, str(dataset.config), *map(str, roots)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ended.returncode == 0, ended.stderr
        refused.append(json.loads(ended.stdout or "null"))

    monkeypatch.setattr(
        training_batch,
        "run_multirun_spec",
        _sweep(tracking, training_result, during=regenerate_elsewhere),
    )

    (outcome,) = train_case(network_case, settings)

    assert refused == [str(dataset.directory)]
    assert isinstance(outcome, Trained)
    assert content_digest(dataset.directory) == before
