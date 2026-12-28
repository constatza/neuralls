"""A case's compare units run end to end into result directories, and its report unit reads
them back into its report directory, with no tracking store; publishing logs that report.

The real build, setup and solve pipeline runs a trivial Identity and a Jacobi method over a
held-out sweep of a tiny two-matrix dataset; only the failure under test is injected.
"""

from __future__ import annotations

import shutil
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
import tomli_w
import torch
import yaml
from dlkit.infrastructure.io.index import save_split_indices
from dlkit.infrastructure.types.split import IndexSplit
from mlflow.tracking import MlflowClient
from tests.case_run_support import ComparedMethod, compare_case
from tests.comparison_support import write_dataset_config
from tests.fakes.publish_store import RecordingPublishStore
from tests.fakes.run_writer import RecordingRunWriter
from torchalg.preconditioners.base import Preconditioner

from neuralls.composition.assignments import comparison_execute, comparison_schedule
from neuralls.composition.assignments.comparison_execute import MatrixInputError
from neuralls.composition.assignments.comparison_report import StaleResultError
from neuralls.composition.assignments.report_inputs import ReportTarget
from neuralls.composition.comparison import _preconditioner_setup, _setup_timing
from neuralls.composition.comparison._input_resolution import resolve_comparison_input
from neuralls.composition.comparison._method_fit import PODRankAboveFitRowsError
from neuralls.composition.comparison._preconditioner_setup import (
    PreconditionerService,
    RealizedFactCaptureError,
)
from neuralls.composition.comparison.models import (
    MatrixWorkload,
    ResolvedComparisonInput,
    canonical_method_config,
)
from neuralls.composition.comparison.plan import MatrixSelectionError
from neuralls.composition.pipeline.layout import experiment_unit_path
from neuralls.composition.publishing import publish as publish_module
from neuralls.composition.publishing.locked_outs import (
    AbsentOutError,
    ChangedOutError,
    StageOut,
    UnlockedOutError,
)
from neuralls.composition.publishing.publish import (
    AlreadyPublished,
    Published,
    PublishInterruptedError,
    PublishOutcome,
    PublishTracking,
    publish_report,
    publish_report_directory,
)
from neuralls.composition.publishing.session_runs import LOCK_ARTIFACT_FILE, LOCK_COMMIT_TAG
from neuralls.composition.publishing.verified_report import (
    AddedStage,
    IncompleteReportError,
    RemovedStage,
    ResultDigestMismatchError,
    Superseded,
    UnknownScopeDirectoryError,
)
from neuralls.composition.work import report as report_work
from neuralls.domain.pipeline.lock import (
    DvcLock,
    ExperimentLocks,
    LockedFile,
    LockedStage,
)
from neuralls.domain.pipeline.operation import DATASET, REPORT
from neuralls.domain.pipeline.revision import LockAt, LockCommit, NoTrackedLock
from neuralls.domain.pipeline.stage import StageName
from neuralls.domain.presentation.methods import StandaloneMethodPresentation
from neuralls.domain.solver.models.provenance import HeldOutMatrix, MatrixProvenance
from neuralls.domain.solver.models.report_scope import AllMatrixSets
from neuralls.platform.config.case_path import CaseConfigKey, CaseConfigPath
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders.symbolic import (
    load_symbolic_case_file,
    load_symbolic_data_config,
)
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.pipeline_files import dataset_unit_path, experiment_lock
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.tracking_store import fallback_store
from neuralls.platform.config.unit_file import ExperimentUnit, SharedUnit, unit_document
from neuralls.platform.config.unit_writer import (
    UnitLocation,
    data_unit_document,
    report_unit_document,
)
from neuralls.platform.config.units import report_unit
from neuralls.platform.dvc_hash import dvc_md5
from neuralls.platform.reporting.benchmark_events import (
    MethodBenchmarkArtifacts,
    method_config_digest,
)
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.method_outcome import (
    MethodCompleted,
    MethodFailed,
    method_outcome_of,
)
from neuralls.platform.reporting.methods_file import (
    METHODS_FILE,
    ListedMissing,
    read_methods_file,
)
from neuralls.platform.reporting.metrics_file import METRICS_FILE, read_metrics_file
from neuralls.platform.reporting.report_layout import (
    MATRIX_SETS_DIR,
    RHS_TYPES_DIR,
    ROOT_SCOPE_DIR,
    scope_directory,
)
from neuralls.platform.reporting.result_envelope import OUTCOME_FILE, read_outcome
from neuralls.platform.reporting.run_names_file import (
    RUN_NAMES_FILE,
    IncompleteRunNamesError,
    read_run_names,
)
from neuralls.platform.reporting.split_records import SPLITS_FILE
from neuralls.platform.reporting.systems_table import SYSTEMS_FILE, read_systems_table
from neuralls.platform.storage.dvc_lock import locks_document
from neuralls.platform.tracking.method_run import METHOD_ARTIFACT_DIR
from neuralls.platform.tracking.run_writer import GIT_COMMIT_TAG, PARENT_RUN_TAG
from neuralls.platform.tracking.scope_params import scope_params
from neuralls.shared.constants import PROJECT_TAG, SPLIT_FILENAME
from neuralls.shared.digest import Digest, content_digest
from neuralls.shared.types import (
    ComparisonRhsSourceKind,
    DatasetId,
    MatrixId,
    PreconditionerName,
)
from neuralls.shared.workflow_failures import (
    ComparisonMatrixFailureContext,
    ComparisonMatrixPhase,
)

pytestmark = pytest.mark.integration

METHODS = (PreconditionerName("identity"), PreconditionerName("jacobi"))
CASE = {
    "comparison_baseline": {
        "rtol": 1e-6,
        "atol": 1e-14,
        "max_iterations": 20,
        "m_max": 5,
        "system_scaling": {"kind": "none"},
        "preconditioners": [{"type": str(name)} for name in METHODS],
    },
    "datasets": [{"path": "datasets/solutions.toml"}],
    "comparison_sweeps": [
        {
            "id_prefix": "sweep",
            "matrix_dataset": "solutions",
            "rhs_source": {"kind": "gaussian"},
            "rhs_count": 2,
            "seed": 42,
            "selector": {"kind": "first_n", "n": 2},
        }
    ],
}
"""Two methods over two held-out matrices (ids 5 and 9), two RHS draws each."""


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A git checkout root: compare writes ``results/`` under it."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    return root


@pytest.fixture
def case_path(
    checkout: Path,
    neuralls_settings: NeurallsSettings,
    sparse_id_dataset: Path,
    pin_test_fold: Callable[[Path, tuple[int, ...]], None],
) -> CaseConfigPath:
    """``cases/sweep.toml`` of the checkout, over a generated dataset whose rows are held out."""
    dataset_dir = neuralls_settings.processed_dir / "solutions"
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    sparse_id_dataset.rename(dataset_dir)
    pin_test_fold(dataset_dir, (0, 1, 2, 3))
    case_dir = checkout / "cases"
    (case_dir / "datasets").mkdir(parents=True)
    write_dataset_config(case_dir / "datasets" / "solutions.toml", "solutions")
    path = case_dir / "sweep.toml"
    path.write_bytes(tomli_w.dumps(CASE).encode("utf-8"))
    return CaseConfigPath.resolve(path)


def _result_dir(checkout: Path, method: PreconditionerName) -> Path:
    return checkout / "results" / "cases" / "sweep" / "compare" / method


def _compare(case_path: CaseConfigPath, settings: NeurallsSettings) -> tuple[ComparedMethod, ...]:
    return compare_case(case_path, settings)


@pytest.fixture
def no_tracking_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any attempt to open a tracking store."""

    def no_store(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("compare and report must not open a tracking store")

    monkeypatch.setattr(MlflowClient, "__init__", no_store)


@pytest.mark.usefixtures("no_tracking_store")
def test_every_method_writes_its_completed_result_directory_without_a_tracking_store(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each held-out matrix is loaded by its planned row and tagged with its provenance."""
    inputs: list[ResolvedComparisonInput] = []

    def capture(
        *,
        matrix_path: Path,
        matrix_dataset_id: str,
        matrix_index: int,
        matrix_provenance: MatrixProvenance,
        seed: int | None,
        rhs_source_kind: ComparisonRhsSourceKind,
        rhs_source_params: dict[str, object] | None,
    ) -> ResolvedComparisonInput:
        resolved = resolve_comparison_input(
            matrix_path=matrix_path,
            matrix_dataset_id=matrix_dataset_id,
            matrix_index=matrix_index,
            matrix_provenance=matrix_provenance,
            seed=seed,
            rhs_source_kind=rhs_source_kind,
            rhs_source_params=rhs_source_params,
        )
        inputs.append(resolved)
        return resolved

    monkeypatch.setattr(comparison_schedule, "resolve_comparison_input", capture)

    compared = _compare(case_path, neuralls_settings)

    assert compared == tuple(
        ComparedMethod(name, _result_dir(checkout, name), MethodCompleted()) for name in METHODS
    )
    for name in METHODS:
        directory = _result_dir(checkout, name)
        assert method_outcome_of(read_outcome(directory)) == MethodCompleted()
        assert all((directory / path).is_file() for path in MethodBenchmarkArtifacts().paths())
    held_out = [
        HeldOutMatrix(matrix_id=MatrixId(5), raw_matrix_index=0),
        HeldOutMatrix(matrix_id=MatrixId(5), raw_matrix_index=0),
        HeldOutMatrix(matrix_id=MatrixId(9), raw_matrix_index=2),
        HeldOutMatrix(matrix_id=MatrixId(9), raw_matrix_index=2),
    ]
    assert [resolved.matrix_provenance for resolved in inputs] == held_out * len(METHODS)
    assert [float(resolved.matrix[0, 0]) for resolved in inputs[:4]] == [5.0, 5.0, 9.0, 9.0]
    assert len({tuple(resolved.rhs) for resolved in inputs[:4]}) == 4


def _raise(error: Exception) -> Callable[..., None]:
    def raising(*_args: object, **_kwargs: object) -> None:
        raise error

    return raising


def _fail_realized_facts(monkeypatch: pytest.MonkeyPatch, *methods: str) -> None:
    """Fail reading the realized facts of each of ``methods`` (every method if none)."""
    original = _preconditioner_setup._realized_facts

    def realized_facts(
        preconditioner: Preconditioner, method: PreconditionerName, bundle: MatrixWorkload
    ) -> object:
        if methods and method not in methods:
            return original(preconditioner, method, bundle)
        with monkeypatch.context() as failing:
            failing.setattr(
                _preconditioner_setup,
                "describe_realized_preconditioner",
                _raise(ValueError("no facts")),
            )
            return original(preconditioner, method, bundle)

    monkeypatch.setattr(_preconditioner_setup, "_realized_facts", realized_facts)


def _fail_setup(monkeypatch: pytest.MonkeyPatch, *methods: str) -> None:
    """Fail building each of ``methods`` on every matrix: a recoverable setup failure."""
    original_build = _setup_timing._build_scheduled

    def build(
        service: PreconditionerService, matrix: torch.Tensor, config: PreconditionerConfig
    ) -> Preconditioner:
        if config.name in methods:
            raise RuntimeError("injected recoverable setup failure")
        return original_build(service, matrix, config)

    monkeypatch.setattr(_setup_timing, "_build_scheduled", build)


def test_a_method_failing_while_it_executes_is_its_failed_outcome_at_its_matrix(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fail_realized_facts(monkeypatch)

    compared = _compare(case_path, neuralls_settings)

    assert [method.outcome for method in compared] == [
        MethodFailed(
            context=ComparisonMatrixFailureContext(
                phase=ComparisonMatrixPhase.REALIZED_FACT_CAPTURE,
                method=name,
                dataset=DatasetId("solutions"),
                matrix_id=MatrixId(5),
            ),
            exception_type="RealizedFactCaptureError",
            reason=str(
                RealizedFactCaptureError(
                    ComparisonMatrixFailureContext(
                        phase=ComparisonMatrixPhase.REALIZED_FACT_CAPTURE,
                        method=name,
                        dataset=DatasetId("solutions"),
                        matrix_id=MatrixId(5),
                    ),
                    ValueError("no facts"),
                )
            ),
        )
        for name in METHODS
    ]
    assert [method_outcome_of(read_outcome(method.directory)) for method in compared] == [
        method.outcome for method in compared
    ]


@pytest.mark.parametrize(
    ("module", "target", "original", "raised_type"),
    [
        (comparison_schedule, "_load_linear_system", OSError("disk gone"), MatrixInputError),
        (comparison_execute, "fit_method", ValueError("empty train fold"), ValueError),
    ],
    ids=["matrix-read", "fit-read"],
)
def test_an_unreadable_input_raises_and_leaves_no_outcome(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    target: str,
    original: Exception,
    raised_type: type[Exception],
) -> None:
    """A rerun's unreadable input clears the earlier outcome instead of keeping it."""
    stale = _result_dir(checkout, METHODS[0]) / OUTCOME_FILE
    stale.parent.mkdir(parents=True)
    stale.write_text("[completed]\n", encoding="utf-8")
    monkeypatch.setattr(module, target, _raise(original))

    with pytest.raises(raised_type) as raised:
        _compare(case_path, neuralls_settings)

    if isinstance(raised.value, MatrixInputError):
        assert (raised.value.dataset, raised.value.matrix_id) == (
            DatasetId("solutions"),
            MatrixId(5),
        )
        assert raised.value.__cause__ is original
    else:
        assert raised.value is original
    assert not stale.exists()


_POD_METHOD = {
    "type": "amg",
    "coarsening": {
        "method": "pod",
        "rank": 2,
        "dataset_dir": "${NEURALLS_PROCESSED_DIR}/solutions",
    },
}
"""A POD method in the place of the first one, of a rank above the one row its fit reads."""


@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.parametrize(
    ("section", "change", "error"),
    [
        ("comparison_baseline", {"preconditioners": [_POD_METHOD]}, PODRankAboveFitRowsError),
        ("comparison_sweeps", {"selector": {"kind": "first_n", "n": 3}}, MatrixSelectionError),
    ],
    ids=["rank-above-the-fit-rows", "first-n-above-the-held-out-count"],
)
def test_a_config_no_run_can_satisfy_keeps_the_earlier_result(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    section: str,
    change: dict[str, object],
    error: type[Exception],
) -> None:
    save_split_indices(
        IndexSplit(train=(1,), validation=(), test=(0, 2, 3), predict=None),
        neuralls_settings.processed_dir / "solutions" / SPLIT_FILENAME,
    )
    _compare(case_path, neuralls_settings)
    result = _result_dir(checkout, METHODS[0])
    before = {path: path.read_bytes() for path in result.rglob("*") if path.is_file()}
    case: dict[str, Any] = tomllib.loads(case_path.path.read_text(encoding="utf-8"))
    table = case[section][0] if isinstance(case[section], list) else case[section]
    table.update(change)
    case_path.path.write_text(tomli_w.dumps(case), encoding="utf-8")

    with pytest.raises(error):
        _compare(case_path, neuralls_settings)

    assert {path: path.read_bytes() for path in result.rglob("*") if path.is_file()} == before


def test_a_recoverable_setup_failure_completes_the_method_and_spares_the_next(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fail_setup(monkeypatch, "identity")

    compared = _compare(case_path, neuralls_settings)

    assert [method.outcome for method in compared] == [MethodCompleted(), MethodCompleted()]
    counts = {
        name: tomllib.loads(
            (_result_dir(checkout, name) / MethodBenchmarkArtifacts().summary).read_text(
                encoding="utf-8"
            )
        )["counts"]
        for name in METHODS
    }
    assert counts == {
        "identity": {
            "planned_rhs": 4,
            "attempted_rhs": 0,
            "converged": 0,
            "missing_system_ids": ["sweep-5-0", "sweep-5-1", "sweep-9-0", "sweep-9-1"],
        },
        "jacobi": {"planned_rhs": 4, "attempted_rhs": 4, "converged": 4},
    }


def _write_report_unit(case_path: CaseConfigPath, checkout: Path) -> Path:
    """The case's report unit and the dataset units it cites, written where the renderer does."""
    roots = SymbolicRoots.for_checkout(checkout)
    unit = checkout.joinpath(*experiment_unit_path(case_path.key, REPORT).path.parts)
    unit.parent.mkdir(parents=True)
    case = report_unit(load_symbolic_case_file(case_path.path, roots).case)
    document = unit_document(
        REPORT, ExperimentUnit(case_path.key), report_unit_document(case, UnitLocation(unit, roots))
    )
    unit.write_bytes(tomli_w.dumps(document).encode("utf-8"))
    for entry in case.datasets:
        path = checkout.joinpath(*dataset_unit_path(entry.id).path.parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        dataset = data_unit_document(
            load_symbolic_data_config(entry.source, roots), UnitLocation(path, roots)
        )
        path.write_bytes(
            tomli_w.dumps(unit_document(DATASET, SharedUnit(), dataset)).encode("utf-8")
        )
    return unit


@pytest.mark.parametrize(
    ("fail_identity", "outcomes"),
    [
        (False, {"identity": "completed", "jacobi": "completed"}),
        (True, {"identity": "failed", "jacobi": "completed"}),
    ],
    ids=["all-completed", "one-failed"],
)
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_the_report_unit_writes_the_report_from_the_result_directories(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
    fail_identity: bool,
    outcomes: dict[str, str],
) -> None:
    """``methods.toml`` cites each result as read; a failed one is listed and draws nothing."""
    if fail_identity:
        _fail_realized_facts(monkeypatch, "identity")
    _compare(case_path, neuralls_settings)
    unit = _write_report_unit(case_path, checkout)

    (report,) = report_work.run(unit, neuralls_settings)

    assert report == checkout / "reports" / "cases" / "sweep"
    not_applicable = {"status": "not_applicable"}
    listed = tomllib.loads((report / METHODS_FILE).read_text(encoding="utf-8"))
    assert set(listed) == {"machine", "methods"}
    assert {
        name: {key: value for key, value in entry.items() if key != "presentation"}
        for name, entry in listed["methods"].items()
    } == {
        str(name): {
            "path": f"results/cases/sweep/compare/{name}",
            "digest": content_digest(_result_dir(checkout, name)),
            "outcome": outcomes[str(name)],
            **(
                {"generation": not_applicable, "fit": not_applicable, "offline": not_applicable}
                if outcomes[str(name)] == "completed"
                else {}
            ),
        }
        for name in METHODS
    }
    methods_file = read_methods_file(report / METHODS_FILE)
    presented = [
        method.presentation
        for method in methods_file.methods
        if not isinstance(method, ListedMissing)
    ]
    assert [type(presentation) for presentation in presented] == [
        StandaloneMethodPresentation
    ] * len(METHODS)
    systems = read_systems_table(report / SYSTEMS_FILE)
    completed = sorted(name for name, outcome in outcomes.items() if outcome == "completed")
    assert systems["method"].unique().sort().to_list() == completed
    assert systems["n_dofs"].null_count() == 0
    index = tomllib.loads((report / FIGURE_INDEX_FILE).read_text(encoding="utf-8"))
    assert index["splits"] == SPLITS_FILE
    assert (report / SPLITS_FILE).is_file()
    cards = [
        tomllib.loads((report / figure["card"]).read_text(encoding="utf-8"))
        for figure in index["figures"]
    ]
    cited = {name for card in cards for name in card["source"]["methods"]}
    assert cited == {name for name, outcome in outcomes.items() if outcome == "completed"}


def _config_digest(config: PreconditionerConfig) -> Digest:
    return method_config_digest(canonical_method_config(config))


def _recorded_digest(directory: Path) -> Digest:
    summary = tomllib.loads(
        (directory / MethodBenchmarkArtifacts().summary).read_text(encoding="utf-8")
    )
    return summary["method"]["config_digest"]


@pytest.mark.parametrize("stale", ["config-edited", "failure-of-another-method"])
@pytest.mark.usefixtures("no_tracking_store")
def test_a_result_of_another_method_or_configuration_is_stale(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
    stale: str,
) -> None:
    """A completed result is checked by name and config digest, a failed one by name."""
    identity, jacobi = METHODS
    if stale == "failure-of-another-method":
        _fail_realized_facts(monkeypatch, jacobi)
    _compare(case_path, neuralls_settings)
    if stale == "config-edited":
        edited = StandardPreconditionerConfig(type=PreconditionerType.JACOBI, limit_iters=10)
        method = jacobi
        recorded = (jacobi, _recorded_digest(_result_dir(checkout, jacobi)))
        expected = (jacobi, _config_digest(edited))
        case = tomllib.loads(case_path.path.read_text(encoding="utf-8"))
        case["comparison_baseline"]["preconditioners"][1] = {"type": "jacobi", "limit_iters": 10}
        case_path.path.write_bytes(tomli_w.dumps(case).encode("utf-8"))
    else:
        method = identity
        recorded = (jacobi, None)
        expected = (
            identity,
            _config_digest(StandardPreconditionerConfig(type=PreconditionerType.IDENTITY)),
        )
        swap = checkout / "swap"
        _result_dir(checkout, identity).rename(swap)
        _result_dir(checkout, jacobi).rename(_result_dir(checkout, identity))
        swap.rename(_result_dir(checkout, jacobi))
    unit = _write_report_unit(case_path, checkout)

    with pytest.raises(StaleResultError) as raised:
        report_work.run(unit, neuralls_settings)

    assert (
        raised.value.directory,
        raised.value.method,
        raised.value.recorded,
        raised.value.expected,
        raised.value.stage,
    ) == (
        _result_dir(checkout, method),
        method,
        recorded,
        expected,
        ReportTarget(CaseConfigKey("cases", "sweep")).compare_stage(method),
    )


STARTED = datetime(2026, 12, 22, 9, 30, 0)
"""When every publish of these tests starts."""

LOCK_COMMIT = "0123456789abcdef0123456789abcdef01234567"
"""The commit whose dvc.lock every recorded publish of these tests is tagged with."""

AT_LOCK_COMMIT = LockAt(LOCK_COMMIT)
"""Git's view of the checkout's lock in a recorded publish, unless a test gives another."""

SWEEP = CaseConfigKey("cases", "sweep")
REPORT_OUT = StageOut(SWEEP, StageName("report"), PurePosixPath("reports/cases/sweep"))
IDENTITY_OUT, JACOBI_OUT = (
    StageOut(
        SWEEP, StageName(f"compare-{name}"), PurePosixPath("results/cases/sweep/compare", name)
    )
    for name in METHODS
)
"""The outs of the published case's stages."""
RENDERED = frozenset(out.stage for out in (IDENTITY_OUT, JACOBI_OUT, REPORT_OUT))
"""The stages of the published case's ``dvc.yaml``."""

TIMING = LockedFile("timings/datasets/ds.toml", "timing-md5")
"""The data stage's out every compare stage of the case reads."""
DATASET_STAGE = LockedStage((LockedFile("raw/a.mtx", "matrix-md5"),), (TIMING,))
OTHER_STAGE = LockedStage((LockedFile("a", "a-md5"),), (LockedFile("b", "b-md5"),))


def _case_stages(checkout: Path) -> dict[StageName, LockedStage]:
    """The entries DVC would lock for the case's outs as they lie in ``checkout``."""
    pytest.importorskip("dvc_data")
    return {
        out.stage: LockedStage((TIMING,), (LockedFile(str(out.path), dvc_md5(directory)),))
        for out in (IDENTITY_OUT, JACOBI_OUT, REPORT_OUT)
        if (directory := checkout / out.path).exists()
    }


def _locks(checkout: Path) -> ExperimentLocks:
    """The case's entries, and in each lock one of a stage the report does not come from."""
    return ExperimentLocks(
        experiment=DvcLock({**_case_stages(checkout), StageName("compare-dropped"): OTHER_STAGE}),
        data=DvcLock(
            {StageName("dataset-ds"): DATASET_STAGE, StageName("dataset-other"): OTHER_STAGE}
        ),
    )


def _no_failure(_monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject nothing: every method completes."""


def _identity_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_realized_facts(monkeypatch, "identity")


def _identity_setups_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_setup(monkeypatch, "identity")


@pytest.fixture
def report_dir(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Path:
    """The case's report directory, written from its compared result directories.

    Parametrized indirectly by the failure injected into compare; by default none is.
    """
    inject: Callable[[pytest.MonkeyPatch], None] = getattr(request, "param", _no_failure)
    inject(monkeypatch)
    _compare(case_path, neuralls_settings)
    (report,) = report_work.run(_write_report_unit(case_path, checkout), neuralls_settings)
    return report


def _publish_recorded(
    report: Path,
    checkout: Path,
    writer: RecordingRunWriter,
    store: RecordingPublishStore,
    lock_commit: LockCommit = AT_LOCK_COMMIT,
    locks: ExperimentLocks | None = None,
    rendered: frozenset[StageName] = RENDERED,
) -> PublishOutcome:
    """Publish with ``locks``, by default ones recording the outs as they lie in ``checkout``."""
    return publish_report(
        report,
        CheckoutRoot(checkout),
        lambda: PublishTracking(store, writer),
        STARTED,
        lock_commit,
        _locks(checkout) if locks is None else locks,
        rendered,
    )


@pytest.mark.parametrize(
    ("report_dir", "identity"),
    [
        (_no_failure, ("FINISHED", "completed")),
        (_identity_fails, ("FAILED", "failed")),
        (_identity_setups_fail, ("FINISHED", "completed_with_failures")),
    ],
    ids=["all-completed", "one-failed", "one-with-failed-setups"],
    indirect=["report_dir"],
)
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_report_is_published_once_with_one_run_per_method_result(
    checkout: Path, report_dir: Path, identity: tuple[str, str]
) -> None:
    """The second publish finds the first session by the report's digest and writes nothing.

    Every method run, a failed one's too, is named by the report's run names.
    """
    writer = RecordingRunWriter()
    store = RecordingPublishStore(writer)
    names = read_run_names(report_dir / RUN_NAMES_FILE, METHODS)

    first = _publish_recorded(report_dir, checkout, writer, store)
    published = list(writer.runs)
    second = _publish_recorded(report_dir, checkout, writer, store)

    methods = {
        run.tags["method_id"]: (run.name, run.status, run.tags["workload_outcome"])
        for run in writer.runs.values()
        if run.tags.get("phase") == "comparison_method"
    }
    assert (first, second, list(writer.runs), store.experiments) == (
        Published("run-1"),
        AlreadyPublished("run-1"),
        published,
        ["neuralls/cases/sweep"],
    )
    assert writer.runs["run-1"].tags[LOCK_COMMIT_TAG] == LOCK_COMMIT
    assert methods == {
        "identity": (names.methods[METHODS[0]], *identity),
        "jacobi": (names.methods[METHODS[1]], "FINISHED", "completed"),
    }


@pytest.mark.parametrize(
    ("lock_commit", "git_commit"),
    [(LockAt(LOCK_COMMIT), {GIT_COMMIT_TAG: LOCK_COMMIT}), (NoTrackedLock(), {})],
    ids=["locked-at-a-commit", "untracked-lock"],
)
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_session_carries_its_case_lock_entries_and_lock_commit(
    checkout: Path, report_dir: Path, lock_commit: LockCommit, git_commit: dict[str, str]
) -> None:
    """Only the case's stages and the data stages they read are logged; the git commit is the lock's."""
    writer = RecordingRunWriter()

    _publish_recorded(report_dir, checkout, writer, RecordingPublishStore(writer), lock_commit)

    session = writer.runs["run-1"]
    recorded = ExperimentLocks(
        DvcLock(_case_stages(checkout)), DvcLock({StageName("dataset-ds"): DATASET_STAGE})
    )
    assert (
        {tag: value for tag, value in session.tags.items() if tag == GIT_COMMIT_TAG},
        session.dicts,
    ) == (git_commit, {LOCK_ARTIFACT_FILE: locks_document(recorded)})


def _edit(out: StageOut) -> Callable[[Path], None]:
    def edit(checkout: Path) -> None:
        (checkout / out.path / "added.txt").write_text("by hand", encoding="utf-8")

    return edit


def _remove(out: StageOut) -> Callable[[Path], None]:
    return lambda checkout: shutil.rmtree(checkout / out.path)


def _unlock(out: StageOut) -> Callable[[DvcLock], DvcLock]:
    return lambda lock: DvcLock(
        {name: stage for name, stage in lock.stages.items() if name != out.stage}
    )


def _untouched(_checkout: Path) -> None:
    """Leave every out as DVC wrote it."""


def _as_locked(lock: DvcLock) -> DvcLock:
    return lock


@pytest.mark.parametrize(
    ("damage", "relock", "error", "out"),
    [
        (_edit(REPORT_OUT), _as_locked, ChangedOutError, REPORT_OUT),
        (_edit(JACOBI_OUT), _as_locked, ChangedOutError, JACOBI_OUT),
        (_remove(JACOBI_OUT), _as_locked, AbsentOutError, JACOBI_OUT),
        (_untouched, _unlock(REPORT_OUT), UnlockedOutError, REPORT_OUT),
        (_untouched, _unlock(JACOBI_OUT), UnlockedOutError, JACOBI_OUT),
    ],
    ids=["edited-report", "edited-result", "absent-result", "unlocked-report", "unlocked-result"],
)
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_only_the_outs_the_lock_records_are_published(
    checkout: Path,
    report_dir: Path,
    damage: Callable[[Path], None],
    relock: Callable[[DvcLock], DvcLock],
    error: type[UnlockedOutError | AbsentOutError | ChangedOutError],
    out: StageOut,
) -> None:
    """A directory edited, removed or never locked since DVC ran its stage stops before any write."""
    locks = _locks(checkout)
    locked = locks.experiment.out_md5(out.stage, str(out.path))
    damage(checkout)
    writer = RecordingRunWriter()
    store = RecordingPublishStore(writer)

    with pytest.raises(error) as raised:
        _publish_recorded(
            report_dir,
            checkout,
            writer,
            store,
            locks=ExperimentLocks(relock(locks.experiment), locks.data),
        )

    assert (raised.value.out, writer.runs, store.experiments) == (out, {}, [])
    if isinstance(raised.value, ChangedOutError):
        assert (raised.value.locked, raised.value.actual) == (locked, dvc_md5(checkout / out.path))


@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_report_listing_a_method_no_locked_stage_compared_is_not_published(
    checkout: Path, case_path: CaseConfigPath, neuralls_settings: NeurallsSettings
) -> None:
    """A method listed as missing too: DVC runs no report before every compare stage has run."""
    _compare(case_path, neuralls_settings)
    shutil.rmtree(checkout / IDENTITY_OUT.path)
    (report,) = report_work.run(_write_report_unit(case_path, checkout), neuralls_settings)
    writer = RecordingRunWriter()
    store = RecordingPublishStore(writer)

    with pytest.raises(UnlockedOutError) as raised:
        _publish_recorded(report, checkout, writer, store)

    assert (raised.value.out, writer.runs, store.experiments) == (IDENTITY_OUT, {}, [])


IC0_STAGE = StageName("compare-ic0")


@pytest.mark.parametrize(
    ("rendered", "by"),
    [
        (RENDERED - {JACOBI_OUT.stage}, RemovedStage(JACOBI_OUT.stage)),
        (RENDERED | {IC0_STAGE}, AddedStage(IC0_STAGE)),
    ],
    ids=["removed", "added"],
)
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_report_of_other_methods_than_the_experiments_is_skipped(
    checkout: Path,
    report_dir: Path,
    rendered: frozenset[StageName],
    by: RemovedStage | AddedStage,
) -> None:
    """Nothing is newer than the report, and a listed stage has no lock entry and no result."""
    shutil.rmtree(checkout / JACOBI_OUT.path)
    writer = RecordingRunWriter()
    store = RecordingPublishStore(writer)

    outcome = _publish_recorded(report_dir, checkout, writer, store, rendered=rendered)

    assert (outcome, writer.runs, store.experiments) == (Superseded(by), {}, [])


def _nothing() -> None:
    """Let an upload pass."""


def _store_goes_away() -> None:
    raise OSError("artifact store unreachable")


@dataclass(slots=True)
class _InterruptedWriter(RecordingRunWriter):
    """Runs ``on_upload`` before every artifact upload, as something else happening meanwhile."""

    on_upload: Callable[[], None] = field(default=_nothing)

    def log_artifact(self, run_id: str, local_path: Path, directory: str | None) -> None:
        self.on_upload()
        RecordingRunWriter.log_artifact(self, run_id, local_path, directory)


@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_publish_that_stopped_part_way_is_published_again(
    checkout: Path, report_dir: Path
) -> None:
    """The stopped publish names its FAILED session; that session does not count as published."""
    writer = _InterruptedWriter(on_upload=_store_goes_away)
    store = RecordingPublishStore(writer)

    with pytest.raises(PublishInterruptedError) as raised:
        _publish_recorded(report_dir, checkout, writer, store)
    failed_runs = len(writer.runs)
    writer.on_upload = _nothing
    again = _publish_recorded(report_dir, checkout, writer, store)

    assert (raised.value.directory, raised.value.session_run_id) == (report_dir, "run-1")
    assert (writer.runs["run-1"].status, again) == ("FAILED", Published(f"run-{failed_runs + 1}"))


@pytest.mark.parametrize("out", [REPORT_OUT, JACOBI_OUT], ids=["report", "result"])
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_files_replaced_during_the_upload_fail_the_session(
    checkout: Path, report_dir: Path, out: StageOut
) -> None:
    """The metrics were decoded before the upload, so the session may hold files they are not of."""
    locks = _locks(checkout)
    writer = _InterruptedWriter(on_upload=lambda: _edit(out)(checkout))

    with pytest.raises(PublishInterruptedError) as raised:
        _publish_recorded(report_dir, checkout, writer, RecordingPublishStore(writer), locks=locks)

    cause = raised.value.__cause__
    assert isinstance(cause, ChangedOutError)
    assert (cause.out, writer.runs["run-1"].status) == (out, "FAILED")


def _drop_figure_index(report: Path) -> None:
    (report / FIGURE_INDEX_FILE).unlink()


def _add_stray_scope_file(report: Path) -> None:
    stray = report / MATRIX_SETS_DIR / "stray" / "figure.png"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"")


def _forget_method_names(report: Path) -> None:
    path = report / RUN_NAMES_FILE
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    path.write_text(tomli_w.dumps({**payload, "methods": {}}), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "error", "fields"),
    [
        (_drop_figure_index, IncompleteReportError, lambda e, report: e.directory == report),
        (
            _add_stray_scope_file,
            UnknownScopeDirectoryError,
            lambda e, report: (
                (e.directory, e.path)
                == (report, PurePosixPath(MATRIX_SETS_DIR, "stray", "figure.png"))
            ),
        ),
        (
            _forget_method_names,
            IncompleteRunNamesError,
            lambda e, report: (
                (e.path, e.methods, e.scopes) == (report / RUN_NAMES_FILE, METHODS, ())
            ),
        ),
    ],
    ids=["no-figure-index", "file-in-unnamed-scope", "unnamed-methods"],
)
@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_report_that_is_not_whole_is_not_published(
    checkout: Path,
    report_dir: Path,
    damage: Callable[[Path], None],
    error: type[Exception],
    fields: Callable[[Any, Path], bool],
) -> None:
    """A partial report, a file in no named scope or a run with no name stops before any write."""
    damage(report_dir)
    writer = RecordingRunWriter()
    store = RecordingPublishStore(writer)

    with pytest.raises(error) as raised:
        _publish_recorded(report_dir, checkout, writer, store)

    assert (fields(raised.value, report_dir), writer.runs, store.experiments) == (True, {}, [])


@pytest.mark.usefixtures("no_tracking_store")
@pytest.mark.figure_placeholders
def test_a_result_changed_after_its_report_is_not_published(
    checkout: Path, report_dir: Path
) -> None:
    """A result directory that no longer holds what the report read stops publishing unwritten."""
    jacobi = METHODS[1]
    result = _result_dir(checkout, jacobi)
    recorded = content_digest(result)
    (result / "appended.txt").write_text("after the report", encoding="utf-8")
    writer = RecordingRunWriter()
    store = RecordingPublishStore(writer)

    with pytest.raises(ResultDigestMismatchError) as raised:
        _publish_recorded(report_dir, checkout, writer, store)

    assert (
        raised.value.method,
        raised.value.path,
        raised.value.recorded,
        raised.value.actual,
        writer.runs,
        store.experiments,
    ) == (
        jacobi,
        PurePosixPath("results/cases/sweep/compare/jacobi"),
        recorded,
        content_digest(result),
        {},
        [],
    )


@pytest.fixture
def locked_report_dir(checkout: Path, report_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The report directory, with the experiment's ``dvc.yaml`` and the ``dvc.lock`` recording it.

    The checkout is no git repository, so git's view of that lock is stood in for.
    """
    monkeypatch.setattr(
        publish_module, "lock_commit", lambda *_checkout_and_locks: LockAt(LOCK_COMMIT)
    )
    lock = checkout / experiment_lock(SWEEP).path
    lock.parent.mkdir(parents=True, exist_ok=True)
    stages = locks_document(_locks(checkout))["experiment"]
    lock.write_text(yaml.safe_dump({"schema": "2.0", "stages": stages}), encoding="utf-8")
    rendered = {stage.value: {} for stage in RENDERED}
    lock.with_suffix(".yaml").write_text(yaml.safe_dump({"stages": rendered}), encoding="utf-8")
    return report_dir


@pytest.mark.figure_placeholders
def test_a_refused_publish_creates_no_store(
    checkout: Path, locked_report_dir: Path, neuralls_settings: NeurallsSettings
) -> None:
    """A machine with no configured store falls back to a sqlite file, made when it is opened."""
    _edit(JACOBI_OUT)(checkout)

    with pytest.raises(ChangedOutError):
        publish_report_directory(locked_report_dir, neuralls_settings)

    assert not fallback_store(neuralls_settings.output_dir).db.exists()


@pytest.mark.figure_placeholders
def test_a_published_report_is_its_session_tree_in_the_store(
    locked_report_dir: Path,
    neuralls_settings: NeurallsSettings,
    mlflow_tracking_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session, method runs and the report root with one run per scope, under neuralls/."""
    report_dir = locked_report_dir
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow_tracking_uri)
    names = read_run_names(report_dir / RUN_NAMES_FILE, METHODS)

    outcome = publish_report_directory(report_dir, neuralls_settings)

    client = MlflowClient(tracking_uri=mlflow_tracking_uri)
    (experiment,) = client.search_experiments(filter_string="name = 'neuralls/cases/sweep'")
    runs = {run.info.run_id: run for run in client.search_runs([experiment.experiment_id])}

    def label(run_id: str) -> str:
        tags = runs[run_id].data.tags
        return tags.get("neuralls.stage", tags["mlflow.runName"])

    tree = {
        label(run_id): (
            run.data.tags.get(PARENT_RUN_TAG) and label(run.data.tags[PARENT_RUN_TAG]),
            run.data.tags["phase"],
            run.data.tags[PROJECT_TAG],
            run.info.status,
        )
        for run_id, run in runs.items()
    }
    matrix_set, rhs_type = names.scopes
    assert tree == {
        "compare": (None, "session_comparison", "neuralls", "FINISHED"),
        **{
            names.methods[name]: ("compare", "comparison_method", "neuralls", "FINISHED")
            for name in METHODS
        },
        "report": ("compare", "report", "neuralls", "FINISHED"),
        names.scopes[matrix_set]: ("report", "report_scope", "neuralls", "FINISHED"),
        names.scopes[rhs_type]: (names.scopes[matrix_set], "report_scope", "neuralls", "FINISHED"),
    }
    by_label = {label(run_id): run for run_id, run in runs.items()}
    session = by_label["compare"]
    assert (
        outcome,
        session.data.tags["neuralls.report_digest"],
        session.data.tags["neuralls.config"],
        by_label["report"].data.params,
        by_label[names.scopes[rhs_type]].data.params,
        by_label[names.scopes[rhs_type]].data.metrics,
    ) == (
        Published(session.info.run_id),
        content_digest(report_dir),
        "cases/sweep",
        scope_params(AllMatrixSets()),
        scope_params(rhs_type),
        read_metrics_file(report_dir / scope_directory(rhs_type) / METRICS_FILE),
    )
    scope_runs = (
        ("report", ROOT_SCOPE_DIR),
        (names.scopes[matrix_set], scope_directory(matrix_set)),
        (names.scopes[rhs_type], scope_directory(rhs_type)),
    )
    artifacts = {
        label: sorted(a.path for a in client.list_artifacts(by_label[label].info.run_id))
        for label, _ in scope_runs
    }
    assert artifacts == {
        label: sorted(
            entry.name
            for entry in (report_dir / directory).iterdir()
            if entry.name not in {MATRIX_SETS_DIR, RHS_TYPES_DIR, METRICS_FILE}
        )
        for label, directory in scope_runs
    }
    assert [
        a.path for a in client.list_artifacts(by_label[names.methods[METHODS[1]]].info.run_id)
    ] == [METHOD_ARTIFACT_DIR]
