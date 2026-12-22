"""A case's compare units run end to end into result directories, and its report unit reads
them back into its report directory, with no tracking store.

The real build, setup and solve pipeline runs a trivial Identity and a Jacobi method over a
held-out sweep of a tiny two-matrix dataset; only the failure under test is injected.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import tomli_w
import torch
from mlflow.tracking import MlflowClient
from tests.comparison_support import write_dataset_config
from torchalg.preconditioners.base import Preconditioner

from neuralls.composition.assignments import comparison_execute, comparison_schedule
from neuralls.composition.assignments.comparison_batch import (
    ComparedMethod,
    run_comparison_batch,
)
from neuralls.composition.assignments.comparison_execute import MatrixInputError
from neuralls.composition.assignments.comparison_report import StaleResultError
from neuralls.composition.assignments.report_inputs import ReportTarget
from neuralls.composition.comparison import _preconditioner_setup, comparison_run
from neuralls.composition.comparison._input_resolution import resolve_comparison_input
from neuralls.composition.comparison._preconditioner_setup import (
    PreconditionerService,
    RealizedFactCaptureError,
)
from neuralls.composition.comparison.models import (
    MatrixWorkload,
    ResolvedComparisonInput,
    canonical_method_config,
)
from neuralls.composition.pipeline.report_stage import run_report_unit_file
from neuralls.domain.solver.models.provenance import HeldOutMatrix, MatrixProvenance
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import load_symbolic_case_config
from neuralls.platform.config.models.preconditioner import (
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_writer import UnitLocation, case_unit_document
from neuralls.platform.config.units import report_unit
from neuralls.platform.reporting.benchmark_events import (
    MethodBenchmarkArtifacts,
    method_config_digest,
)
from neuralls.platform.reporting.figure_index import FIGURE_INDEX_FILE
from neuralls.platform.reporting.method_outcome import MethodCompleted, MethodFailed
from neuralls.platform.reporting.report_sink import METHODS_FILE
from neuralls.platform.reporting.result_directory import OUTCOME_FILE, read_outcome
from neuralls.platform.reporting.split_records import SPLITS_FILE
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

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("stub_input_gate")]

METHODS = (PreconditionerName("identity"), PreconditionerName("jacobi"))
CASE = {
    "comparison_baseline": {
        "rtol": 1e-6,
        "atol": 1e-14,
        "max_iterations": 20,
        "stopping_criterion": "residual_norm",
        "m_max": 5,
        "system_scaling": {"kind": "none"},
        "preconditioners": [{"name": str(name), "type": str(name)} for name in METHODS],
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
    return checkout / "results" / "cases" / "sweep" / method


def _compare(case_path: CaseConfigPath, settings: NeurallsSettings) -> tuple[ComparedMethod, ...]:
    return run_comparison_batch(case_path, settings)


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
        require_non_residual_rhs: bool,
        seed: int | None,
        rhs_source_kind: ComparisonRhsSourceKind,
        rhs_source_params: dict[str, object] | None,
    ) -> ResolvedComparisonInput:
        resolved = resolve_comparison_input(
            matrix_path=matrix_path,
            matrix_dataset_id=matrix_dataset_id,
            matrix_index=matrix_index,
            matrix_provenance=matrix_provenance,
            require_non_residual_rhs=require_non_residual_rhs,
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
        assert read_outcome(directory) == MethodCompleted()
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
                _raise(RuntimeError("no facts")),
            )
            return original(preconditioner, method, bundle)

    monkeypatch.setattr(_preconditioner_setup, "_realized_facts", realized_facts)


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
                    RuntimeError("no facts"),
                )
            ),
        )
        for name in METHODS
    ]
    assert [read_outcome(method.directory) for method in compared] == [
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


def test_a_recoverable_setup_failure_completes_the_method_and_spares_the_next(
    checkout: Path,
    case_path: CaseConfigPath,
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_build = comparison_run._build_scheduled

    def fail_identity(
        service: PreconditionerService, matrix: torch.Tensor, config: PreconditionerConfig
    ) -> Preconditioner:
        if config.name == "identity":
            raise RuntimeError("injected recoverable setup failure")
        return original_build(service, matrix, config)

    monkeypatch.setattr(comparison_run, "_build_scheduled", fail_identity)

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
    """The case's report unit, written where the renderer writes it."""
    roots = SymbolicRoots.for_checkout(checkout)
    unit = checkout / "pipeline" / "units" / "report" / "cases" / "sweep.toml"
    unit.parent.mkdir(parents=True)
    document = case_unit_document(
        report_unit(load_symbolic_case_config(case_path.path, roots)), UnitLocation(unit, roots)
    )
    unit.write_bytes(tomli_w.dumps(document).encode("utf-8"))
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

    (report,) = run_report_unit_file(unit, neuralls_settings)

    assert report == checkout / "reports" / "cases" / "sweep"
    assert tomllib.loads((report / METHODS_FILE).read_text(encoding="utf-8")) == {
        "methods": {
            str(name): {
                "path": f"results/cases/sweep/{name}",
                "digest": content_digest(_result_dir(checkout, name)),
                "outcome": outcomes[str(name)],
            }
            for name in METHODS
        }
    }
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
        run_report_unit_file(unit, neuralls_settings)

    assert (
        raised.value.directory,
        raised.value.method,
        raised.value.recorded,
        raised.value.expected,
        raised.value.compare_stage,
    ) == (
        _result_dir(checkout, method),
        method,
        recorded,
        expected,
        ReportTarget("cases", "sweep").compare_stage(method),
    )
