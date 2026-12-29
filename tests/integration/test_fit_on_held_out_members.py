"""No method is fitted on a matrix it is evaluated on, within one dataset or across two.

The datasets are built by the real generation from raw matrix files. A build refuses one matrix
on both sides of its split. Compare and the report, run as their stages do, refuse a method fitted
on a matrix another dataset holds out, which they know from the members files the builds wrote.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from tests.case_run_support import compare_case, generate_from_file, report_case
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

from neuralls.composition.assignments import comparison_prepare
from neuralls.composition.comparison.member_separation import FitOnHeldOutMembersError
from neuralls.domain.matrix_identity import matrix_digest
from neuralls.domain.pipeline.operation import COMPARE
from neuralls.domain.solver.models.matrix_members import MatrixOnBothSidesError, SharedMember
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.loaders.case_file import load_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.reporting.result_envelope import result_location
from neuralls.platform.storage.manifest import DatasetGenerationIncompleteError
from neuralls.platform.storage.manifest_io import read_dataset_manifest
from neuralls.shared.types import DatasetId, MatrixId, PreconditionerName

pytestmark = pytest.mark.integration

type BuildDataset = Callable[[DatasetId, tuple[int, ...], float], Path]
"""Generates the named dataset over the matrices of some seeds, a share of them held out."""

FIT = DatasetId("fit")
EVALUATION = DatasetId("evaluation")
DIMENSION = 3
FIT_MATRICES = (0, 1)
"""Seeds of the matrices of ``fit``, in the order of their ids there."""
SHARED_MATRIX = 1
HELD_OUT_MATRICES = (SHARED_MATRIX, 2)
"""Seeds of the matrices ``evaluation`` holds out, in the order of their ids there."""


@dataclass(frozen=True, slots=True)
class PodCase:
    """A case of one POD method fitted on one dataset and solved on another."""

    path: CaseConfigPath
    method: PreconditionerName
    evaluation: Path
    result: Path


def _spd_matrix(seed: int) -> np.ndarray:
    factor = np.random.default_rng(seed).random((DIMENSION, DIMENSION))
    return factor.T @ factor + np.eye(DIMENSION)


@pytest.fixture
def held_out_matrices() -> tuple[int, ...]:
    """Seeds of the matrices the evaluation dataset holds out."""
    return HELD_OUT_MATRICES


@pytest.fixture
def build_dataset(tmp_path: Path, neuralls_settings: NeurallsSettings) -> BuildDataset:
    """Each matrix is a file of its own, and its id is its place among the seeds."""

    def _build(name: DatasetId, seeds: tuple[int, ...], test_ratio: float) -> Path:
        raw = tmp_path / "raw" / name
        raw.mkdir(parents=True)
        for index, seed in enumerate(seeds):
            np.savetxt(raw / f"{index}.txt", _spd_matrix(seed))
        config = tmp_path / "checkout" / "cases" / f"{name}-dataset.toml"
        config.parent.mkdir(parents=True, exist_ok=True)
        document = {
            "id": name,
            "source": {"matrix_path": str(raw / "*.txt"), "problem": "Test problem"},
            "generation": {
                "scaling": {"kind": "none"},
                "strategy": [{"name": "random", "samples": 4 * len(seeds)}],
            },
            "split": {"test_ratio": test_ratio, "val_ratio": 0.0},
        }
        config.write_text(tomli_w.dumps(document), encoding="utf-8")
        return generate_from_file(config, neuralls_settings, InMemoryGenerationTimingStore())

    return _build


@pytest.fixture
def pod_case(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    build_dataset: BuildDataset,
    held_out_matrices: tuple[int, ...],
) -> PodCase:
    """``cases/pod.toml``: a POD basis of ``fit``, solving on what ``evaluation`` holds out."""
    fit = build_dataset(FIT, FIT_MATRICES, 0.0)
    evaluation = build_dataset(EVALUATION, held_out_matrices, 1.0)
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir()
    pod = {"method": "pod", "dataset_dir": str(fit), "rank": 1}
    document = {
        "comparison_baseline": {
            "max_iterations": 20,
            "system_scaling": {"kind": "none"},
            "fit_device": "cpu",
            "preconditioners": [{"type": "amg", "coarsening": pod}],
        },
        "datasets": [{"path": f"{name}-dataset.toml"} for name in (FIT, EVALUATION)],
        "comparison_sweeps": [
            {
                "id_prefix": "gaussian",
                "matrix_dataset": EVALUATION,
                "rhs_source": {"kind": "gaussian"},
                "seed": 0,
                "selector": {"kind": "first_n", "n": 1},
            }
        ],
    }
    file = checkout / "cases" / "pod.toml"
    file.write_text(tomli_w.dumps(document), encoding="utf-8")
    path = CaseConfigPath.resolve(file)
    (declared,) = load_case_config(file, neuralls_settings).compare.preconditioners
    method = PreconditionerName(declared.name)
    result = checkout.joinpath(*result_location(path.key, COMPARE, method).parts)
    return PodCase(path, method, evaluation, result)


def _refusal(error: FitOnHeldOutMembersError) -> tuple[object, ...]:
    return (error.method, error.fit_dataset, error.evaluation_dataset, error.shared)


@pytest.fixture
def expected_refusal(pod_case: PodCase) -> tuple[object, ...]:
    """The fields of the error that names the one matrix both datasets hold."""
    shared = SharedMember(
        matrix_digest(_spd_matrix(SHARED_MATRIX)),
        fit_ids=(MatrixId(FIT_MATRICES.index(SHARED_MATRIX)),),
        held_out_ids=(MatrixId(HELD_OUT_MATRICES.index(SHARED_MATRIX)),),
    )
    return (pod_case.method, FIT, EVALUATION, (shared,))


def test_a_build_refuses_two_files_of_one_matrix_split_onto_both_sides(
    build_dataset: BuildDataset, neuralls_settings: NeurallsSettings
) -> None:
    with pytest.raises(MatrixOnBothSidesError) as refused:
        build_dataset(EVALUATION, (SHARED_MATRIX, SHARED_MATRIX), 0.5)

    (shared,) = refused.value.shared
    assert shared.digest == matrix_digest(_spd_matrix(SHARED_MATRIX))
    assert {shared.fit_ids, shared.held_out_ids} == {(MatrixId(0),), (MatrixId(1),)}
    with pytest.raises(DatasetGenerationIncompleteError):
        read_dataset_manifest(neuralls_settings.processed_dir / EVALUATION)


def test_compare_refuses_the_method_and_keeps_its_earlier_result(
    pod_case: PodCase, expected_refusal: tuple[object, ...], neuralls_settings: NeurallsSettings
) -> None:
    pod_case.result.mkdir(parents=True)
    (pod_case.result / "earlier").write_bytes(b"result")

    with pytest.raises(FitOnHeldOutMembersError) as refused:
        compare_case(pod_case.path, neuralls_settings)

    assert _refusal(refused.value) == expected_refusal
    assert {file.name: file.read_bytes() for file in pod_case.result.iterdir()} == {
        "earlier": b"result"
    }


@pytest.mark.figure_placeholders
def test_the_report_refuses_a_result_of_the_method(
    pod_case: PodCase,
    expected_refusal: tuple[object, ...],
    neuralls_settings: NeurallsSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result is one a compare without the check wrote."""
    monkeypatch.setattr(comparison_prepare, "require_disjoint_members", lambda *_args: None)
    compare_case(pod_case.path, neuralls_settings)

    with pytest.raises(FitOnHeldOutMembersError) as refused:
        report_case(pod_case.path, neuralls_settings)

    assert _refusal(refused.value) == expected_refusal
