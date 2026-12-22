"""What a compare and a report stage read, from configs on disk, and the check that every compare
input exists."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.assignments.compare_inputs import (
    CompareInputs,
    MissingCompareInputsError,
    compare_inputs,
    require_compare_inputs,
)
from neuralls.composition.assignments.report_inputs import (
    ReportTarget,
    report_inputs,
)
from neuralls.composition.comparison.method_data_origin import InlineFit, NoFitData
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.loaders import load_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import report_unit
from neuralls.shared.types import PreconditionerName
from tests.comparison_support import write_dataset_config
from tests.presentation_support import pod_spec

_DATASET_FILES = ("dataset.h5", "split.json", "manifest.json")


@pytest.fixture
def settings(tmp_path: Path) -> NeurallsSettings:
    return NeurallsSettings(
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed", output_dir=tmp_path / "out"
    )


@pytest.fixture
def case_path(tmp_path: Path) -> Path:
    """A Jacobi and a POD-CG method fitted on ``fit``, solved on ``eval`` with a raw-LHS RHS."""
    configs = tmp_path / "configs"
    (configs / "datasets").mkdir(parents=True)
    (configs / "jobs").mkdir()
    (configs / "cases" / "toy").mkdir(parents=True)
    write_dataset_config(configs / "datasets" / "fit.toml", "fit")
    write_dataset_config(configs / "datasets" / "eval.toml", "eval")
    (configs / "jobs" / "pod.toml").write_text(
        tomli_w.dumps({"run": {"type": "pod"}, "pod": {"rank": 2}}), encoding="utf-8"
    )
    case = configs / "cases" / "toy" / "default.toml"
    raw_lhs = {"kind": "raw_lhs", "path": "${NEURALLS_RAW_DIR}/lhs.txt"}
    case.write_text(
        tomli_w.dumps(
            {
                "comparison_baseline": {
                    "preconditioners": [{"name": "jacobi", "type": "jacobi"}],
                },
                "datasets": [
                    {"path": "../../datasets/fit.toml"},
                    {"path": "../../datasets/eval.toml"},
                ],
                "jobs": [{"id": "pod", "path": "../../jobs/pod.toml"}],
                "assignments": [{"dataset": "fit", "job": "pod"}],
                "comparisons": [
                    {"matrix_dataset": "eval", "rhs_source": {"kind": "gaussian"}},
                    {"matrix_dataset": "eval", "rhs_source": raw_lhs},
                ],
            }
        ),
        encoding="utf-8",
    )
    return case


def test_compare_inputs_name_its_configs_datasets_and_raw_vectors(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    case = load_case_config(case_path, settings)
    processed = tmp_path / "processed"

    inputs = compare_inputs(case, case_path.parent, settings)

    assert inputs == CompareInputs(
        configs=(
            tmp_path / "configs" / "datasets" / "fit.toml",
            tmp_path / "configs" / "datasets" / "eval.toml",
            tmp_path / "configs" / "jobs" / "pod.toml",
        ),
        dataset_files=(
            *(processed / "eval" / file for file in _DATASET_FILES),
            *(processed / "fit" / file for file in _DATASET_FILES),
        ),
        raw_vectors=(tmp_path / "raw" / "lhs.txt",),
    )
    with pytest.raises(MissingCompareInputsError) as raised:
        require_compare_inputs(inputs)
    assert raised.value.missing == (*inputs.dataset_files, *inputs.raw_vectors)


def test_report_inputs_name_each_methods_result_the_recorded_splits_and_the_fit_timings(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    """A fitted method is charged its fit dataset's generation, so its timing is an input."""
    unit = report_unit(load_case_config(case_path, settings))
    processed = tmp_path / "processed"

    inputs = report_inputs(
        unit,
        case_path.parent,
        settings,
        checkout=tmp_path,
        target=ReportTarget(CaseConfigKey("toy", "default")),
    )

    pod = pod_spec(processed / "fit", 2)
    results = tmp_path / "results" / "toy" / "default"
    assert (inputs.configs, inputs.dataset_dirs, inputs.fit_timings) == (
        (
            tmp_path / "configs" / "datasets" / "fit.toml",
            tmp_path / "configs" / "datasets" / "eval.toml",
            tmp_path / "configs" / "jobs" / "pod.toml",
        ),
        (processed / "fit", processed / "eval"),
        {processed / "fit": tmp_path / "timings" / "datasets" / "fit.toml"},
    )
    assert [(method.name, method.result, method.origin) for method in inputs.methods] == [
        (PreconditionerName("jacobi"), results / "jacobi", NoFitData()),
        (PreconditionerName(pod.name), results / pod.name, InlineFit(pod.coarsening)),
    ]
