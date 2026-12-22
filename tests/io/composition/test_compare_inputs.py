"""What a compare stage reads, from configs on disk, and its check that every input exists."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.pipeline.compare_inputs import (
    CompareInputs,
    MissingCompareInputsError,
    compare_inputs,
    require_compare_inputs,
)
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.loaders import load_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.types import DatasetId
from tests.comparison_support import write_dataset_config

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


def test_compare_inputs_name_its_configs_datasets_raw_vectors_and_fit_timings(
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
        timings=(DatasetId("fit"),),
    )
    with pytest.raises(MissingCompareInputsError) as raised:
        require_compare_inputs(inputs, CheckoutRoot(tmp_path))
    assert raised.value.missing == (
        *inputs.dataset_files,
        *inputs.raw_vectors,
        tmp_path / "timings" / "datasets" / "fit.toml",
    )
