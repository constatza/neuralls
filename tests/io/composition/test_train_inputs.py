"""Which assignments train, and what a train stage reads, from configs on disk."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.assignments.train_inputs import train_inputs
from neuralls.composition.assignments.train_units import train_units, trained_assignments
from neuralls.platform.config.loaders import load_case_config
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.types import AssignmentId
from tests.comparison_support import write_dataset_config

_NET = AssignmentId("net-train")
_NET_JOB = {
    "run": {
        "type": "train",
        "seed": 42,
        "precision": "64",
        "training": "../profiles/training.toml",
        "tracking": "../tracking.toml",
    },
    "model": {
        "class": "ScaleEquivariantFFNN",
        "module_path": "dlkit.nn",
        "hidden_size": 2,
        "num_layers": 1,
    },
    "data": {"class": "FlexibleDataset", "module": {"class": "ArrayDataModule"}},
}
"""A train job whose training and tracking sections are profiles; the tracking profile is the
checkout's shared tracking config, which every train stage reads anyway."""


@pytest.fixture
def settings(tmp_path: Path) -> NeurallsSettings:
    return NeurallsSettings(
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed", output_dir=tmp_path / "out"
    )


@pytest.fixture
def case_path(tmp_path: Path) -> Path:
    """A POD recipe assignment, then the network ``net-train``, both on dataset ``train``."""
    configs = tmp_path / "configs"
    for directory in ("datasets", "jobs", "profiles", "cases/toy"):
        (configs / directory).mkdir(parents=True)
    write_dataset_config(configs / "datasets" / "train.toml", "train")
    (configs / "tracking.toml").write_text(
        tomli_w.dumps({"tracking": {"backend": "mlflow"}}), encoding="utf-8"
    )
    (configs / "profiles" / "training.toml").write_text(
        tomli_w.dumps({"training": {"trainer": {"max_epochs": 1, "accelerator": "cpu"}}}),
        encoding="utf-8",
    )
    (configs / "jobs" / "pod.toml").write_text(
        tomli_w.dumps({"run": {"type": "pod"}, "pod": {"rank": 2}}), encoding="utf-8"
    )
    (configs / "jobs" / "net.toml").write_text(tomli_w.dumps(_NET_JOB), encoding="utf-8")
    case = configs / "cases" / "toy" / "default.toml"
    case.write_text(
        tomli_w.dumps(
            {
                "datasets": [{"path": "../../datasets/train.toml"}],
                "jobs": [
                    {"id": "pod", "path": "../../jobs/pod.toml"},
                    {"id": "net", "path": "../../jobs/net.toml", "architecture": "Tiny Net"},
                ],
                "assignments": [
                    {"id": "pod-train", "dataset": "train", "job": "pod"},
                    {"id": str(_NET), "dataset": "train", "job": "net"},
                ],
            }
        ),
        encoding="utf-8",
    )
    return case


def test_trained_assignments_leave_out_pod_recipes(
    case_path: Path, settings: NeurallsSettings
) -> None:
    case = load_case_config(case_path, settings)

    assert trained_assignments(case, case_path.parent, settings) == (_NET,)


def test_train_inputs_list_each_file_once_in_read_order(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    """The job, its profiles in key order, the dataset config, the tracking config (here already
    listed as a profile), then the dataset's rows, split and manifest."""
    case = load_case_config(case_path, settings)
    (unit,) = train_units(case, case_path.parent, settings)
    configs = tmp_path / "configs"
    dataset = tmp_path / "processed" / "train"

    inputs = train_inputs(unit, case_path.parent, settings, tmp_path)

    assert inputs.files == (
        configs / "jobs" / "net.toml",
        configs / "profiles" / "training.toml",
        configs / "tracking.toml",
        configs / "datasets" / "train.toml",
        dataset / "dataset.h5",
        dataset / "split.json",
        dataset / "manifest.json",
    )
