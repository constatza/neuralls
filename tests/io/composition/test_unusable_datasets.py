"""No compare starts on a dataset that is missing, partial, undescribed or without a readable split."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.assignments.compare_inputs import MissingCompareInputsError
from neuralls.composition.generation.dataset_builder import start_build
from neuralls.platform.config.case_path import CaseConfigPath
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.dataset_hold import hold_datasets
from neuralls.platform.storage.generation_formats import HDF5_FILENAME
from neuralls.platform.storage.manifest import (
    DatasetGenerationIncompleteError,
    MissingDatasetProvenanceError,
)
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME
from neuralls.shared.errors import StageInputsStale, StageInputsStaleReason
from tests.case_run_support import compare_case
from tests.comparison_support import write_dataset_config
from tests.dataset_support import generate_config, strip_provenance

_MATRIX, _FIT = "eval", "fit"


@pytest.fixture
def settings(tmp_path: Path) -> NeurallsSettings:
    """Data roots under ``tmp_path``."""
    return NeurallsSettings(
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed", output_dir=tmp_path / "out"
    )


@pytest.fixture
def case_path(
    tmp_path: Path, settings: NeurallsSettings, make_data_config: Callable[..., DataConfigFile]
) -> CaseConfigPath:
    """A POD method fitted on ``fit`` and solved on ``eval``, both generated."""
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    configs = checkout / "toy"
    configs.mkdir()
    for dataset_id in (_MATRIX, _FIT):
        write_dataset_config(configs / f"{dataset_id}.toml", dataset_id)
        generate_config(make_data_config(dataset_id=dataset_id), settings.processed_dir)
    (configs / "pod.toml").write_text(
        tomli_w.dumps({"run": {"type": "pod"}, "pod": {"rank": 1}}), encoding="utf-8"
    )
    case = configs / "default.toml"
    case.write_text(
        tomli_w.dumps(
            {
                "datasets": [{"path": f"{_MATRIX}.toml"}, {"path": f"{_FIT}.toml"}],
                "jobs": [{"id": "pod", "path": "pod.toml"}],
                "assignments": [{"dataset": _FIT, "job": "pod"}],
                "comparisons": [{"matrix_dataset": _MATRIX, "rhs_source": {"kind": "gaussian"}}],
            }
        ),
        encoding="utf-8",
    )
    return CaseConfigPath.resolve(case)


def _never_generated(dataset: Path) -> None:
    for file in (HDF5_FILENAME, SPLIT_FILENAME, DATASET_MANIFEST_FILENAME):
        (dataset / file).unlink()


def _build_died(dataset: Path) -> None:
    with start_build(dataset, "hdf5"):
        """The build ends here, before it wrote anything but its mark."""


def _without_split(dataset: Path) -> None:
    (dataset / SPLIT_FILENAME).unlink()


def _malformed_split(dataset: Path) -> None:
    (dataset / SPLIT_FILENAME).write_text('{"train": 1}', encoding="utf-8")


@pytest.mark.parametrize("dataset_id", [_MATRIX, _FIT])
@pytest.mark.parametrize(
    ("spoil", "error"),
    [
        (_never_generated, MissingCompareInputsError),
        (_build_died, DatasetGenerationIncompleteError),
        (strip_provenance, MissingDatasetProvenanceError),
        (_without_split, MissingCompareInputsError),
        (_malformed_split, ValueError),
    ],
)
def test_a_compare_refuses_an_unusable_matrix_or_fit_dataset_before_it_writes(
    case_path: CaseConfigPath,
    settings: NeurallsSettings,
    dataset_id: str,
    spoil: Callable[[Path], None],
    error: type[Exception],
) -> None:
    dataset = settings.processed_dir / dataset_id
    spoil(dataset)

    with pytest.raises(error) as refused:
        compare_case(case_path, settings)

    match refused.value:
        case MissingCompareInputsError(missing=missing):
            assert ({file.parent for file in missing}, refused.value.key) == (
                {dataset},
                case_path.key,
            )
        case DatasetGenerationIncompleteError() | MissingDatasetProvenanceError() as named:
            assert named.dataset_dir == dataset
    assert not (case_path.path.parents[1] / "results").exists()


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        (_never_generated, StageInputsStaleReason.NOT_GENERATED),
        (_without_split, StageInputsStaleReason.SPLIT_MISSING),
    ],
)
def test_no_run_holds_a_dataset_without_a_manifest_or_a_split(
    data_config: DataConfigFile,
    tmp_path: Path,
    spoil: Callable[[Path], None],
    reason: StageInputsStaleReason,
) -> None:
    dataset = generate_config(data_config, tmp_path)
    spoil(dataset)

    with pytest.raises(StageInputsStale) as refused, hold_datasets((dataset,)):
        pass

    assert refused.value.reason is reason
