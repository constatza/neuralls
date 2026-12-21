"""Method data origin is resolved from the checkpoint's training identity."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Never, TypedDict, Unpack

import pytest
from dlkit.infrastructure.types.split import IndexSplit
from mlflow.exceptions import MlflowException

from neuralls.composition.comparison.method_data_origin import (
    CheckpointBased,
    InlineFit,
    MethodDataOrigin,
    NoFitData,
    PinnedSplit,
    TrainingDataUnavailable,
    VerifiedTrainingDataset,
    resolve_method_data_origin,
)
from neuralls.domain.identity import IdentityTag
from neuralls.domain.solver.models.cost import FitFolds
from neuralls.platform.config.models.coarsening import (
    AggregationCoarseningConfig,
    NeuralPODCoarseningConfig,
    PODCoarseningConfig,
)
from neuralls.platform.config.models.dataset_source import DatasetFile, DatasetSource, source_file
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    IC0PreconditionerConfig,
    NeuralAMGPreconditionerConfig,
    NeuralPreconditionerConfig,
    NeuralTransferConfig,
    PreconditionerConfig,
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.shared.digest import Digest

SPLIT_DIGEST = "sha256:" + "5" * 64
PINNED = PinnedSplit(
    IndexSplit(train=(0, 1), validation=(2,), test=(3,), predict=None), SPLIT_DIGEST
)
DATASET_DIGEST = "sha256:abcdef01234567890123456789abcdef0123456789"
"""The training dataset's current digest; it extends the prefix its run recorded."""
TRAINING_TAGS = {
    IdentityTag.COMPONENTS: json.dumps({"dataset": DATASET_DIGEST[:23], "split": SPLIT_DIGEST[:23]})
}
"""The identity a training run records: digest prefixes of its dataset and split."""


class Lookups(TypedDict, total=False):
    """The resolver's lookups, each typed as `resolve_method_data_origin` takes it."""

    run_tags: Callable[[str], Mapping[str, str]]
    training_dataset_dir: Callable[[DatasetSource], Path]
    dataset_digest: Callable[[Path], Digest]
    pinned_split: Callable[[Path], PinnedSplit | None]


def _unexpected(what: str) -> Callable[[object], Never]:
    def lookup(_: object) -> Never:
        pytest.fail(f"unexpected {what}")

    return lookup


def _raises(error: Exception) -> Callable[[object], Never]:
    def lookup(_: object) -> Never:
        raise error

    return lookup


VERIFIED: Lookups = {
    "run_tags": lambda run_id: TRAINING_TAGS,
    "training_dataset_dir": lambda source: Path("training-dataset"),
    "dataset_digest": lambda path: DATASET_DIGEST,
}
"""Lookups under which a checkpoint's training data verifies; a test overrides one."""


UNEXPECTED: Lookups = {
    "run_tags": _unexpected("run lookup"),
    "training_dataset_dir": _unexpected("data config lookup"),
    "dataset_digest": _unexpected("dataset hash"),
    "pinned_split": lambda path: PINNED,
}
"""Default lookups: every lookup a method without a checkpoint must never make fails."""


def _resolve(cfg: PreconditionerConfig, **lookups: Unpack[Lookups]) -> MethodDataOrigin:
    return resolve_method_data_origin(cfg, **{**UNEXPECTED, **lookups})


@pytest.fixture
def fit_dir() -> Path:
    return Path("fit-dataset")


@pytest.fixture
def neural() -> NeuralPreconditionerConfig:
    return NeuralPreconditionerConfig(
        type=PreconditionerType.NEURAL,
        architecture="Net",
        data_source=DatasetFile(Path("training.toml")),
        resolved_run_id="run-1",
        resolved_checkpoint_path=Path("network.pt"),
    )


@pytest.fixture
def neural_pod(fit_dir: Path) -> AMGPreconditionerConfig:
    return AMGPreconditionerConfig(
        coarsening=NeuralPODCoarseningConfig(
            dataset_dir=fit_dir,
            input_names=("params",),
            data_source=DatasetFile(Path("training.toml")),
            resolved_run_id="run-1",
            resolved_checkpoint_path=Path("network.pt"),
        )
    )


@pytest.fixture
def two_checkpoint_method() -> NeuralAMGPreconditionerConfig:
    return NeuralAMGPreconditionerConfig(
        prolongation=NeuralTransferConfig(
            checkpoint_path=Path("p.pt"),
            resolved_run_id="run-p",
            data_source=DatasetFile(Path("p.toml")),
        ),
        restriction=NeuralTransferConfig(
            checkpoint_path=Path("r.pt"),
            resolved_run_id="run-r",
            data_source=DatasetFile(Path("r.toml")),
        ),
    )


@pytest.mark.parametrize(
    "cfg",
    [
        StandardPreconditionerConfig(type=PreconditionerType.IDENTITY),
        StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
        IC0PreconditionerConfig(),
        AMGPreconditionerConfig(coarsening=AggregationCoarseningConfig()),
    ],
)
def test_bare_methods_have_no_fit_data(cfg: PreconditionerConfig) -> None:
    assert isinstance(_resolve(cfg), NoFitData)


def test_pod_is_fitted_inline_from_its_snapshot_dataset(fit_dir: Path) -> None:
    cfg = AMGPreconditionerConfig(coarsening=PODCoarseningConfig(dataset_dir=fit_dir))
    assert _resolve(cfg) == InlineFit(PODCoarseningConfig(dataset_dir=fit_dir))


def test_checkpoint_blocks_mismatched_recorded_digest(neural: NeuralPreconditionerConfig) -> None:
    with pytest.raises(ValueError, match="training dataset digest mismatch"):
        _resolve(neural, **{**VERIFIED, "dataset_digest": lambda path: "sha256:123456789"})


@pytest.mark.parametrize(
    "method", ["neural", "neural_pod"], ids=["neural", "neural-pod-parameters-not-provenance"]
)
def test_a_checkpoint_uses_its_verified_training_dataset(
    method: str, request: pytest.FixtureRequest
) -> None:
    """A neural POD's parameter dataset is runtime input, never its training provenance."""
    origin = _resolve(request.getfixturevalue(method), **VERIFIED)

    assert isinstance(origin, CheckpointBased)
    assert origin.training_data == VerifiedTrainingDataset(
        Path("training-dataset"), DATASET_DIGEST, PINNED, FitFolds.TRAIN_AND_VALIDATION
    )


def test_two_checkpoints_on_one_training_digest_share_one_dataset(
    two_checkpoint_method: NeuralAMGPreconditionerConfig,
) -> None:
    origin = _resolve(two_checkpoint_method, **VERIFIED)

    assert isinstance(origin, CheckpointBased)
    assert len(origin.checkpoint_refs) == 2
    assert origin.training_data == VerifiedTrainingDataset(
        Path("training-dataset"), DATASET_DIGEST, PINNED, FitFolds.TRAIN_AND_VALIDATION
    )


def test_two_checkpoints_on_different_training_digests_have_no_single_dataset(
    two_checkpoint_method: NeuralAMGPreconditionerConfig,
) -> None:
    origin = _resolve(
        two_checkpoint_method,
        run_tags=lambda run_id: {
            IdentityTag.COMPONENTS: json.dumps(
                {
                    "dataset": "sha256:" + ("a" if run_id == "run-p" else "b") * 16,
                    "split": SPLIT_DIGEST[:23],
                }
            )
        },
        training_dataset_dir=lambda source: Path(source_file(source).stem),
        dataset_digest=lambda path: "sha256:" + ("a" if path.name == "p" else "b") * 64,
    )
    assert isinstance(origin, CheckpointBased)
    assert origin.training_data == TrainingDataUnavailable(
        "checkpoints use different training datasets"
    )


@pytest.mark.parametrize(
    ("lookups", "reason"),
    [
        (
            {"run_tags": _raises(MlflowException("missing run"))},
            "training run cannot be read",
        ),
        ({"run_tags": _raises(OSError("store offline"))}, "training run cannot be read"),
        ({"run_tags": lambda run_id: {}}, "training run has no dataset identity"),
        (
            {**VERIFIED, "dataset_digest": _raises(FileNotFoundError("training-dataset"))},
            "training dataset is unavailable",
        ),
        (
            {
                **VERIFIED,
                "pinned_split": lambda path: PinnedSplit(PINNED.split, "sha256:" + "6" * 64),
            },
            "training split differs from the pinned split",
        ),
        ({**VERIFIED, "pinned_split": lambda path: None}, "training dataset has no pinned split"),
    ],
    ids=[
        "missing-run",
        "store-offline",
        "no-dataset-identity",
        "no-local-dataset",
        "re-pinned-split",
        "unpinned-dataset",
    ],
)
def test_unverifiable_training_data_is_unavailable_with_its_reason(
    neural: NeuralPreconditionerConfig, lookups: Lookups, reason: str
) -> None:
    """A run that cannot be read never reaches the dataset lookups (they fail if called)."""
    origin = _resolve(neural, **lookups)

    assert isinstance(origin, CheckpointBased)
    assert origin.training_data == TrainingDataUnavailable(reason)
