"""The identity stamp and content digest are written only after the streamed dataset is committed.

The event order is recorded through two seams: the commit rename in ``finalize`` and the
stamp function in ``dataset_builder``. Dense and CSR builds commit through the same staged
rename, each interrupted through its own stream seam. The shared matrix source and spec
fixtures come from ``tests/atomic_support.py`` through ``tests/io/generation/conftest.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from scipy.sparse import csr_array
from tests.dataset_support import build_test_dataset

from neuralls.composition.generation import dataset_builder
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.identity import StageIdentity
from neuralls.platform.storage import staged_commit
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME
from neuralls.shared.types import DatasetFormat, LayoutType, MatrixFormat

_INTERRUPT_AFTER_BATCHES = 1
_RENAME = "rename"
_STAMP = "stamp"


@pytest.fixture
def stage_identity() -> StageIdentity:
    return StageIdentity(stage="generation", key="atomic-commit-test", components={"spec": "fixed"})


@pytest.fixture
def event_log(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record rename and stamp events in the order they happen."""
    events: list[str] = []
    original_rename = staged_commit._rename_staged
    original_stamp: Callable[..., None] = dataset_builder._stamp_dataset_identity

    def _recording_rename(staging: Path, final: Path) -> None:
        events.append(_RENAME)
        original_rename(staging, final)

    def _recording_stamp(dataset_dir: Path, *args: object, **kwargs: object) -> None:
        events.append(_STAMP)
        original_stamp(dataset_dir, *args, **kwargs)

    monkeypatch.setattr(staged_commit, "_rename_staged", _recording_rename)
    monkeypatch.setattr(dataset_builder, "_stamp_dataset_identity", _recording_stamp)
    return events


@pytest.fixture
def interrupt_csr_stream(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    """Make the streamed CSR sink raise on the batch after ``n`` batches were written."""

    def _install(after_batches: int) -> None:
        def _open(
            dataset_format: DatasetFormat,
            container: Path,
            *,
            planned_samples: int,
            layout: LayoutType,
        ) -> object:
            from neuralls.platform.storage import csr_storage

            inner = csr_storage.open_csr_matrix_stream(
                dataset_format, container, planned_samples=planned_samples, layout=layout
            )
            written = 0

            class _InterruptedStream:
                def write_batch(self, samples: Sequence[csr_array]) -> None:
                    nonlocal written
                    if written >= after_batches:
                        raise RuntimeError("injected interruption")
                    written += 1
                    inner.write_batch(samples)

                def close(self) -> object:
                    return inner.close()

            return _InterruptedStream()

        monkeypatch.setattr(
            "neuralls.composition.generation.csr_streaming.open_csr_matrix_stream", _open
        )

    return _install


@pytest.mark.parametrize(
    "matrix_format", [MatrixFormat.DENSE, MatrixFormat.CSR], ids=["dense", "csr"]
)
def test_identity_stamped_after_rename(
    matrix_format: MatrixFormat,
    atomic_source: SourceSpec,
    atomic_spec: DatasetSpec,
    dense_format: DatasetFormat,
    stage_identity: StageIdentity,
    event_log: list[str],
    tmp_path: Path,
) -> None:
    final = tmp_path / "dataset"
    build_test_dataset(
        atomic_source,
        atomic_spec,
        str(final),
        dataset_format=dense_format,
        identity=stage_identity,
        matrix_format=matrix_format,
    )
    assert event_log == [_RENAME, _STAMP]
    manifest = json.loads((final / DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["identity_key"] == stage_identity.key
    assert manifest["content_digest"]


@pytest.mark.parametrize(
    ("matrix_format", "interrupt_fixture"),
    [(MatrixFormat.DENSE, "interrupt_writer"), (MatrixFormat.CSR, "interrupt_csr_stream")],
    ids=["dense", "csr"],
)
def test_interrupted_run_has_no_identity(
    request: pytest.FixtureRequest,
    matrix_format: MatrixFormat,
    interrupt_fixture: str,
    atomic_source: SourceSpec,
    atomic_spec: DatasetSpec,
    dense_format: DatasetFormat,
    stage_identity: StageIdentity,
    event_log: list[str],
    tmp_path: Path,
) -> None:
    """An interrupted dense or CSR build leaves no final directory and stamps nothing."""
    interrupt: Callable[[int], None] = request.getfixturevalue(interrupt_fixture)
    interrupt(_INTERRUPT_AFTER_BATCHES)
    final = tmp_path / "dataset"
    with pytest.raises(RuntimeError):
        build_test_dataset(
            atomic_source,
            atomic_spec,
            str(final),
            dataset_format=dense_format,
            identity=stage_identity,
            matrix_format=matrix_format,
        )
    assert event_log == []
    assert not final.exists()
    for manifest in tmp_path.rglob(DATASET_MANIFEST_FILENAME):
        stored = json.loads(manifest.read_text(encoding="utf-8"))
        assert stored.get("identity_key") is None
