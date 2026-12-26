"""Serialization and deserialization helpers for dataset manifests."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.platform.storage.facts_codec import (
    decode_dataset_presentation,
    encode_dataset_presentation,
)
from neuralls.platform.storage.manifest import (
    BuildId,
    DatasetArtifact,
    DatasetGenerationIncompleteError,
    DatasetManifest,
    DatasetScaling,
    DatasetStamp,
    DatasetVersion,
    GenerationInProgress,
    InvalidDatasetManifestError,
    ManifestState,
    MissingDatasetProvenanceError,
    NotGenerated,
    dataset_id_of,
    manifest_path_for,
)
from neuralls.platform.storage.text_files import write_share_text
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.digest import MalformedDigestError, content_digest, parse_digest
from neuralls.shared.system_scaling import parse_system_scaling
from neuralls.shared.types import LayoutType, MatrixFormat, MatrixSampleId

_IN_PROGRESS_KEY = "generation_in_progress"
"""The only key of an unfinished build's manifest; no dataset manifest has it."""
_IN_PROGRESS_FORMAT_KEY = "format"
_IN_PROGRESS_BUILD_KEY = "build"
_PROVENANCE_KEY = "provenance"
_DATA_DIGEST_KEY = "data_digest"
_MANIFEST_INDENT = 2


def _encode_scaling(scaling: DatasetScaling) -> dict[str, Any]:
    """JSON shape of the scaling block; JSON object keys are strings, so ids are too."""
    return {
        "scaling": scaling.scaling.model_dump(mode="json"),
        "matrix_norm": scaling.matrix_norm,
        "matrix_norm_type": scaling.matrix_norm_type,
        "matrix_scales": {
            str(sample_id): alpha for sample_id, alpha in scaling.matrix_scales.items()
        },
    }


def _decode_scaling(raw: dict[str, Any]) -> DatasetScaling:
    return DatasetScaling(
        scaling=parse_system_scaling(raw["scaling"]),
        matrix_norm=float(raw["matrix_norm"]),
        matrix_norm_type=str(raw["matrix_norm_type"]),
        matrix_scales={
            MatrixSampleId(int(sample_id)): float(alpha)
            for sample_id, alpha in raw["matrix_scales"].items()
        },
    )


def _decode_block[T](dataset_dir: str | Path, field: str, decode: Callable[[], T]) -> T:
    """Decode one manifest block, reporting a missing or malformed block as an invalid manifest."""
    try:
        return decode()
    except (KeyError, TypeError, ValidationError, MalformedDigestError) as error:
        raise InvalidDatasetManifestError(dataset_dir, field) from error


def manifest_to_dict(manifest: DatasetManifest) -> dict[str, Any]:
    """Serialize a typed manifest into the on-disk JSON shape.

    Args:
        manifest: The typed dataset manifest to serialize.

    Returns:
        JSON-compatible dictionary representation.
    """
    payload = asdict(manifest)
    payload["scaling"] = _encode_scaling(manifest.scaling)
    payload.pop("stamp")
    if manifest.stamp is not None:
        payload[_PROVENANCE_KEY] = encode_dataset_presentation(manifest.stamp.presentation)
        payload[_DATA_DIGEST_KEY] = manifest.stamp.data
    payload["matrix"]["shape"] = list(manifest.matrix.shape)
    payload["rhs"]["shape"] = list(manifest.rhs.shape)
    payload["solutions"]["shape"] = list(manifest.solutions.shape)
    if manifest.row_kind is not None:
        payload["row_kind"] = {**asdict(manifest.row_kind), "shape": list(manifest.row_kind.shape)}
    if manifest.matrix_sample_index is not None:
        payload["matrix_sample_index"] = {
            **asdict(manifest.matrix_sample_index),
            "shape": list(manifest.matrix_sample_index.shape),
        }
    payload["params"] = [
        {**entry, "shape": list(param.shape)}
        for entry, param in zip(payload["params"], manifest.params, strict=True)
    ] or None
    # An absent matrix_format means dense; omitting it keeps dense manifests byte-stable.
    artifact_entries = [
        payload["matrix"],
        payload["rhs"],
        payload["solutions"],
        *(payload["params"] or []),
        payload.get("row_kind"),
        payload.get("matrix_sample_index"),
    ]
    for entry in artifact_entries:
        if entry is not None and entry.get("matrix_format") is None:
            entry.pop("matrix_format", None)
    return payload


def _write_manifest(dataset_dir: str | Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as the dataset's manifest, replacing the file in place."""
    write_share_text(
        manifest_path_for(dataset_dir),
        json.dumps(payload, indent=_MANIFEST_INDENT, sort_keys=True),
    )


def save_dataset_manifest(dataset_dir: str | Path, manifest: DatasetManifest) -> None:
    """Write a typed dataset manifest to disk.

    Args:
        dataset_dir: Directory in which to write the manifest file.
        manifest: The typed dataset manifest to persist.
    """
    _write_manifest(dataset_dir, manifest_to_dict(manifest))


def mark_generation_in_progress(
    dataset_dir: str | Path, dataset_format: str
) -> GenerationInProgress:
    """Replace the dataset's manifest with a new build's mark, creating its directory.

    A build calls it before it opens the dataset's store, so until its final manifest
    replaces this one every reader sees an unfinished build, not the previous dataset.

    Returns:
        The mark, which the build must still find before it writes its final manifest
        (`holds_mark`).
    """
    mark = GenerationInProgress(dataset_format, BuildId(uuid.uuid4().hex))
    Path(dataset_dir).mkdir(parents=True, exist_ok=True)
    _write_manifest(dataset_dir, _encode_mark(mark))
    return mark


def holds_mark(dataset_dir: str | Path, mark: GenerationInProgress) -> bool:
    """Whether the dataset's manifest is still ``mark``: no other build has started since.

    A missing manifest, or one another build is writing at this moment, is not ``mark``.
    """
    try:
        return _raw_manifest(dataset_dir) == _encode_mark(mark)
    except TypeError, json.JSONDecodeError:
        return False


def _encode_mark(mark: GenerationInProgress) -> dict[str, Any]:
    return {
        _IN_PROGRESS_KEY: {
            _IN_PROGRESS_FORMAT_KEY: mark.dataset_format,
            _IN_PROGRESS_BUILD_KEY: mark.build,
        }
    }


def _decode_mark(dataset_dir: str | Path, raw: dict[str, Any]) -> GenerationInProgress:
    """The build an unfinished build's manifest names.

    Raises:
        InvalidDatasetManifestError: The manifest names no format or no build.
    """
    return _decode_block(
        dataset_dir,
        _IN_PROGRESS_KEY,
        lambda: GenerationInProgress(
            str(raw[_IN_PROGRESS_KEY][_IN_PROGRESS_FORMAT_KEY]),
            BuildId(str(raw[_IN_PROGRESS_KEY][_IN_PROGRESS_BUILD_KEY])),
        ),
    )


def _raw_manifest(dataset_dir: str | Path) -> dict[str, Any] | None:
    """The manifest file as JSON; None when there is none.

    Raises:
        TypeError: If the file is not a JSON object.
    """
    path = manifest_path_for(dataset_dir)
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError(f"Invalid dataset manifest in {path}")
    return manifest


def load_dataset_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    """Load the raw manifest dictionary of a finished build.

    Args:
        dataset_dir: Directory containing the manifest file.

    Returns:
        Raw manifest as a dictionary.

    Raises:
        FileNotFoundError: If the manifest file does not exist.
        DatasetGenerationIncompleteError: If the dataset's last build did not finish.
        TypeError: If the file is not a JSON object.
    """
    match _raw_manifest(dataset_dir):
        case None:
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path_for(dataset_dir)}")
        case {**raw} if _IN_PROGRESS_KEY in raw:
            raise DatasetGenerationIncompleteError(dataset_dir)
        case raw:
            return raw


def stored_dataset_format(dataset_dir: str | Path) -> str | None:
    """The storage format the dataset at ``dataset_dir`` was, or is being, written in.

    Only the format is read, so a manifest from an older version still answers instead of
    failing to decode. None when no build ever wrote the directory, or when the manifest is
    not JSON: a build killed while writing it left half a file, which must not stop the
    rebuild that replaces it.

    Raises:
        TypeError: If the manifest file is not a JSON object.
        InvalidDatasetManifestError: If the manifest names no format.
    """
    try:
        manifest = _raw_manifest(dataset_dir)
    except json.JSONDecodeError:
        return None
    match manifest:
        case None:
            return None
        case {**raw} if _IN_PROGRESS_KEY in raw:
            return _decode_block(
                dataset_dir,
                _IN_PROGRESS_KEY,
                lambda: str(raw[_IN_PROGRESS_KEY][_IN_PROGRESS_FORMAT_KEY]),
            )
        case raw:
            return _decode_block(dataset_dir, "matrix", lambda: str(raw["matrix"]["format"]))


def read_manifest_state(dataset_dir: str | Path) -> ManifestState:
    """What the dataset directory's manifest says: no build, an unfinished one, or the dataset.

    Raises:
        TypeError: If the manifest file is not a JSON object.
        ValueError: If a finished build's manifest is invalid (see `read_dataset_manifest`).
    """
    match _raw_manifest(dataset_dir):
        case None:
            return NotGenerated()
        case {**raw} if _IN_PROGRESS_KEY in raw:
            return _decode_mark(dataset_dir, raw)
        case _:
            return read_dataset_manifest(dataset_dir)


def read_dataset_manifest(dataset_dir: str | Path) -> DatasetManifest:
    """Load the typed dataset manifest.

    Args:
        dataset_dir: Directory containing the manifest file.

    Returns:
        Typed DatasetManifest object.

    Raises:
        FileNotFoundError: If the manifest file does not exist.
        DatasetGenerationIncompleteError: If the dataset's last build did not finish.
        ValueError: If the manifest is invalid; ``InvalidDatasetManifestError`` (naming the
            block) when its ``scaling``, ``provenance`` or ``data_digest`` block cannot be
            decoded.
    """
    raw = load_dataset_manifest(dataset_dir)

    def _artifact(payload: dict[str, Any]) -> DatasetArtifact:
        return DatasetArtifact(
            path=str(payload["path"]),
            format=str(payload["format"]),
            dtype=str(payload["dtype"]),
            shape=tuple(int(dim) for dim in payload["shape"]),
            index=int(payload["index"]) if payload.get("index") is not None else None,
            n_matrix_samples=(
                int(payload["n_matrix_samples"])
                if payload.get("n_matrix_samples") is not None
                else None
            ),
            key=str(payload["key"]) if payload.get("key") is not None else None,
            layout=LayoutType(payload["layout"]) if payload.get("layout") is not None else None,
            logical_sample_count=(
                int(payload["logical_sample_count"])
                if payload.get("logical_sample_count") is not None
                else None
            ),
            matrix_format=(
                MatrixFormat(payload["matrix_format"])
                if payload.get("matrix_format") is not None
                else None
            ),
        )

    params_raw = raw.get("params") or []
    return DatasetManifest(
        matrix=_artifact(raw["matrix"]),
        rhs=_artifact(raw["rhs"]),
        solutions=_artifact(raw["solutions"]),
        scaling=_decode_block(dataset_dir, "scaling", lambda: _decode_scaling(raw["scaling"])),
        params=tuple(_artifact(payload) for payload in params_raw),
        row_kind=_artifact(raw["row_kind"]) if raw.get("row_kind") is not None else None,
        matrix_sample_index=(
            _artifact(raw["matrix_sample_index"])
            if raw.get("matrix_sample_index") is not None
            else None
        ),
        stamp=_decode_stamp(dataset_dir, raw),
    )


def _decode_stamp(dataset_dir: str | Path, raw: dict[str, Any]) -> DatasetStamp | None:
    """The stamp of a finished build; None when the manifest has neither of its blocks.

    Raises:
        InvalidDatasetManifestError: One block is missing or malformed.
    """
    if _PROVENANCE_KEY not in raw and _DATA_DIGEST_KEY not in raw:
        return None
    return DatasetStamp(
        presentation=_decode_block(
            dataset_dir,
            _PROVENANCE_KEY,
            lambda: decode_dataset_presentation(raw[_PROVENANCE_KEY]),
        ),
        data=_decode_block(
            dataset_dir, _DATA_DIGEST_KEY, lambda: parse_digest(raw[_DATA_DIGEST_KEY])
        ),
    )


def read_dataset_stamp(dataset_dir: str | Path) -> DatasetStamp:
    """Return the dataset's provenance and data digest.

    Raises:
        MissingDatasetProvenanceError: If the dataset was written without them.
    """
    stamp = read_dataset_manifest(dataset_dir).stamp
    if stamp is None:
        raise MissingDatasetProvenanceError(dataset_dir)
    return stamp


def read_dataset_version(dataset_dir: Path) -> DatasetVersion:
    """The contents of the dataset as they are now.

    The data digest is the one its build recorded: the arrays are too large to hash again.

    Raises:
        FileNotFoundError: The dataset has no manifest or no split.
        DatasetGenerationIncompleteError: The dataset's last build did not finish.
        MissingDatasetProvenanceError: The dataset was written without a data digest.
    """
    return DatasetVersion(
        dataset=dataset_id_of(dataset_dir),
        data_digest=read_dataset_stamp(dataset_dir).data,
        split_digest=content_digest(dataset_dir / SPLIT_FILENAME),
    )


def load_dataset_presentation(dataset_dir: str | Path) -> DatasetPresentation:
    """Return the dataset's scientific presentation.

    Raises:
        MissingDatasetProvenanceError: If the dataset was written without provenance.
    """
    return read_dataset_stamp(dataset_dir).presentation


def make_dataset_manifest(
    *,
    matrix: DatasetArtifact,
    rhs: DatasetArtifact,
    solutions: DatasetArtifact,
    scaling: DatasetScaling,
    params: tuple[DatasetArtifact, ...] = (),
    row_kind: DatasetArtifact | None = None,
    matrix_sample_index: DatasetArtifact | None = None,
) -> DatasetManifest:
    """Construct a typed dataset manifest.

    Args:
        matrix: Matrix artifact descriptor.
        rhs: RHS vector artifact descriptor.
        solutions: Solution vector artifact descriptor.
        scaling: How the dataset's systems were scaled.
        params: Optional parameter artifact descriptors.
        row_kind: Optional row-kind artifact descriptor.
        matrix_sample_index: Optional per-row matrix binding artifact descriptor.

    Returns:
        Immutable DatasetManifest, not yet stamped.
    """
    return DatasetManifest(
        matrix=matrix,
        rhs=rhs,
        solutions=solutions,
        scaling=scaling,
        params=params,
        row_kind=row_kind,
        matrix_sample_index=matrix_sample_index,
    )
