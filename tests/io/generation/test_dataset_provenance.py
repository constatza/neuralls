"""build_dataset stamps structured scientific provenance, and stale datasets are refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.dataset_support import build_test_dataset

from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.presentation.provenance import DatasetSourceProvenance
from neuralls.platform.storage.manifest import (
    InvalidDatasetManifestError,
    manifest_path_for,
)
from neuralls.platform.storage.manifest_io import (
    load_dataset_presentation,
)
from neuralls.shared.scientific_description.models import ScientificDescription


@pytest.fixture
def problem() -> DatasetSourceProvenance:
    """A named source problem, as `[source] problem` would produce."""
    return DatasetSourceProvenance(ScientificDescription("Spectral 3D field"))


def test_manifest_stores_keys_and_values_not_notation_or_a_version(
    tmp_path: Path,
    source_spec: SourceSpec,
    dataset_spec: DatasetSpec,
    problem: DatasetSourceProvenance,
) -> None:
    dataset_dir = build_test_dataset(
        source_spec, dataset_spec, str(tmp_path / "ds"), source_provenance=problem
    ).directory

    raw = json.loads(manifest_path_for(dataset_dir).read_text(encoding="utf-8"))

    assert "schema" not in raw
    assert raw["provenance"] == {
        "source": {"base_name": "Spectral 3D field", "facts": [], "context_facts": []},
        "generation": {
            "generated_rows": 1,
            "scaling": {"kind": "none"},
            "root_seed": 42,
            "strategies": [
                {"kind": "neutral_ones", "rows": 1, "seed": {"kind": "derived"}, "parameters": []}
            ],
        },
    }
    assert load_dataset_presentation(dataset_dir).source == problem


def test_tampered_provenance_is_rejected_on_load(
    tmp_path: Path,
    source_spec: SourceSpec,
    dataset_spec: DatasetSpec,
    problem: DatasetSourceProvenance,
) -> None:
    dataset_dir = build_test_dataset(
        source_spec, dataset_spec, str(tmp_path / "ds"), source_provenance=problem
    ).directory
    path = manifest_path_for(dataset_dir)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["provenance"]["generation"]["strategies"][0]["parameters"].append(
        {"key": "not_a_registered_fact", "kind": "integer", "value": 1}
    )
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(InvalidDatasetManifestError) as error:
        load_dataset_presentation(dataset_dir)
    assert error.value.field == "provenance"
