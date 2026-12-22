"""Integration tests for CaseConfig auto-id and display-name filling.

These tests verify that the CaseConfig validator correctly infers missing id and
display_name fields in AssignmentEntry and ComparisonRegistryEntry, using the
registry entries (datasets and jobs) to fill in labels.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import CaseConfig


@pytest.fixture
def dataset_entry_gaussian() -> dict[str, object]:
    """Registry entry for Gaussian CG-1 45x15 dataset."""
    return {
        "id": "gaussian-cg0-45x15",
        "source": DatasetFile(Path("fake/gaussian.toml")),
    }


@pytest.fixture
def job_entry_ffnn() -> dict[str, object]:
    """Registry entry for FFNN Standard job."""
    return {
        "id": "ffnn-standard",
        "path": Path("fake/ffnn.toml"),
    }


@pytest.fixture
def minimal_case_raw(
    dataset_entry_gaussian: dict[str, object],
    job_entry_ffnn: dict[str, object],
) -> dict[str, object]:
    """Minimal valid case config with registry entries but empty assignments/comparisons."""
    return {
        "datasets": [dataset_entry_gaussian],
        "jobs": [job_entry_ffnn],
        "assignments": [],
        "comparisons": [],
    }


# ============================================================================
# Assignments — auto-fill tests
# ============================================================================


def test_missing_ids_are_filled_from_the_registry_entries(
    minimal_case_raw: dict[str, object],
) -> None:
    """An assignment id is job first, else slugified from its title; a comparison id joins its
    matrix dataset and RHS kind; a title is never rebuilt from ids."""
    pair = {"dataset": "gaussian-cg0-45x15", "job": "ffnn-standard"}
    config = CaseConfig.model_validate(
        {
            **minimal_case_raw,
            "assignments": [pair, {**pair, "display_name": "My Run"}, {**pair, "id": "my-id"}],
            "comparisons": [
                {"matrix_dataset": "gaussian-cg0-45x15", "rhs_source": {"kind": kind}}
                for kind in ("gaussian", "dataset")
            ],
        }
    )

    assert [(entry.id, entry.display_name) for entry in config.assignments] == [
        ("ffnn-standard-gaussian-cg0-45x15", None),
        ("my-run", "My Run"),
        ("my-id", None),
    ]
    assert [(entry.id, entry.display_name) for entry in config.comparisons] == [
        ("gaussian-cg0-45x15-gaussian", None),
        ("gaussian-cg0-45x15-dataset", None),
    ]


def test_duplicate_auto_ids_raise_validation_error(
    minimal_case_raw: dict[str, object],
) -> None:
    """Reject assignment entries when auto-id generation results in duplicates.

    Two assignments with the same dataset and job but no explicit id will
    both auto-generate the same id, which should be rejected.
    """
    raw = dict(minimal_case_raw)
    raw["assignments"] = [
        {
            "dataset": "gaussian-cg0-45x15",
            "job": "ffnn-standard",
            # auto-generates "ffnn-standard-gaussian-cg0-45x15"
        },
        {
            "dataset": "gaussian-cg0-45x15",
            "job": "ffnn-standard",
            # also auto-generates "ffnn-standard-gaussian-cg0-45x15" -> duplicate!
        },
    ]
    with pytest.raises(ValidationError):
        CaseConfig.model_validate(raw)
