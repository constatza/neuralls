"""The ids a case fills in for its assignments and comparisons, and the entries it refuses."""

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


def test_missing_ids_are_filled_from_what_the_entry_names(
    minimal_case_raw: dict[str, object],
) -> None:
    """An assignment id is job first; a comparison id joins its matrix dataset and RHS kind,
    and tells a masked source from the unmasked one."""
    pair = {"dataset": "gaussian-cg0-45x15", "job": "ffnn-standard"}
    config = CaseConfig.model_validate(
        {
            **minimal_case_raw,
            "assignments": [pair, {**pair, "id": "my-id"}],
            "comparisons": [
                {"matrix_dataset": "gaussian-cg0-45x15", "rhs_source": source}
                for source in (
                    {"kind": "gaussian", "mask": {"kind": "none"}},
                    {"kind": "gaussian", "mask": {"kind": "random"}},
                    {"kind": "dataset"},
                )
            ],
        }
    )

    assert [entry.id for entry in config.assignments] == [
        "ffnn-standard-gaussian-cg0-45x15",
        "my-id",
    ]
    assert [entry.id for entry in config.comparisons] == [
        "gaussian-cg0-45x15-gaussian",
        "gaussian-cg0-45x15-gaussian-masked",
        "gaussian-cg0-45x15-dataset",
    ]


COMPARISON = {"matrix_dataset": "gaussian-cg0-45x15", "rhs_source": {"kind": "gaussian"}}
ASSIGNMENT = {"dataset": "gaussian-cg0-45x15", "job": "ffnn-standard"}
RAW_SOURCE = {"kind": "raw_rhs", "path": "fake/b.txt"}


@pytest.mark.parametrize(
    ("table", "entry", "refused"),
    [
        (
            "assignments",
            {**ASSIGNMENT, "display_name": "My run"},
            ("extra_forbidden", "display_name"),
        ),
        (
            "comparisons",
            {**COMPARISON, "display_name": "My run"},
            ("extra_forbidden", "display_name"),
        ),
        (
            "comparisons",
            {**COMPARISON, "require_non_residual_rhs": False},
            ("extra_forbidden", "require_non_residual_rhs"),
        ),
        ("comparisons", {**COMPARISON, "rhs_source": RAW_SOURCE}, ("missing", "row_kind")),
        (
            "comparisons",
            {**COMPARISON, "rhs_source": {**RAW_SOURCE, "row_kind": "cg_internal"}},
            ("value_error", "row_kind"),
        ),
        ("comparisons", {**COMPARISON, "id": "two words"}, ("string_pattern_mismatch", "id")),
    ],
)
def test_an_entry_that_no_compare_could_run_is_refused_when_the_case_is_parsed(
    minimal_case_raw: dict[str, object],
    table: str,
    entry: dict[str, object],
    refused: tuple[str, str],
) -> None:
    with pytest.raises(ValidationError) as error:
        CaseConfig.model_validate({**minimal_case_raw, table: [entry]})

    assert [(item["type"], item["loc"][-1]) for item in error.value.errors()] == [refused]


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
