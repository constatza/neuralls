"""A case entry naming a dataset or job id the case does not define is one typed load error."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import (
    CaseConfig,
    RegistryRef,
    UndefinedRegistryRefError,
)

_GAUSSIAN = {"kind": "gaussian"}


def _raw_case(**entries: object) -> dict[str, object]:
    return {
        "datasets": [{"id": "solutions", "source": DatasetFile(Path("datasets/solutions.toml"))}],
        "jobs": [{"id": "job", "path": "jobs/job.toml"}],
        **entries,
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            _raw_case(comparisons=[{"id": "c", "matrix_dataset": "gone", "rhs_source": _GAUSSIAN}]),
            (RegistryRef.COMPARISON_DATASET, "c", "gone"),
        ),
        (
            _raw_case(
                comparison_sweeps=[
                    {
                        "id_prefix": "sweep",
                        "matrix_dataset": "gone",
                        "rhs_source": _GAUSSIAN,
                        "selector": {"kind": "first_n", "n": 1},
                    }
                ]
            ),
            (RegistryRef.SWEEP_DATASET, "sweep", "gone"),
        ),
        (
            _raw_case(assignments=[{"id": "a", "dataset": "gone", "job": "job"}]),
            (RegistryRef.ASSIGNMENT_DATASET, "a", "gone"),
        ),
        (
            _raw_case(assignments=[{"id": "a", "dataset": "solutions", "job": "gone"}]),
            (RegistryRef.ASSIGNMENT_JOB, "a", "gone"),
        ),
    ],
    ids=["comparison-dataset", "sweep-dataset", "assignment-dataset", "assignment-job"],
)
def test_an_entry_naming_an_undefined_id_is_a_typed_load_error(
    raw: dict[str, object], expected: tuple[RegistryRef, str, str]
) -> None:
    with pytest.raises(ValidationError) as raised:
        CaseConfig.model_validate(raw)

    [entry] = raised.value.errors()
    cause = entry["ctx"]["error"]
    assert isinstance(cause, UndefinedRegistryRefError)
    assert (cause.reason, cause.entry, cause.target) == expected
