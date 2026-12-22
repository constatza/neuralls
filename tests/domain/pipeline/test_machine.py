"""The ``pipeline/machine.yaml`` document of in-memory machine vars."""

from __future__ import annotations

import pytest
import yaml

from neuralls.domain.pipeline.machine import (
    InvalidThreadCountError,
    MachineFacts,
    MachineRoots,
    MachineVars,
    machine_document,
)
from neuralls.shared.runtime_environment import Unreported

_ROOTS = MachineRoots(raw="//NComp/MGroup/raw", processed="/data/processed", output="C:/out")


@pytest.mark.parametrize(
    ("facts", "expected_facts"),
    [
        pytest.param(
            MachineFacts("box", "Ryzen 5", 12, 6, "cpu"),
            {"host": "box", "cpu_model": "Ryzen 5", "cpu_logical_count": 12, "threads": 6},
            id="reported",
        ),
        pytest.param(
            MachineFacts(Unreported.UNKNOWN, Unreported.UNKNOWN, Unreported.UNKNOWN, 1, "cpu"),
            {
                "host": "unknown",
                "cpu_model": "unknown",
                "cpu_logical_count": "unknown",
                "threads": 1,
            },
            id="unreported-as-plain-text",
        ),
    ],
)
def test_machine_document(facts: MachineFacts, expected_facts: dict[str, object]) -> None:
    document = dict(machine_document(MachineVars(_ROOTS, facts)))

    # Through YAML's safe writer and reader, which represent only plain types.
    assert yaml.safe_load(yaml.safe_dump(document)) == {
        "roots": {"raw": "//NComp/MGroup/raw", "processed": "/data/processed", "output": "C:/out"},
        "machine": {**expected_facts, "device": "cpu"},
    }


def test_a_stage_runs_on_at_least_one_thread() -> None:
    with pytest.raises(InvalidThreadCountError) as raised:
        MachineFacts("box", "Ryzen 5", 12, 0, "cpu")
    assert raised.value.threads == 0
