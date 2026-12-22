"""The ``pipeline/machine.yaml`` document of in-memory machine vars."""

from __future__ import annotations

import pytest
import yaml

from neuralls.domain.pipeline.machine import (
    InvalidRootSpellingError,
    InvalidThreadCountError,
    MachineFacts,
    MachineRoots,
    MachineVars,
    RootSpelling,
    machine_document,
)

_ROOTS = MachineRoots(
    raw=RootSpelling("//NComp/MGroup/raw"),
    processed=RootSpelling("/data/processed"),
    output=RootSpelling("C:/out"),
    archive=RootSpelling("//NComp/MGroup/archive"),
)


def test_machine_document() -> None:
    facts = MachineFacts("box", "Ryzen 5", 12, 6, "cpu")
    document = dict(machine_document(MachineVars(_ROOTS, facts)))

    # Through YAML's safe writer and reader, which represent only plain types.
    assert yaml.safe_load(yaml.safe_dump(document)) == {
        "roots": {
            "raw": "//NComp/MGroup/raw",
            "processed": "/data/processed",
            "output": "C:/out",
            "archive": "//NComp/MGroup/archive",
        },
        "machine": {
            "host": "box",
            "cpu_model": "Ryzen 5",
            "cpu_logical_count": 12,
            "threads": 6,
            "device": "cpu",
        },
    }


@pytest.mark.parametrize("text", ["", "C:\\data\\raw"], ids=["empty", "backslashes"])
def test_a_root_is_spelled_with_forward_slashes(text: str) -> None:
    with pytest.raises(InvalidRootSpellingError) as raised:
        RootSpelling(text)
    assert raised.value.text == text


def test_a_stage_runs_on_at_least_one_thread() -> None:
    with pytest.raises(InvalidThreadCountError) as raised:
        MachineFacts("box", "Ryzen 5", 12, 0, "cpu")
    assert raised.value.threads == 0
