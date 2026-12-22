"""A stage's profile roots against the machine vars file: an unset root, a differing root."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.pipeline.machine import (
    MachineRootsMismatchError,
    UnsetRootError,
    require_matching_roots,
)
from neuralls.domain.pipeline.machine import (
    MachineFacts,
    MachineRoots,
    MachineVars,
    RootMismatch,
    RootSpelling,
)
from neuralls.domain.pipeline.paths import DataRoot
from neuralls.platform.config.settings import NeurallsSettings, RootVariable

_MACHINE = MachineVars(
    MachineRoots(
        raw=RootSpelling("data/raw"),
        processed=RootSpelling("data/processed"),
        output=RootSpelling("data/output"),
        archive=RootSpelling("data/archive"),
    ),
    MachineFacts("box", "Ryzen 5", 12, 6, "cpu"),
)


def _settings(raw: str | None, processed: str) -> NeurallsSettings:
    return NeurallsSettings(
        raw_dir=None if raw is None else Path(raw),
        processed_dir=Path(processed),
        output_dir=Path("data/output"),
        archive_dir=Path("data/archive"),
    )


def test_matching_roots_pass() -> None:
    require_matching_roots(_settings("data/raw", "data/processed"), _MACHINE)


@pytest.mark.parametrize(
    ("settings", "error", "fields"),
    [
        pytest.param(
            _settings(None, "data/processed"),
            UnsetRootError,
            {"variable": RootVariable.RAW_DIR},
            id="unset-raw-root",
        ),
        pytest.param(
            _settings("data/raw", "elsewhere/processed"),
            MachineRootsMismatchError,
            {
                "mismatches": (
                    RootMismatch(
                        DataRoot.PROCESSED,
                        RootSpelling("elsewhere/processed"),
                        RootSpelling("data/processed"),
                    ),
                )
            },
            id="processed-root-differs",
        ),
    ],
)
def test_a_stage_refuses_roots_the_machine_file_does_not_name(
    settings: NeurallsSettings, error: type[ValueError], fields: dict[str, object]
) -> None:
    with pytest.raises(error) as raised:
        require_matching_roots(settings, _MACHINE)
    assert {name: getattr(raised.value, name) for name in fields} == fields
