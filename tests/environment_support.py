"""A fixed machine and environment for tests that build figure cards, result directories and reports."""

from __future__ import annotations

from datetime import UTC, datetime

from neuralls.platform.reporting.result_directory import MeasuredAt
from neuralls.shared.runtime_environment import (
    CleanRevision,
    MachineEnvironment,
    RuntimeEnvironment,
)

SESSION_MACHINE = MachineEnvironment(
    host="fixture-host",
    device_name="cpu",
    cpu_model="Fixture CPU 9000",
    cpu_logical_count=12,
    torch_threads=6,
    torch_version="2.99.0",
    torchalg_version="0.7.0",
    python_version="3.14.1",
    torchalg_revision="b" * 40,
)
"""Every fact reported, so a card round trip shows each one."""

SESSION_ENVIRONMENT = RuntimeEnvironment(SESSION_MACHINE, revision=CleanRevision("a" * 40))
"""The machine at a fixed neuralls revision."""

MEASURED_AT = MeasuredAt(datetime(2026, 12, 22, 14, 5, 9, 123456, tzinfo=UTC))
"""A fixed measurement start, with microseconds, so a round trip shows them kept."""
