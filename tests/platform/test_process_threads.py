"""A stage refuses a thread count above the CPUs its process may run on."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from neuralls.platform import process_threads
from neuralls.platform.process_threads import InsufficientCpusError, apply_threads


@dataclass
class _Process:
    """A process that may run on ``allowed`` CPUs and records every affinity it is given."""

    allowed: list[int]
    pinned: list[list[int]] = field(default_factory=list)

    def cpu_affinity(self, cpus: list[int] | None = None) -> list[int] | None:
        if cpus is None:
            return self.allowed
        self.pinned.append(cpus)
        return None


def test_more_threads_than_allowed_cpus_is_refused_before_anything_is_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _Process(allowed=[3])
    monkeypatch.setattr(process_threads.sys, "platform", "linux")
    monkeypatch.setattr(process_threads.psutil, "Process", lambda: process)

    with pytest.raises(InsufficientCpusError) as raised:
        apply_threads(2)

    assert (raised.value.threads, raised.value.available, process.pinned) == (2, 1, [])
