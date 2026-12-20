"""Tests for ``neuralls.shared.device``."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from neuralls.shared.device import FitDeviceUnavailable, fit_torch_device, track_resource_usage
from neuralls.shared.types import FitDeviceSetting
from tests.loaders_support import CPU


def test_track_resource_usage_reports_real_memory_on_cpu() -> None:
    """CPU memory is a real, non-None number, not silently skipped — an
    ``rusage`` delta, so it must be a non-negative int rather than `None`.
    """
    with track_resource_usage(torch.device("cpu")) as usage:
        _ = torch.zeros(1000, 1000)

    result = usage()
    assert result.wall_time_seconds >= 0
    assert isinstance(result.peak_memory_bytes, int)
    assert result.peak_memory_bytes >= 0


def test_track_resource_usage_reads_cuda_peak_when_available() -> None:
    """On CUDA, memory comes from the exact scoped `torch.cuda` peak-memory API."""
    with (
        patch("neuralls.shared.device.torch.cuda.synchronize") as sync,
        patch("neuralls.shared.device.torch.cuda.reset_peak_memory_stats") as reset_peak,
        patch(
            "neuralls.shared.device.torch.cuda.max_memory_allocated", return_value=12345
        ) as max_allocated,
    ):
        with track_resource_usage(torch.device("cuda")) as usage:
            pass
        result = usage()

    assert reset_peak.call_count == 1
    assert sync.call_count == 2
    max_allocated.assert_called_once()
    assert result.peak_memory_bytes == 12345
    assert result.wall_time_seconds >= 0


def test_workload_memory_observer_does_not_reset_operation_peak_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuralls.shared import device

    samples = iter((100, 130))
    monkeypatch.setattr(device, "_sample_peak_rss_kib", lambda: next(samples))

    observer = device.WorkloadMemoryObserver.start(torch.device("cpu"))
    observer.observe_operation(5_000)

    assert observer.finish() == 30 * 1024


@pytest.mark.parametrize(
    ("setting", "resolved"),
    [(FitDeviceSetting.AUTO, CPU), (FitDeviceSetting.CPU, CPU), (FitDeviceSetting.CUDA, None)],
)
def test_without_cuda_auto_fits_on_the_cpu_and_an_explicit_cuda_is_refused(
    monkeypatch: pytest.MonkeyPatch, setting: FitDeviceSetting, resolved: torch.device | None
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    if resolved is not None:
        assert fit_torch_device(setting) == resolved
        return
    with pytest.raises(FitDeviceUnavailable) as refused:
        fit_torch_device(setting)
    assert refused.value.requested is setting
