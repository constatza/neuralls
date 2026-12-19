"""``repeat_timed_outcome``: warm-up, repeats, reduction, and first-execution memory."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest
import torch
from loguru import logger
from pydantic import ValidationError

from neuralls.shared import device as device_module
from neuralls.shared.constants import MAX_TIMING_REPEATS
from neuralls.shared.device import (
    Agreed,
    Diverged,
    FailedTimedRuns,
    RepeatAgreement,
    ResourceUsage,
    SingleRun,
    TimedRuns,
    Unchecked,
    repeat_timed_outcome,
)
from neuralls.shared.timing import TimingRepeatPolicy, TimingStatistic

CPU = torch.device("cpu")


def timed_runs(*args: object, **kwargs: object) -> TimedRuns:
    """`repeat_timed_outcome` for regions that do not raise: the successful outcome."""
    outcome = repeat_timed_outcome(*args, **kwargs)  # type: ignore[arg-type]
    assert isinstance(outcome, TimedRuns)
    return outcome


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[float]], None]:
    """Install a fake ``perf_counter`` where execution ``i`` lasts ``durations[i]`` seconds.

    Replaces the module's ``time`` reference only, so pytest's own timing is untouched.
    """

    def install(durations: list[float]) -> None:
        ticks: Iterator[float] = itertools.chain.from_iterable(
            (index * 1000.0, index * 1000.0 + duration) for index, duration in enumerate(durations)
        )
        monkeypatch.setattr(
            device_module, "time", SimpleNamespace(perf_counter=lambda: next(ticks))
        )

    return install


def test_default_policy_discards_one_warmup_then_takes_the_median_of_three(
    clock: Callable[[list[float]], None],
) -> None:
    clock([50.0, 1.0, 3.0, 2.0])
    calls: list[int] = []

    timed = timed_runs(lambda: calls.append(1), TimingRepeatPolicy(), device=CPU)

    assert len(calls) == 4
    assert timed.samples_seconds == pytest.approx((1.0, 3.0, 2.0))
    assert timed.seconds == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("statistic", "expected"),
    [
        (TimingStatistic.MEDIAN, 2.0),
        (TimingStatistic.MEAN, 2.0),
        (TimingStatistic.MIN, 1.0),
    ],
)
def test_statistic_reduces_the_samples(
    clock: Callable[[list[float]], None], statistic: TimingStatistic, expected: float
) -> None:
    clock([1.0, 3.0, 2.0])

    timed = timed_runs(
        lambda: None, TimingRepeatPolicy(repeats=3, warmup=0, statistic=statistic), device=CPU
    )

    assert timed.seconds == pytest.approx(expected)


def test_value_is_the_first_timed_executions(clock: Callable[[list[float]], None]) -> None:
    clock([1.0, 1.0, 1.0])
    counter = itertools.count()

    timed = timed_runs(lambda: next(counter), TimingRepeatPolicy(repeats=2, warmup=1), device=CPU)

    assert timed.value == 1  # execution 0 was warm-up


@pytest.mark.parametrize("repeats", [2, 3], ids=["two-repeats", "three-repeats"])
def test_only_the_first_divergence_is_reported(
    clock: Callable[[list[float]], None], repeats: int
) -> None:
    clock([1.0] * repeats)
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    counter = itertools.count()
    try:
        timed = timed_runs(
            lambda: next(counter),
            TimingRepeatPolicy(repeats=repeats, warmup=0),
            device=CPU,
            fingerprint=lambda value: value,
        )
    finally:
        logger.remove(sink_id)

    assert len(messages) == 1
    assert timed.agreement == Diverged(first=0, other=1)


@pytest.mark.parametrize(
    ("repeats", "fingerprint", "agreement"),
    [
        pytest.param(2, lambda value: value, Agreed(), id="same-fingerprint-agrees"),
        pytest.param(1, lambda value: value, SingleRun(), id="single-run-has-nothing-to-compare"),
        pytest.param(2, None, Unchecked(), id="no-fingerprint-is-unchecked"),
        pytest.param(2, lambda value: None, Unchecked(), id="no-result-fingerprint-is-unchecked"),
    ],
)
def test_the_agreement_of_equal_repeats(
    clock: Callable[[list[float]], None],
    repeats: int,
    fingerprint: Callable[[int], int | None] | None,
    agreement: RepeatAgreement,
) -> None:
    clock([1.0] * repeats)

    timed = timed_runs(
        lambda: 7,
        TimingRepeatPolicy(repeats=repeats, warmup=0),
        device=CPU,
        fingerprint=fingerprint,
    )

    assert timed.agreement == agreement


def test_a_raising_region_is_a_failed_outcome(clock: Callable[[list[float]], None]) -> None:
    clock([1.0])

    def boom() -> int:
        raise RuntimeError("boom")

    outcome = repeat_timed_outcome(boom, TimingRepeatPolicy(repeats=1, warmup=0), device=CPU)

    assert isinstance(outcome, FailedTimedRuns)
    assert isinstance(outcome.error, RuntimeError)
    assert outcome.seconds == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("device", "expected"),
    [(CPU, 800), (torch.device("cuda"), 0)],
    ids=["process high-water mark", "scoped allocator peak"],
)
def test_the_event_peak_keeps_the_warmup_peak_only_without_a_scoped_peak(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, expected: int
) -> None:
    """A warm-up that raised the high-water mark leaves the first timed delta at 0."""
    peaks = iter((800, 0, 500))
    monkeypatch.setattr(
        device_module,
        "_measure_outcome",
        lambda run, device: (run(), ResourceUsage(1.0, next(peaks))),
    )

    timed = timed_runs(lambda: None, TimingRepeatPolicy(repeats=2, warmup=1), device=device)

    assert timed.peak_memory_bytes == expected


@pytest.mark.parametrize(
    "kwargs",
    [{"repeats": 0}, {"repeats": MAX_TIMING_REPEATS + 1}, {"warmup": -1}],
    ids=["no-repeats", "repeats-beyond-the-cap", "negative-warmup"],
)
def test_policy_rejects_out_of_range_fields(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        TimingRepeatPolicy(**kwargs)
