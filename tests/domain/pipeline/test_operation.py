"""A subject names one path segment, shortened past the limit without two names meeting."""

from __future__ import annotations

import pytest

from neuralls.domain.pipeline.operation import SUBJECT_LIMIT, SubjectNameError, subject_segment

_AT_LIMIT = "m" * SUBJECT_LIMIT


def test_only_a_name_past_the_limit_is_shortened_and_two_long_ones_stay_apart() -> None:
    long_names = (_AT_LIMIT + "a", _AT_LIMIT + "b")

    shortened = [subject_segment(name) for name in long_names]

    assert [subject_segment(name) for name in ("pod_r8.n-1", _AT_LIMIT)] == [
        "pod_r8.n-1",
        _AT_LIMIT,
    ]
    assert shortened == [f"{'m' * 85}-81c9cf5035", f"{'m' * 85}-a0775724d4"]


@pytest.mark.parametrize("name", ["", "..", "a/b", "a\\b", "a b", "a:b"])
def test_a_name_that_is_no_portable_segment_is_refused(name: str) -> None:
    with pytest.raises(SubjectNameError) as raised:
        subject_segment(name)

    assert raised.value.text == name
