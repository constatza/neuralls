"""A case config key part is exactly one path segment of its own."""

from __future__ import annotations

from neuralls.platform.config.case_path import CaseConfigKey

NOT_ONE_SEGMENT = ("", ".", "..", "a/b", "a\\b", " a", "a b", "a\tb")
"""Parts that are empty, relative, several segments or blurred by whitespace."""


def _accepted(case: str, config: str) -> bool:
    try:
        CaseConfigKey(case, config)
    except ValueError:
        return False
    return True


def test_a_key_part_that_is_not_one_named_segment_is_rejected() -> None:
    parts = [(part, "config") for part in NOT_ONE_SEGMENT] + [
        ("case", part) for part in NOT_ONE_SEGMENT
    ]

    assert [pair for pair in parts if _accepted(*pair)] == []
