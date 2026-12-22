"""Labelled random streams under one mixture seed must be deterministic and distinct."""

from __future__ import annotations

from neuralls.domain.generation.helpers import derive_seed, derive_strategy_seed

MIXTURE_SEED = 1234


def test_derive_seed_is_deterministic_for_one_label_path() -> None:
    assert derive_seed(MIXTURE_SEED, "binding", 3) == derive_seed(MIXTURE_SEED, "binding", 3)
    assert derive_strategy_seed(MIXTURE_SEED, "gaussian_forward") == derive_seed(
        MIXTURE_SEED, "gaussian_forward"
    )
    assert derive_strategy_seed(None, "gaussian_forward") is None


def test_distinct_label_paths_give_distinct_streams() -> None:
    """Ordinal, label, split kind, strategy, nesting and label order each change the stream."""
    paths: list[tuple[str | int, ...]] = [
        ("binding", 0),
        ("binding", 1),
        ("binding-split", 0),
        ("matrix-split",),
        ("gaussian_forward",),
        ("uniform_forward",),
        ("binding", 0, "gaussian_forward"),
        ("binding", 1, "gaussian_forward"),
        (1, "binding"),
    ]
    assert len({derive_seed(MIXTURE_SEED, *path) for path in paths}) == len(paths)
