"""The git checkout a config belongs to.

Small stage records (dataset generation timings, `platform/storage/generation_timing.py`) live in
the checkout's workspace rather than beside the data: DVC caches and pushes them from the machine
that ran the stage, and the desktop pulls them, while the heavy data never leaves its machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

GIT_MARKER: Final = ".git"
"""Marks a checkout root: a directory in a plain clone, a file in a linked worktree."""


@dataclass(frozen=True, slots=True)
class CheckoutRoot:
    """The root directory of the git checkout a stage runs from."""

    path: Path


class CheckoutNotFoundError(ValueError):
    """No ancestor of a config file is a git checkout root.

    Attributes:
        config_path: The config file whose ancestors hold no ``.git``.
    """

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        super().__init__(
            f"No git checkout holds '{config_path}': none of its ancestors contains "
            f"'{GIT_MARKER}'. Run neuralls on configs inside the repository checkout."
        )


def find_checkout_root(config_path: Path) -> CheckoutRoot:
    """The nearest ancestor of ``config_path`` that holds ``.git``.

    Raises:
        CheckoutNotFoundError: When no ancestor does.
    """
    absolute = config_path.resolve()
    for candidate in absolute.parents:
        if (candidate / GIT_MARKER).exists():
            return CheckoutRoot(candidate)
    raise CheckoutNotFoundError(absolute)
