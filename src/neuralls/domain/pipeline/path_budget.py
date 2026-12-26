"""Windows' path limit, checked for every out when the pipeline is rendered.

Python and DVC on Windows cannot open a path of 260 characters or more unless the machine has
long paths enabled. A stage would then fail only after its hours of work, on the machine that
runs it, so the render refuses the out instead.
"""

from __future__ import annotations

from typing import Final

from neuralls.domain.pipeline.stage import Out, StageName

PATH_LIMIT: Final = 260
"""Windows' ``MAX_PATH``: the first path length it refuses."""
CHECKOUT_PREFIX_LENGTH: Final = 45
r"""Length of ``C:\Users\cluster\constantinos\dl-experiments\``, the longest checkout prefix a
stage runs under. A data root is assumed no longer."""
DVC_TEMP_SUFFIX_LENGTH: Final = 27
"""Length of the ``.<22 characters>.tmp`` DVC appends to a file while it copies it."""


class PathBudgetError(ValueError):
    """An out whose longest file would not fit Windows' path limit.

    Attributes:
        stage: The stage writing it.
        out: The out, as rendered.
        length: The length of its longest path.
    """

    def __init__(self, stage: StageName, out: str, length: int) -> None:
        super().__init__(
            f"Stage {stage.value!r} writes '{out}', whose longest path takes {length} characters "
            f"on Windows, {PATH_LIMIT} or more; shorten the case, config or subject name."
        )
        self.stage = stage
        self.out = out
        self.length = length


def windows_path_length(out: Out, longest_file: str) -> int:
    """The length of the longest path DVC or the stage opens for ``out``.

    Args:
        out: The out. One under a data root counts without its ``${roots.<root>}`` reference.
        longest_file: The longest file name inside a directory out; empty for a file.
    """
    relative = out.relative_path().as_posix()
    inside = len(longest_file) + 1 if longest_file else 0
    return CHECKOUT_PREFIX_LENGTH + len(relative) + inside + DVC_TEMP_SUFFIX_LENGTH


def require_path_budget(stage: StageName, out: Out, longest_file: str) -> None:
    """Refuse an out that `windows_path_length` puts at the limit or above.

    Raises:
        PathBudgetError: It is.
    """
    length = windows_path_length(out, longest_file)
    if length >= PATH_LIMIT:
        raise PathBudgetError(stage, out.render(), length)
