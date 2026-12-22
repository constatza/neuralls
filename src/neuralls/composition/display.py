"""Text the command line prints about results, rendered from their typed presentations.

Every label here is the plain text of the same presentation MLflow names its runs with, so a
line printed by a command and the run it refers to read alike. Nothing is built from an id.
"""

from __future__ import annotations

from neuralls.composition.generation.multi_generation import GenerationResult
from neuralls.platform.tracking.run_names import render_dataset_label


def generation_label(result: GenerationResult) -> str:
    """What a generated dataset is."""
    return render_dataset_label(result.dataset, result.notation)
