"""Refuse an experiment whose report could not tell two of its methods apart.

A report draws every method of a system under its label, and two methods with one label end it,
after every compare of the experiment ran. The render builds the same labels from the methods'
configs and refuses first. It reads no dataset, so it does not know the rows or the strategies a
fit dataset's label states: it compares only methods fitted on one dataset, whose labels state the
same ones. Methods of two datasets that turn out alike stay the report's to refuse.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.report_inputs import ReportedMethodInput
from neuralls.composition.comparison.method_data_origin import (
    Checkpoints,
    InlineFit,
    MethodDataSource,
    NoFitData,
)
from neuralls.composition.preconditioners.descriptions import describe_configured_preconditioner
from neuralls.domain.presentation.methods import (
    ConfiguredMethodPresentation,
    MethodPresentationCandidate,
    StandaloneMethodPresentation,
)
from neuralls.domain.presentation.planner import prepare_alone
from neuralls.domain.presentation.render import (
    IndistinguishableMethodsError,
    render_distinct_methods,
)
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.shared.scientific_description.policy import LEGEND_PROFILE, NotationPolicy
from neuralls.shared.types import PreconditionerName


class IndistinctExperimentMethodsError(ValueError):
    """Methods of one experiment that its report would draw under one label.

    Attributes:
        key: The case config.
        methods: The methods that share a label with another, in case order.
    """

    def __init__(self, key: CaseConfigKey, methods: tuple[PreconditionerName, ...]) -> None:
        self.key = key
        self.methods = methods
        super().__init__(
            f"Case '{key}' has methods its report cannot tell apart: "
            f"{', '.join(repr(str(method)) for method in methods)}. They render to one label and "
            "are fitted on the same data; change a parameter the label shows, or keep one of them."
        )


def _label_dataset(source: MethodDataSource) -> Path | None:
    """The dataset the report's label of a method states; None when it states none.

    A method of models trained on several datasets has no single one to state.
    """
    match source:
        case InlineFit() as fitted:
            return fitted.fit_dataset
        case Checkpoints(models=models):
            directories = {model.dataset_dir for model in models}
            return directories.pop() if len(directories) == 1 else None
        case NoFitData():
            return None
        case unreachable:
            assert_never(unreachable)


def _label(method: ReportedMethodInput) -> ConfiguredMethodPresentation:
    """What the report's label of ``method`` says, short of its dataset."""
    description = describe_configured_preconditioner(method.config)
    return prepare_alone(
        MethodPresentationCandidate(method.name, StandaloneMethodPresentation(description))
    ).compact


def require_distinct_methods(
    key: CaseConfigKey, methods: Sequence[ReportedMethodInput], notation: NotationPolicy
) -> None:
    """Refuse methods whose configs give one label over one fit dataset.

    Raises:
        IndistinctExperimentMethodsError: Two or more of ``methods`` do.
    """
    by_dataset: defaultdict[Path | None, dict[str, ConfiguredMethodPresentation]] = defaultdict(
        dict
    )
    for method in methods:
        by_dataset[_label_dataset(method.source)][str(method.name)] = _label(method)
    for labels in by_dataset.values():
        try:
            render_distinct_methods(labels, LEGEND_PROFILE, notation)
        except IndistinguishableMethodsError as error:
            raise IndistinctExperimentMethodsError(
                key, tuple(PreconditionerName(method) for method in error.method_ids)
            ) from error
