"""A case's compare units: one per method, each named by the method's result identifier.

`neuralls compare` runs them one after another and the pipeline renders one stage per unit,
so both see the same methods under the same names. The name of a method an assignment
generates is the slug of the method its job builds, which only loading that job tells.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from neuralls.composition.assignments.comparison_resolution import neural_specs_from_assignments
from neuralls.composition.pipeline.rules import require_checkpoint_free_methods
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import (
    AssignmentMethod,
    CompareMethod,
    PreconditionerMethod,
    compare_methods,
    narrow_to_method,
)
from neuralls.shared.types import PreconditionerName


@dataclass(frozen=True, slots=True)
class CompareUnit:
    """One compare method and the case narrowed to it.

    Attributes:
        name: The method's result identifier; it names the unit, its stage and its result
            directory.
        case: The case narrowed to the method (`narrow_to_method`).
    """

    name: PreconditionerName
    case: CaseConfig


class DuplicateMethodNameError(ValueError):
    """Two compare methods of a case with one result identifier.

    A method an assignment generates can be the very method a declared preconditioner
    names, or the one another assignment generates; the two would write one result
    directory.

    Attributes:
        name: The shared result identifier.
        methods: The methods sharing it, in case order.
    """

    def __init__(self, name: PreconditionerName, methods: tuple[CompareMethod, ...]) -> None:
        self.name = name
        self.methods = methods
        super().__init__(
            f"Compare methods {methods} are all the method '{name}'; keep one of them."
        )


def compare_method_name(
    case: CaseConfig, method: CompareMethod, config_dir: Path, settings: NeurallsSettings
) -> PreconditionerName:
    """The result identifier of ``method``: its declared name, or its generated method's.

    Raises:
        CheckpointMethodError: ``method`` is an assignment whose job is not a POD recipe.
    """
    match method:
        case PreconditionerMethod(name=name):
            return name
        case AssignmentMethod(assignment_id=assignment_id):
            entry = next(entry for entry in case.assignments if entry.id == assignment_id)
            (spec,) = neural_specs_from_assignments(
                (entry,), set(), cfg=case, config_dir=config_dir, settings=settings
            )
            return PreconditionerName(spec.name)
        case _ as unreachable:
            assert_never(unreachable)


def compare_units(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[CompareUnit, ...]:
    """Every compare unit of ``case``, in `compare_methods` order.

    Args:
        case: The case config.
        config_dir: Directory the case's registry paths resolve relative to.
        settings: Runtime settings, to load an assignment's job and dataset config.

    Raises:
        CheckpointMethodError: A method loads a trained checkpoint.
        DuplicateMethodNameError: Two methods share a result identifier.
    """
    require_checkpoint_free_methods(case, config_dir, settings)
    methods = compare_methods(case)
    by_name: defaultdict[PreconditionerName, list[CompareMethod]] = defaultdict(list)
    for method in methods:
        by_name[compare_method_name(case, method, config_dir, settings)].append(method)
    for name, named in by_name.items():
        if len(named) > 1:
            raise DuplicateMethodNameError(name, tuple(named))
    return tuple(
        CompareUnit(name, narrow_to_method(case, method)) for name, (method,) in by_name.items()
    )
