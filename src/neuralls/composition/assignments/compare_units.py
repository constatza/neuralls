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
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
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


class NoComparisonsError(ValueError):
    """A case or compare unit that plans no system."""

    def __init__(self) -> None:
        super().__init__(
            "Case config must define at least one [[comparisons]] or [[comparison_sweeps]] entry."
        )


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


@dataclass(frozen=True, slots=True)
class CaseMethodSpec:
    """One compare method of a case with the configuration it solves with.

    Attributes:
        method: The method as the case declares it.
        config: Its preconditioner configuration: the declared entry, or the one its
            assignment's job builds.
    """

    method: CompareMethod
    config: PreconditionerConfig

    @property
    def name(self) -> PreconditionerName:
        """The method's result identifier."""
        return PreconditionerName(self.config.name)


def case_method_specs(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[CaseMethodSpec, ...]:
    """Every compare method of ``case`` with its configuration, in `compare_methods` order.

    Each declared preconditioner entry counts on its own, so two entries of one name are
    refused here rather than merged.

    Args:
        case: The case config, or a unit narrowed from it.
        config_dir: Directory the case's registry paths resolve relative to.
        settings: Runtime settings, to load an assignment's job and dataset config.

    Raises:
        TypeError: An assignment's job is an inference job.
        DuplicateMethodNameError: Two methods share a result identifier.
    """
    specs = [
        CaseMethodSpec(PreconditionerMethod(PreconditionerName(spec.name)), spec)
        for spec in case.compare.preconditioners
    ]
    for method in compare_methods(case):
        match method:
            case PreconditionerMethod():
                pass
            case AssignmentMethod(assignment_id=assignment_id):
                entry = next(entry for entry in case.assignments if entry.id == assignment_id)
                (generated,) = neural_specs_from_assignments(
                    (entry,), set(), cfg=case, config_dir=config_dir, settings=settings
                )
                specs.append(CaseMethodSpec(method, generated))
            case _ as unreachable:
                assert_never(unreachable)
    by_name: defaultdict[PreconditionerName, list[CompareMethod]] = defaultdict(list)
    for spec in specs:
        by_name[spec.name].append(spec.method)
    for name, named in by_name.items():
        if len(named) > 1:
            raise DuplicateMethodNameError(name, tuple(named))
    return tuple(specs)


def compare_units(
    case: CaseConfig, config_dir: Path, settings: NeurallsSettings
) -> tuple[CompareUnit, ...]:
    """Every compare unit of ``case``, in `compare_methods` order.

    Args:
        case: The case config.
        config_dir: Directory the case's registry paths resolve relative to.
        settings: Runtime settings, to load an assignment's job and dataset config.

    Raises:
        TypeError: An assignment's job is an inference job.
        DuplicateMethodNameError: Two methods share a result identifier.
    """
    return tuple(
        CompareUnit(spec.name, narrow_to_method(case, spec.method))
        for spec in case_method_specs(case, config_dir, settings)
    )
