"""Pydantic models for a case's ``[[analyses]]``: work over the reports of other experiments.

An analysis names each experiment it reads by its ``<case>/<config>`` key, the one spelling
every report path, stage name and tracking experiment is built from, so no analysis holds a
path into another experiment's outputs.
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    model_validator,
)

from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.models.id_generation import ID_PATTERN
from neuralls.shared.types import AnalysisId

EXPERIMENT_REF_SEPARATOR: Final = "/"
"""Between the case and the config of a written experiment reference."""

MIN_SCALING_POINTS: Final = 2
"""A series against size needs two sizes; one point has no slope."""


class ExperimentRefFormatError(ValueError):
    """An experiment reference that is not ``<case>/<config>``.

    Attributes:
        value: What was written.
    """

    def __init__(self, value: object) -> None:
        self.value = value
        super().__init__(f"an experiment is named '<case>/<config>', got {value!r}")


def _parse_experiment(value: object) -> CaseConfigKey:
    """``<case>/<config>`` parsed once into the key.

    The key refuses a part that holds a separator, so a reference with a third segment fails.
    """
    match value:
        case CaseConfigKey():
            return value
        case str():
            case, separator, config = value.partition(EXPERIMENT_REF_SEPARATOR)
            if not separator:
                raise ExperimentRefFormatError(value)
            return CaseConfigKey(case, config)
        case _:
            raise ExperimentRefFormatError(value)


ExperimentRef = Annotated[
    CaseConfigKey,
    PlainValidator(_parse_experiment),
    PlainSerializer(str, return_type=str),
]
"""Another experiment: written ``<case>/<config>``, read as its `CaseConfigKey`."""


class RepeatedScalingPointError(ValueError):
    """A scaling analysis names one experiment twice: the two points would be one size.

    Attributes:
        analysis: The analysis.
        experiment: The repeated experiment.
    """

    def __init__(self, analysis: AnalysisId, experiment: CaseConfigKey) -> None:
        self.analysis = analysis
        self.experiment = experiment
        super().__init__(f"scaling analysis '{analysis}' names experiment '{experiment}' twice")


class ScalingPoint(BaseModel):
    """One size of a scaling analysis: the experiment whose report holds that size's systems.

    Attributes:
        experiment: The experiment, by its ``<case>/<config>`` key.
    """

    experiment: ExperimentRef

    model_config = ConfigDict(extra="forbid", frozen=True)


class ScalingAnalysis(BaseModel):
    """Each method's iterations and times against the system size, over several experiments.

    Attributes:
        kind: The analysis kind.
        id: Names the analysis's stage and its output directory.
        points: The experiments, one per size, in the order written.
    """

    kind: Literal["scaling"]
    id: AnalysisId = Field(..., pattern=ID_PATTERN)
    points: tuple[ScalingPoint, ...] = Field(..., min_length=MIN_SCALING_POINTS)

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _require_distinct_points(self) -> Self:
        """Reject an experiment named by two points.

        Raises:
            RepeatedScalingPointError: The first such experiment.
        """
        counts = Counter(point.experiment for point in self.points)
        for experiment, count in counts.items():
            if count > 1:
                raise RepeatedScalingPointError(self.id, experiment)
        return self


type Analysis = ScalingAnalysis
"""One ``[[analyses]]`` entry; a second kind makes this a union discriminated on ``kind``."""
