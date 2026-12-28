"""What a whole case config file holds: the case its experiment stages read, and its analyses.

The analyses are kept apart from `CaseConfig` because no train, compare or report stage reads
them: a stage's code dep lists every module its work can import, so analysis models inside
`CaseConfig` would retrain every model and rerun every comparison for an edit to an analysis.
Only the loads of a whole case file and the analysis stages import this module.
"""

from __future__ import annotations

from collections import Counter
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, model_validator

from neuralls.platform.config.models.analyses import Analysis
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.shared.types import AnalysisId

ANALYSES_TABLE: Final = "analyses"
"""The case file's array of tables that holds its analyses; every other key is the case's."""


class RepeatedAnalysisIdError(ValueError):
    """Two analyses of a case share an id, which names an analysis's stage and directory.

    Attributes:
        analysis: The repeated id.
    """

    def __init__(self, analysis: AnalysisId) -> None:
        self.analysis = analysis
        super().__init__(f"the case declares several analyses with the id '{analysis}'")


class ScalingCaseComparesError(ValueError):
    """A case that declares both an analysis and systems of its own.

    An analysis writes under the case's report directory, which is the whole out of the report
    stage a case with systems has; the two outs would overlap.

    Attributes:
        analyses: The case's analyses.
    """

    def __init__(self, analyses: tuple[AnalysisId, ...]) -> None:
        self.analyses = analyses
        super().__init__(
            f"a case with analyses {analyses} declares no [[comparisons]] or "
            "[[comparison_sweeps]]: name the experiments it reads in the analysis instead."
        )


class CaseFile(BaseModel):
    """A whole case config file.

    Attributes:
        case: Everything but ``[[analyses]]``: what the train, compare and report stages are
            narrowed from.
        analyses: Work over the reports of other experiments, from ``[[analyses]]``; a case
            that declares one declares no systems of its own.
    """

    case: CaseConfig
    analyses: tuple[Analysis, ...] = ()

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _require_distinct_analyses_and_no_systems(self) -> Self:
        """Reject a repeated analysis id, and analyses beside systems.

        Raises:
            RepeatedAnalysisIdError: The first id two analyses share.
            ScalingCaseComparesError: The case declares analyses and systems.
        """
        for analysis, count in Counter(entry.id for entry in self.analyses).items():
            if count > 1:
                raise RepeatedAnalysisIdError(analysis)
        if self.analyses and (self.case.comparisons or self.case.comparison_sweeps):
            raise ScalingCaseComparesError(tuple(analysis.id for analysis in self.analyses))
        return self
