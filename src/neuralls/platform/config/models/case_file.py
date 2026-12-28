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


class AnalysisCaseExperimentError(ValueError):
    """A case that declares both an analysis and an experiment of its own.

    An analysis case only reads the reports of other experiments. Its analyses write under
    the case's report directory, which is the whole out of the report stage a case with
    systems has, so the two outs would overlap; and an assignment trains a model no stage of
    the case would use.

    Attributes:
        analyses: The case's analyses.
        tables: The case file's tables that declare the experiment, in file-schema order.
    """

    def __init__(self, analyses: tuple[AnalysisId, ...], tables: tuple[str, ...]) -> None:
        self.analyses = analyses
        self.tables = tables
        declared = ", ".join(f"[[{table}]]" for table in tables)
        super().__init__(
            f"a case with [[{ANALYSES_TABLE}]] ({', '.join(analyses)}) also declares {declared}. "
            "An analysis case only reads the reports of other experiments: move the "
            f"analyses to a case file of their own, or remove {declared}."
        )


class CaseFile(BaseModel):
    """A whole case config file.

    Attributes:
        case: Everything but ``[[analyses]]``: what the train, compare and report stages are
            narrowed from.
        analyses: Work over the reports of other experiments, from ``[[analyses]]``; a case
            that declares one declares no assignments and no systems of its own.
    """

    case: CaseConfig
    analyses: tuple[Analysis, ...] = ()

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _require_distinct_analyses_and_no_experiment(self) -> Self:
        """Reject a repeated analysis id, and analyses beside an experiment.

        Raises:
            RepeatedAnalysisIdError: The first id two analyses share.
            AnalysisCaseExperimentError: The case declares analyses and assignments,
                comparisons or comparison sweeps.
        """
        for analysis, count in Counter(entry.id for entry in self.analyses).items():
            if count > 1:
                raise RepeatedAnalysisIdError(analysis)
        experiment = (
            ("assignments", self.case.assignments),
            ("comparisons", self.case.comparisons),
            ("comparison_sweeps", self.case.comparison_sweeps),
        )
        declared = tuple(table for table, entries in experiment if entries)
        if self.analyses and declared:
            raise AnalysisCaseExperimentError(
                tuple(analysis.id for analysis in self.analyses), declared
            )
        return self
