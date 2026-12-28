"""Analysis units: a case file narrowed to what one ``[[analyses]]`` entry's stage reads.

Apart from `units.py`, whose narrowings every train, compare and report stage imports: an
analysis model imported there would be in those stages' code deps.
"""

from __future__ import annotations

from neuralls.platform.config.models.case_file import CaseFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.shared.types import AnalysisId


class UnknownAnalysisError(ValueError):
    """The analysis is none of the case's ``[[analyses]]``.

    Attributes:
        analysis: The analysis asked for.
        available: The case's analyses, in case order.
    """

    def __init__(self, analysis: AnalysisId, available: tuple[AnalysisId, ...]) -> None:
        self.analysis = analysis
        self.available = available
        super().__init__(f"{analysis!r} is no analysis of the case; its analyses are {available}")


def narrow_to_analysis(file: CaseFile, analysis: AnalysisId) -> CaseFile:
    """The unit of one analysis: the case file with only what that analysis reads.

    Kept: the analysis and the notation its figures render method names with. Everything else
    is at its default: an analysis reads other experiments' reports, never this case's
    datasets, jobs or methods, so editing those never reruns it.

    Raises:
        UnknownAnalysisError: ``analysis`` is none of ``file.analyses``.
    """
    analyses = tuple(entry for entry in file.analyses if entry.id == analysis)
    if not analyses:
        raise UnknownAnalysisError(analysis, tuple(entry.id for entry in file.analyses))
    return CaseFile(
        case=CaseConfig.model_validate({"presentation": file.case.presentation}, by_name=True),
        analyses=analyses,
    )
