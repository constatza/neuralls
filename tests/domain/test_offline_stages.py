"""`OfflineStages.combined` adds the stages that exist and never reads an unknown one as zero."""

from __future__ import annotations

from neuralls.domain.solver.models.cost import (
    FitFolds,
    FitJob,
    GenerationCost,
    InlineFit,
    Known,
    MeasuredFit,
    NoFit,
    NotApplicable,
    OfflineStages,
    StageCost,
    TrainShare,
    TrainShareOfGeneration,
    Unavailable,
)
from neuralls.shared.types import CostProvenance, FitDevice
from tests.measurement_support import NO_OFFLINE_COST

WHOLE = TrainShare(1.0, FitFolds.TRAIN)
GENERATED = Known(10.0, 400, CostProvenance.HISTORICAL)
GENERATION = TrainShareOfGeneration(GENERATED, WHOLE)
FIT = Known(90.0, 900, CostProvenance.HISTORICAL)


LIVE = Known(1.0, None, CostProvenance.MEASURED)


def test_combined_adds_the_stages_that_exist() -> None:
    """Seconds add, the largest recorded peak wins, and one historical stage makes it historical."""
    no_peak = Known(1.0, None, CostProvenance.HISTORICAL)
    combined = [
        OfflineStages(generation=GENERATION, fit=FIT),
        OfflineStages(TrainShareOfGeneration(no_peak, WHOLE), Known(2.0, 700, no_peak.provenance)),
        OfflineStages(TrainShareOfGeneration(LIVE, WHOLE), LIVE),
        OfflineStages(TrainShareOfGeneration(LIVE, WHOLE), FIT),
        OfflineStages(GENERATION, NotApplicable()),
        NO_OFFLINE_COST,
    ]
    assert [stages.combined() for stages in combined] == [
        Known(100.0, 900, CostProvenance.HISTORICAL),
        Known(3.0, 700, CostProvenance.HISTORICAL),
        Known(2.0, None, CostProvenance.MEASURED),
        Known(91.0, 900, CostProvenance.HISTORICAL),
        GENERATED,
        NotApplicable(),
    ]


def test_combined_is_unavailable_and_names_every_unavailable_stage() -> None:
    stages = [
        OfflineStages(GENERATION, Unavailable("no run id")),
        OfflineStages(Unavailable("no manifest"), NotApplicable()),
        OfflineStages(Unavailable("no manifest"), Unavailable("no run id")),
    ]
    assert [s.combined() for s in stages] == [
        Unavailable("fit: no run id"),
        Unavailable("generation: no manifest"),
        Unavailable("generation: no manifest; fit: no run id"),
    ]


UNAVAILABLE = Unavailable("not recorded")
MEASURED_FIT = MeasuredFit(Known(3.0, 100, CostProvenance.MEASURED), (3.0, 3.0, 3.0), FitDevice.CPU)


def test_the_fit_origin_is_read_from_the_fit_stage() -> None:
    cases: list[tuple[GenerationCost, StageCost | MeasuredFit]] = [
        (NotApplicable(), NotApplicable()),
        (UNAVAILABLE, MEASURED_FIT),
        (UNAVAILABLE, FIT),
        (NotApplicable(), UNAVAILABLE),
    ]
    assert [OfflineStages(generation=g, fit=f).fit_origin() for g, f in cases] == [
        NoFit(),
        InlineFit(),
        FitJob(),
        InlineFit(),
    ]
