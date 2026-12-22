"""`OfflineStages.combined` adds the stages that exist and never reads an unknown one as zero."""

from __future__ import annotations

import pytest

from neuralls.domain.solver.models.cost import (
    NO_OFFLINE_COST,
    FitFolds,
    FitJob,
    FitOrigin,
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

WHOLE = TrainShare(1.0, FitFolds.TRAIN)
GENERATED = Known(10.0, 400, CostProvenance.HISTORICAL)
GENERATION = TrainShareOfGeneration(GENERATED, WHOLE)
FIT = Known(90.0, 900, CostProvenance.HISTORICAL)


LIVE = Known(1.0, None, CostProvenance.MEASURED)


@pytest.mark.parametrize(
    ("stages", "expected"),
    [
        pytest.param(
            OfflineStages(generation=GENERATION, fit=FIT),
            Known(100.0, 900, CostProvenance.HISTORICAL),
            id="sums-seconds-and-takes-the-largest-peak",
        ),
        pytest.param(
            OfflineStages(
                generation=TrainShareOfGeneration(
                    Known(1.0, None, CostProvenance.HISTORICAL), WHOLE
                ),
                fit=Known(2.0, None, CostProvenance.HISTORICAL),
            ),
            Known(3.0, None, CostProvenance.HISTORICAL),
            id="peak-unknown-when-no-stage-recorded-one",
        ),
        pytest.param(
            OfflineStages(
                generation=TrainShareOfGeneration(
                    Known(1.0, 700, CostProvenance.HISTORICAL), WHOLE
                ),
                fit=Known(2.0, None, CostProvenance.HISTORICAL),
            ),
            Known(3.0, 700, CostProvenance.HISTORICAL),
            id="keeps-the-only-recorded-peak",
        ),
        pytest.param(
            OfflineStages(TrainShareOfGeneration(LIVE, WHOLE), LIVE),
            Known(2.0, None, CostProvenance.MEASURED),
            id="measured-when-every-stage-was-timed-live",
        ),
        pytest.param(
            OfflineStages(TrainShareOfGeneration(LIVE, WHOLE), FIT),
            Known(91.0, 900, CostProvenance.HISTORICAL),
            id="historical-when-one-stage-is-historical",
        ),
        pytest.param(
            OfflineStages(GENERATION, NotApplicable()), GENERATED, id="fit-not-applicable"
        ),
        pytest.param(OfflineStages(NotApplicable(), FIT), FIT, id="generation-not-applicable"),
        pytest.param(NO_OFFLINE_COST, NotApplicable(), id="no-stage-applies"),
    ],
)
def test_combined_adds_the_stages_that_exist(stages: OfflineStages, expected: StageCost) -> None:
    assert stages.combined() == expected


@pytest.mark.parametrize(
    ("stages", "reason"),
    [
        (OfflineStages(GENERATION, Unavailable("no run id")), "fit: no run id"),
        (OfflineStages(Unavailable("no manifest"), FIT), "generation: no manifest"),
        (OfflineStages(Unavailable("no manifest"), NotApplicable()), "generation: no manifest"),
        (OfflineStages(NotApplicable(), Unavailable("no run id")), "fit: no run id"),
        (
            OfflineStages(Unavailable("no manifest"), Unavailable("no run id")),
            "generation: no manifest; fit: no run id",
        ),
    ],
    ids=[
        "fit_unavailable",
        "generation_unavailable",
        "generation_unavailable_fit_not_applicable",
        "fit_unavailable_generation_not_applicable",
        "both_unavailable",
    ],
)
def test_combined_is_unavailable_and_names_every_unavailable_stage(
    stages: OfflineStages, reason: str
) -> None:
    assert stages.combined() == Unavailable(reason)


UNAVAILABLE = Unavailable("not recorded")
MEASURED_FIT = MeasuredFit(Known(3.0, 100, CostProvenance.MEASURED), (3.0, 3.0, 3.0), FitDevice.CPU)


@pytest.mark.parametrize(
    ("generation", "fit", "expected"),
    [
        (NotApplicable(), NotApplicable(), NoFit()),
        (GENERATION, MEASURED_FIT, InlineFit()),
        (UNAVAILABLE, MEASURED_FIT, InlineFit()),
        (GENERATION, FIT, FitJob()),
        (UNAVAILABLE, FIT, FitJob()),
        (GENERATION, UNAVAILABLE, InlineFit()),
        (NotApplicable(), UNAVAILABLE, InlineFit()),
    ],
)
def test_the_fit_origin_is_read_from_the_fit_stage(
    generation: GenerationCost, fit: StageCost | MeasuredFit, expected: FitOrigin
) -> None:
    assert OfflineStages(generation=generation, fit=fit).fit_origin() == expected
