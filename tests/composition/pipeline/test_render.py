"""Stages rendered from in-memory configs, and the render errors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.assignments.compare_inputs import CompareInputs
from neuralls.composition.assignments.compare_units import CompareUnit
from neuralls.composition.assignments.train_inputs import TrainInputs
from neuralls.composition.assignments.train_units import TrainUnit
from neuralls.composition.pipeline.family_slices import FamilySliceError, FamilySliceReason
from neuralls.composition.pipeline.loaded import (
    ConflictingDatasetConfigError,
    ConflictingJobConfigError,
    LoadedCase,
    LoadedCheckout,
    LoadedJob,
)
from neuralls.composition.pipeline.operations import compare as compare_operation
from neuralls.composition.pipeline.operations import report as report_operation
from neuralls.composition.pipeline.operations import scaling as scaling_operation
from neuralls.composition.pipeline.operations.compare import compare_plan
from neuralls.composition.pipeline.operations.dataset import FamilyNotRenderedError
from neuralls.composition.pipeline.operations.registry import KINDS
from neuralls.composition.pipeline.operations.scaling import UnknownExperimentRefError
from neuralls.composition.pipeline.operations.train import train_plan
from neuralls.composition.pipeline.render import (
    OrphanConfigError,
    RenderedPipeline,
    render_stage,
    require_no_orphan_configs,
)
from neuralls.domain.pipeline.operation import COMPARE, SCALING, TRAIN
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.models.data_models import DataConfigFile, StrategyConfig
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.registry import ResolvedAssignmentBinding
from neuralls.shared.types import AnalysisId, AssignmentId, DatasetId, PreconditionerName
from tests.pipeline_support import (
    CACHED,
    LAUNCHER,
    MACHINE_DEP,
    RUNTIME_VERSIONS,
    UNCACHED,
    dataset_files,
    stage_tuple,
)

type DatasetFactory = Callable[..., DataConfigFile]
type CaseFactory = Callable[..., LoadedCase]
type Render = Callable[..., RenderedPipeline]

_KEY = CaseConfigKey("toy", "default")


@pytest.mark.parametrize(
    ("cases", "error", "fields"),
    [
        pytest.param(
            lambda case, dataset, raw: (
                case("a/a", dataset("orphan", raw / "families" / "gone" / "held-out" / "*.npz")),
            ),
            FamilyNotRenderedError,
            {
                "stage": StageName("dataset-orphan"),
                "path": RootedPath(DataRoot.RAW, PurePosixPath("families/gone/held-out")),
            },
            id="glob-under-the-families-dir-with-no-family-config",
        ),
        pytest.param(
            lambda case, dataset, raw: (
                case("a/a", dataset("ds", raw / "a.mtx", seed=1)),
                case("b/b", dataset("ds", raw / "a.mtx", seed=2)),
            ),
            ConflictingDatasetConfigError,
            {
                "dataset_id": "ds",
                "first_case": RepoPath(PurePosixPath("configs/cases/a/a.toml")),
                "second_case": RepoPath(PurePosixPath("configs/cases/b/b.toml")),
            },
            id="one-id-two-configs",
        ),
        pytest.param(
            lambda case, dataset, raw: (
                case("a/a", jobs=(LoadedJob("pod", {"pod": {"rank": 1}}),)),
                case("b/b", jobs=(LoadedJob("pod", {"pod": {"rank": 2}}),)),
            ),
            ConflictingJobConfigError,
            {
                "job_id": "pod",
                "first_case": RepoPath(PurePosixPath("configs/cases/a/a.toml")),
                "second_case": RepoPath(PurePosixPath("configs/cases/b/b.toml")),
            },
            id="one-id-two-jobs",
        ),
    ],
)
def test_render_rejects(
    cases: Callable[[CaseFactory, DatasetFactory, Path], tuple[LoadedCase, ...]],
    error: type[Exception],
    fields: dict[str, object],
    render: Render,
    case: CaseFactory,
    dataset: DatasetFactory,
    raw: Path,
) -> None:
    with pytest.raises(error) as raised:
        render(*cases(case, dataset, raw))

    assert {name: getattr(raised.value, name) for name in fields} == fields


@pytest.mark.parametrize(
    ("samples", "first_n", "expected"),
    [
        (2, 1, (FamilySliceReason.SAMPLES_NOT_HELD_OUT_COUNT, 2)),
        (1, 2, (FamilySliceReason.FIRST_N_ABOVE_HELD_OUT_COUNT, 2)),
    ],
    ids=["samples-not-the-held-out-count", "first-n-above-the-held-out-count"],
)
def test_a_held_out_slice_disagreeing_with_its_family_is_a_render_error(
    render: Render,
    case: CaseFactory,
    dataset: DatasetFactory,
    raw: Path,
    samples: int,
    first_n: int,
    expected: tuple[FamilySliceReason, int],
) -> None:
    """Family ``fam`` holds out one member, so its held-out slice has one matrix."""
    held = dataset(
        "held",
        raw / "families" / "fam" / "held-out" / "*.npz",
        strategy=StrategyConfig(name="neutral_ones", samples=samples),
    )
    sweep = {
        "id_prefix": "sweep",
        "matrix_dataset": "held",
        "rhs_source": {"kind": "gaussian"},
        "selector": {"kind": "first_n", "n": first_n},
    }

    with pytest.raises(FamilySliceError) as raised:
        render(case("toy/default", held, tables={"comparison_sweeps": [sweep]}))

    error = raised.value
    assert (error.reason, error.declared, error.dataset, error.held_out) == (
        *expected,
        DatasetId("held"),
        1,
    )


@pytest.mark.parametrize(
    ("glob", "source", "samples", "read"),
    [
        ("held-out/*[1-9]*.npz", {}, 1, 1),
        ("*/*.npz", {}, 1, 3),
        ("*/*.npz", {"enumerate_by": "name", "exclude_indices": (0,)}, 2, 2),
        ("held-out/*.npz", {}, -1, 1),
        ("construction/*.npz", {}, 7, 0),
    ],
    ids=["narrower-glob", "both-roles", "numbered-by-name", "open-ended", "construction-only"],
)
def test_a_held_out_slice_counts_the_members_generation_would_read(
    render: Render,
    case: CaseFactory,
    dataset: DatasetFactory,
    raw: Path,
    glob: str,
    source: dict[str, object],
    samples: int,
    read: int,
) -> None:
    """Family ``fam`` writes two construction members and holds out one."""
    config = dataset(
        "held",
        raw / "families" / "fam" / glob,
        strategy=StrategyConfig(name="neutral_ones", samples=samples),
    )
    config = config.model_copy(update={"source": config.source.model_copy(update=source)})

    if read in (0, samples):
        render(case("toy/one", config))
        return
    with pytest.raises(FamilySliceError) as raised:
        render(case("toy/one", config))
    assert (raised.value.held_out, raised.value.declared) == (read, samples)


def test_a_config_no_case_names_is_a_render_error(case: CaseFactory) -> None:
    """A profile counts as named when the job merging it is: the case lists both."""
    job, profile, orphan = (
        RepoPath(PurePosixPath(path))
        for path in (
            "configs/jobs/net.toml",
            "configs/profiles/training/base.toml",
            "configs/profiles/training/unused.toml",
        )
    )

    with pytest.raises(OrphanConfigError) as raised:
        require_no_orphan_configs(
            (orphan, job, profile), (replace(case("toy/one"), configs=(job, profile)),)
        )

    assert raised.value.paths == (orphan,)


def test_a_case_that_only_trains_has_no_compare_and_no_report_stage(
    case: CaseFactory, dataset: DatasetFactory, roots: SymbolicRoots, raw: Path
) -> None:
    trains = case(
        "toy/default",
        dataset("fit", raw / "a.mtx"),
        tables={
            "jobs": [{"id": "net", "path": "../../jobs/net.toml"}],
            "assignments": [{"dataset": "fit", "job": "net"}],
        },
    )
    checkout = LoadedCheckout.of((trains,), (), roots)

    assert (
        compare_operation.plans(trains, checkout),
        report_operation.plans(trains, checkout),
    ) == ((), ())


@pytest.fixture
def sized_cases(case: CaseFactory, dataset: DatasetFactory, raw: Path) -> tuple[LoadedCase, ...]:
    """Two experiments that compare, one that only names a dataset, and a scaling case.

    The scaling case names the two that compare, and the one that has no report.
    """
    sweep = {
        "id_prefix": "g",
        "matrix_dataset": "eval",
        "rhs_source": {"kind": "gaussian"},
        "seed": 0,
        "selector": {"kind": "first_n", "n": 1},
    }
    compared = {"comparison_sweeps": [sweep]}
    points = [{"experiment": "ani/small"}, {"experiment": "ani/large"}]
    return (
        case("ani/small", dataset("eval", raw / "a.mtx"), tables=compared),
        case("ani/large", dataset("eval", raw / "a.mtx"), tables=compared),
        case("ani/idle", dataset("eval", raw / "a.mtx")),
        case(
            "ani/sizes",
            tables={
                "analyses": [
                    {"kind": "scaling", "id": "dofs", "points": points},
                    {
                        "kind": "scaling",
                        "id": "unreported",
                        "points": [*points, {"experiment": "ani/idle"}],
                    },
                ]
            },
        ),
    )


def test_a_scaling_stage_reads_two_files_of_each_points_report(
    sized_cases: tuple[LoadedCase, ...], roots: SymbolicRoots
) -> None:
    """Its deps lie inside the report directories, so DVC runs those reports first; it times
    nothing, so it has no machine dep."""
    scaling = sized_cases[-1]
    checkout = LoadedCheckout.of(sized_cases, (), roots)
    plan = scaling_operation.scaling_plan(scaling, scaling.file.analyses[0], checkout)
    unit = "pipeline/experiments/ani/sizes/units/scaling/dofs.toml"

    assert (
        stage_tuple(render_stage(KINDS[SCALING], plan, LAUNCHER).stage),
        plan.document,
    ) == (
        (
            "scaling-dofs",
            f"python -m neuralls stage {unit}",
            (
                unit,
                "reports/ani/small/methods.toml",
                "reports/ani/small/systems.parquet",
                "reports/ani/large/methods.toml",
                "reports/ani/large/systems.parquet",
                "pipeline/code/scaling.toml",
                RUNTIME_VERSIONS,
            ),
            (),
            ((CACHED, "reports/ani/sizes/scaling/dofs"),),
        ),
        {
            "operation": "scaling",
            "experiment": "ani/sizes",
            "subject": "dofs",
            "analyses": [
                {
                    "kind": "scaling",
                    "id": "dofs",
                    "points": [{"experiment": "ani/small"}, {"experiment": "ani/large"}],
                }
            ],
            "comparison_baseline": {"presentation": {"rendering": "mathtext", "symbols": {}}},
        },
    )


def test_an_analysis_of_an_experiment_without_a_report_is_a_render_error(
    sized_cases: tuple[LoadedCase, ...], roots: SymbolicRoots
) -> None:
    """``ani/idle`` compares nothing, so no stage writes the report the analysis would read."""
    checkout = LoadedCheckout.of(sized_cases, (), roots)

    with pytest.raises(UnknownExperimentRefError) as raised:
        scaling_operation.plans(sized_cases[-1], checkout)

    assert (
        raised.value.key,
        raised.value.analysis,
        raised.value.experiment,
        raised.value.reported,
    ) == (
        CaseConfigKey("ani", "sizes"),
        AnalysisId("unreported"),
        CaseConfigKey("ani", "idle"),
        (CaseConfigKey("ani", "large"), CaseConfigKey("ani", "small")),
    )


def test_a_neural_compare_stage_reads_the_checkpoint_and_record_its_train_stage_writes(
    case: CaseFactory,
    dataset: DatasetFactory,
    roots: SymbolicRoots,
    raw: Path,
    processed: Path,
    output: Path,
) -> None:
    """Both stages are timed, and the compare stage depends on both outs of the training, so DVC
    orders it after."""
    configs = roots.repo_root / "configs"
    config = case("toy/default", dataset("fit", raw / "a.mtx")).config
    train = train_plan(
        _KEY,
        TrainUnit(AssignmentId("net"), config),
        TrainInputs(
            binding=ResolvedAssignmentBinding(
                assignment_id="net",
                dataset_id="fit",
                job_id="job",
                data_source=DatasetFile(configs / "datasets" / "fit.toml"),
                job_config_path=configs / "jobs" / "net.toml",
            ),
            dataset_dir=processed / "fit",
        ),
        roots,
    )
    neural = compare_plan(
        _KEY,
        CompareUnit(PreconditionerName("neural_net"), config),
        CompareInputs(
            dataset_dirs=(),
            training_dataset_dirs=(processed / "fit",),
            member_dataset_dirs=(),
            trained_models=(
                output / "models" / "toy" / "default" / "net" / "model.ckpt",
                roots.repo_root / "fits" / "toy" / "default" / "net.toml",
            ),
            raw_vectors=(),
        ),
        roots,
    )
    units = "pipeline/experiments/toy/default/units"
    checkpoint = "${roots.output}/models/toy/default/net/model.ckpt"
    record = "fits/toy/default/net.toml"

    assert [
        stage_tuple(render_stage(KINDS[operation], plan, LAUNCHER).stage)
        for operation, plan in ((TRAIN, train), (COMPARE, neural))
    ] == [
        (
            "train-net",
            f"python -m neuralls stage {units}/train/net.toml",
            (
                f"{units}/train/net.toml",
                "pipeline/data/units/dataset/fit.toml",
                *dataset_files("fit"),
                "pipeline/code/train.toml",
                RUNTIME_VERSIONS,
            ),
            (MACHINE_DEP,),
            ((UNCACHED, checkpoint), (CACHED, record)),
        ),
        (
            "compare-neural-net",
            f"python -m neuralls stage {units}/compare/neural_net.toml",
            (
                f"{units}/compare/neural_net.toml",
                "pipeline/data/units/dataset/fit.toml",
                *dataset_files("fit")[1:],
                checkpoint,
                record,
                "pipeline/code/compare.toml",
                RUNTIME_VERSIONS,
            ),
            (MACHINE_DEP,),
            ((CACHED, "results/toy/default/compare/neural_net"),),
        ),
    ]
