"""The rendered ``family-*``, ``dataset-*``, ``train-*``, ``compare-*`` and ``report-*`` stages of
in-memory configs, and the render errors."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.assignments.compare_inputs import CompareInputs
from neuralls.composition.assignments.compare_units import CompareUnit
from neuralls.composition.assignments.report_inputs import ReportedMethodInput, ReportInputs
from neuralls.composition.assignments.train_inputs import TrainInputs
from neuralls.composition.assignments.train_units import TrainUnit
from neuralls.composition.comparison.method_data_origin import NoFitData
from neuralls.composition.pipeline.render import (
    ConflictingDatasetConfigError,
    FamilyNotRenderedError,
    FamilySliceError,
    FamilySliceReason,
    LoadedCase,
    LoadedCompareUnit,
    LoadedComparison,
    LoadedReport,
    LoadedTrainUnit,
    NoComparison,
    OrphanConfigError,
    RenderedPipeline,
    require_no_orphan_configs,
)
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import (
    ParamsDep,
    StageName,
)
from neuralls.platform.config.context import ConfigContext, SymbolicRoots
from neuralls.platform.config.loaders import parse_case_config
from neuralls.platform.config.models.data_models import DataConfigFile, StrategyConfig
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.preconditioner import (
    PreconditionerType,
    StandardPreconditionerConfig,
)
from neuralls.platform.config.registry import ResolvedAssignmentBinding
from neuralls.platform.config.units import report_unit
from neuralls.shared.types import AssignmentId, DatasetId, PreconditionerName

type DatasetFactory = Callable[..., DataConfigFile]
type Render = Callable[..., RenderedPipeline]

_UNCACHED = "UncachedOut"
_CACHED = "CachedOut"
_RUNTIME_VERSIONS = "pipeline/runtime-versions.toml"


def _case(name: str, *datasets: DataConfigFile) -> LoadedCase:
    return LoadedCase(
        RepoPath(PurePosixPath(f"configs/cases/{name}.toml")), datasets, NoComparison(), (), ()
    )


def _stage_tuples(rendered: RenderedPipeline) -> list[tuple[object, ...]]:
    return [
        (
            stage.name.value,
            stage.command_line(),
            tuple(dep.path.render() for dep in stage.path_deps()),
            tuple((type(out).__name__, out.render()) for out in stage.outs),
        )
        for stage in rendered.graph.stages
    ]


def _dataset_outs(dataset_id: str) -> tuple[tuple[str, str], ...]:
    return (
        (_UNCACHED, f"${{roots.processed}}/{dataset_id}/dataset.h5"),
        (_UNCACHED, f"${{roots.processed}}/{dataset_id}/split.json"),
        (_UNCACHED, f"${{roots.processed}}/{dataset_id}/manifest.json"),
        (_CACHED, f"timings/datasets/{dataset_id}.toml"),
    )


_EXPECTED_STAGES = [
    (
        "family-fam",
        "python -m neuralls stage pipeline/units/family/fam.toml",
        (
            "pipeline/units/family/fam.toml",
            "pipeline/code/family.toml",
            _RUNTIME_VERSIONS,
        ),
        ((_UNCACHED, "${roots.raw}/families/fam"),),
    ),
    (
        "dataset-cg-fam",
        "python -m neuralls stage pipeline/units/dataset/cg-fam.toml",
        (
            "pipeline/units/dataset/cg-fam.toml",
            "${roots.raw}/families/fam",
            "pipeline/code/dataset.toml",
            _RUNTIME_VERSIONS,
        ),
        _dataset_outs("cg-fam"),
    ),
    (
        "dataset-raw-mtx",
        "python -m neuralls stage pipeline/units/dataset/raw_mtx.toml",
        (
            "pipeline/units/dataset/raw_mtx.toml",
            "${roots.raw}/matrices/a.mtx",
            "pipeline/code/dataset.toml",
            _RUNTIME_VERSIONS,
        ),
        _dataset_outs("raw_mtx"),
    ),
]
_EXPECTED_UNITS = {
    "pipeline/units/family/fam.toml",
    "pipeline/units/dataset/cg-fam.toml",
    "pipeline/units/dataset/raw_mtx.toml",
}


@pytest.mark.parametrize(
    "cases",
    [
        pytest.param(
            lambda glob, file: (_case("a", file, glob), _case("b", glob)),
            id="a-dataset-shared-by-two-cases-renders-once",
        ),
    ],
)
def test_render_links_a_family_glob_to_the_family_out(
    cases: Callable[[DataConfigFile, DataConfigFile], tuple[LoadedCase, ...]],
    render: Render,
    dataset: DatasetFactory,
    raw: Path,
) -> None:
    glob = dataset("cg-fam", raw / "families" / "fam" / "construction" / "*.npz")
    file = dataset("raw_mtx", raw / "matrices" / "a.mtx")

    rendered = render(*cases(glob, file))

    assert _stage_tuples(rendered) == _EXPECTED_STAGES
    assert {path.render() for path in rendered.units} == _EXPECTED_UNITS
    assert {path.render() for path in rendered.code} == {
        "pipeline/code/family.toml",
        "pipeline/code/dataset.toml",
        "pipeline/code/train.toml",
        "pipeline/code/compare.toml",
        "pipeline/code/report.toml",
    }


@pytest.mark.parametrize(
    ("cases", "error", "fields"),
    [
        pytest.param(
            lambda dataset, raw, processed: (
                _case("one", dataset("orphan", raw / "families" / "gone" / "held-out" / "*.npz")),
            ),
            FamilyNotRenderedError,
            {
                "stage": StageName("dataset-orphan"),
                "path": RootedPath(DataRoot.RAW, PurePosixPath("families/gone/held-out")),
            },
            id="glob-under-the-families-dir-with-no-family-config",
        ),
        pytest.param(
            lambda dataset, raw, processed: (
                _case("a", dataset("ds", raw / "a.mtx", seed=1)),
                _case("b", dataset("ds", raw / "a.mtx", seed=2)),
            ),
            ConflictingDatasetConfigError,
            {
                "dataset_id": "ds",
                "first_case": RepoPath(PurePosixPath("configs/cases/a.toml")),
                "second_case": RepoPath(PurePosixPath("configs/cases/b.toml")),
            },
            id="one-id-two-configs",
        ),
    ],
)
def test_render_rejects(
    cases: Callable[[DatasetFactory, Path, Path], tuple[LoadedCase, ...]],
    error: type[Exception],
    fields: dict[str, object],
    render: Render,
    dataset: DatasetFactory,
    raw: Path,
    processed: Path,
) -> None:
    with pytest.raises(error) as raised:
        render(*cases(dataset, raw, processed))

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
    dataset: DatasetFactory,
    roots: SymbolicRoots,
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
    unit = parse_case_config(
        {
            "comparison_baseline": {"preconditioners": [{"name": "jacobi", "type": "jacobi"}]},
            "datasets": [{"path": "../../datasets/held.toml"}],
            "comparison_sweeps": [
                {
                    "id_prefix": "sweep",
                    "matrix_dataset": "held",
                    "rhs_source": {"kind": "gaussian"},
                    "selector": {"kind": "first_n", "n": first_n},
                }
            ],
        },
        ConfigContext(
            config_path=roots.repo_root / "configs" / "cases" / "toy" / "default.toml",
            settings=roots.settings,
            home_dir=roots.home,
        ),
        lambda path: {"id": path.stem},
    )
    no_inputs = CompareInputs(
        configs=(),
        dataset_dirs=(),
        training_dataset_dirs=(),
        trained_models=(),
        raw_vectors=(),
    )
    comparison = LoadedComparison(
        compare=(LoadedCompareUnit(CompareUnit(PreconditionerName("jacobi"), unit), no_inputs),),
        report=LoadedReport(
            report_unit(unit),
            ReportInputs(configs=(), methods=(), dataset_dirs=(), fit_timings={}, fit_records=()),
        ),
    )
    case = LoadedCase(
        RepoPath(PurePosixPath("configs/cases/toy/default.toml")), (held,), comparison, (), ()
    )

    with pytest.raises(FamilySliceError) as raised:
        render(case)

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
        render(_case("one", config))
        return
    with pytest.raises(FamilySliceError) as raised:
        render(_case("one", config))
    assert (raised.value.held_out, raised.value.declared) == (read, samples)


def test_a_config_no_case_names_is_a_render_error() -> None:
    """A profile counts as named when the job merging it is: the case lists both."""
    job, profile, orphan = (
        RepoPath(PurePosixPath(path))
        for path in (
            "configs/jobs/net.toml",
            "configs/profiles/training/base.toml",
            "configs/profiles/training/unused.toml",
        )
    )
    case = LoadedCase(
        RepoPath(PurePosixPath("configs/cases/one.toml")), (), NoComparison(), (), (job, profile)
    )

    with pytest.raises(OrphanConfigError) as raised:
        require_no_orphan_configs((orphan, job, profile), (case,))

    assert raised.value.paths == (orphan,)


_COMPARE_CASE = {
    "comparison_baseline": {"preconditioners": [{"name": "jacobi", "type": "jacobi"}]},
    "datasets": [{"path": "../../datasets/eval.toml"}],
    "comparisons": [{"matrix_dataset": "eval", "rhs_source": {"kind": "gaussian"}}],
}
_COMPARE_UNIT = "pipeline/units/compare/toy/default/jacobi.toml"
_REPORT_UNIT = "pipeline/units/report/toy/default.toml"


@pytest.fixture
def comparison(roots: SymbolicRoots, processed: Path, raw: Path) -> LoadedComparison:
    """The comparison of case ``toy/default``: one method, Jacobi, its report, and the inputs
    each stage reads, the dataset ``fit`` among them, whose generation the report charges."""
    config_path = roots.repo_root / "configs" / "cases" / "toy" / "default.toml"
    unit = parse_case_config(
        copy.deepcopy(_COMPARE_CASE),
        ConfigContext(config_path=config_path, settings=roots.settings, home_dir=roots.home),
        lambda path: {"id": path.stem},
    )
    eval_config = roots.repo_root / "configs" / "datasets" / "eval.toml"
    compare_inputs = CompareInputs(
        configs=(eval_config,),
        dataset_dirs=(processed / "eval",),
        training_dataset_dirs=(processed / "fit",),
        trained_models=(),
        raw_vectors=(raw / "rhs.txt",),
    )
    report_inputs = ReportInputs(
        configs=(eval_config,),
        methods=(
            ReportedMethodInput(
                StandardPreconditionerConfig(type=PreconditionerType.JACOBI),
                NoFitData(),
                roots.repo_root / "results" / "toy" / "default" / "jacobi",
            ),
        ),
        dataset_dirs=(processed / "eval", processed / "fit"),
        fit_timings={processed / "fit": roots.repo_root / "timings" / "datasets" / "fit.toml"},
        fit_records=(),
    )
    return LoadedComparison(
        compare=(
            LoadedCompareUnit(CompareUnit(PreconditionerName("jacobi"), unit), compare_inputs),
        ),
        report=LoadedReport(report_unit(unit), report_inputs),
    )


@pytest.fixture
def compare_case(comparison: LoadedComparison, raw: Path, dataset: DatasetFactory) -> LoadedCase:
    """Case ``toy/default`` with `comparison`, over the dataset ``fit``."""
    return LoadedCase(
        RepoPath(PurePosixPath("configs/cases/toy/default.toml")),
        (dataset("fit", raw / "a.mtx"),),
        comparison,
        (),
        (),
    )


def test_a_compare_stage_reads_its_inputs_and_the_machine_and_caches_its_result_dir(
    render: Render, compare_case: LoadedCase
) -> None:
    rendered = render(compare_case)
    [_, _, stage, _] = rendered.graph.stages

    assert _stage_tuples(rendered)[2] == (
        "compare-toy-default-jacobi",
        f"python -m neuralls stage {_COMPARE_UNIT}",
        (
            _COMPARE_UNIT,
            "configs/datasets/eval.toml",
            "${roots.processed}/eval/dataset.h5",
            "${roots.processed}/eval/split.json",
            "${roots.processed}/eval/manifest.json",
            "${roots.processed}/fit/split.json",
            "${roots.processed}/fit/manifest.json",
            "${roots.raw}/rhs.txt",
            "pipeline/code/compare.toml",
            _RUNTIME_VERSIONS,
        ),
        ((_CACHED, "results/toy/default/jacobi"),),
    )
    assert [dep for dep in stage.deps if isinstance(dep, ParamsDep)] == [
        ParamsDep(RepoPath(PurePosixPath("pipeline/machine.yaml")), ("machine",))
    ]
    assert RepoPath(PurePosixPath(_COMPARE_UNIT)) in rendered.units


def test_a_report_stage_reads_the_results_datasets_and_timings_but_not_the_machine(
    render: Render, compare_case: LoadedCase
) -> None:
    """Its deps hold each compare stage's out, so DVC orders the report after them; it times
    nothing, so another machine does not rerun it."""
    rendered = render(compare_case)
    [_, _, _, stage] = rendered.graph.stages

    assert _stage_tuples(rendered)[3] == (
        "report-toy-default",
        f"python -m neuralls stage {_REPORT_UNIT}",
        (
            _REPORT_UNIT,
            "configs/datasets/eval.toml",
            "results/toy/default/jacobi",
            "${roots.processed}/eval/dataset.h5",
            "${roots.processed}/eval/split.json",
            "${roots.processed}/eval/manifest.json",
            "${roots.processed}/fit/dataset.h5",
            "${roots.processed}/fit/split.json",
            "${roots.processed}/fit/manifest.json",
            "timings/datasets/fit.toml",
            "pipeline/code/report.toml",
            _RUNTIME_VERSIONS,
        ),
        ((_CACHED, "reports/toy/default"),),
    )
    assert [dep for dep in stage.deps if isinstance(dep, ParamsDep)] == []
    assert RepoPath(PurePosixPath(_REPORT_UNIT)) in rendered.units


_TRAIN_UNIT = "pipeline/units/train/toy/default/net.toml"
_NEURAL_UNIT = "pipeline/units/compare/toy/default/neural_assignment_net.toml"
_CHECKPOINT = "${roots.output}/models/toy/default/net/model.ckpt"
_FIT_RECORD = "fits/toy/default/net.toml"


@pytest.fixture
def trained_case(
    compare_case: LoadedCase,
    comparison: LoadedComparison,
    roots: SymbolicRoots,
    processed: Path,
    output: Path,
) -> LoadedCase:
    """``compare_case`` whose assignment ``net`` trains on ``fit`` and one method loads it."""
    [jacobi] = comparison.compare
    configs = roots.repo_root / "configs"
    train = LoadedTrainUnit(
        TrainUnit(AssignmentId("net"), jacobi.unit.case),
        TrainInputs(
            binding=ResolvedAssignmentBinding(
                assignment_id="net",
                dataset_id="fit",
                job_id="job",
                data_source=DatasetFile(configs / "datasets" / "fit.toml"),
                job_config_path=configs / "jobs" / "net.toml",
            ),
            profiles=(),
            tracking_config=configs / "tracking.toml",
            dataset_dir=processed / "fit",
        ),
    )
    neural = LoadedCompareUnit(
        CompareUnit(PreconditionerName("neural_assignment_net"), jacobi.unit.case),
        CompareInputs(
            configs=(configs / "jobs" / "net.toml",),
            dataset_dirs=(),
            training_dataset_dirs=(processed / "fit",),
            trained_models=(
                output / "models" / "toy" / "default" / "net" / "model.ckpt",
                roots.repo_root / "fits" / "toy" / "default" / "net.toml",
            ),
            raw_vectors=(),
        ),
    )
    return replace(
        compare_case,
        comparison=replace(comparison, compare=(jacobi, neural)),
        train=(train,),
    )


def test_a_neural_compare_stage_reads_the_checkpoint_and_record_its_train_stage_writes(
    render: Render, trained_case: LoadedCase
) -> None:
    """The train stage reads the machine (its record keeps a wall time) and writes both files;
    the compare stage of the method that loads the model depends on both, so DVC orders it after
    the training."""
    rendered = render(trained_case)
    stages = {stage[0]: stage for stage in _stage_tuples(rendered)}

    assert stages["train-toy-default-net"] == (
        "train-toy-default-net",
        f"python -m neuralls stage {_TRAIN_UNIT}",
        (
            _TRAIN_UNIT,
            "configs/jobs/net.toml",
            "configs/datasets/fit.toml",
            "configs/tracking.toml",
            "${roots.processed}/fit/dataset.h5",
            "${roots.processed}/fit/split.json",
            "${roots.processed}/fit/manifest.json",
            "pipeline/code/train.toml",
            _RUNTIME_VERSIONS,
        ),
        ((_UNCACHED, _CHECKPOINT), (_CACHED, _FIT_RECORD)),
    )
    assert stages["compare-toy-default-neural-assignment-net"][2] == (
        _NEURAL_UNIT,
        "configs/jobs/net.toml",
        "${roots.processed}/fit/split.json",
        "${roots.processed}/fit/manifest.json",
        _CHECKPOINT,
        _FIT_RECORD,
        "pipeline/code/compare.toml",
        _RUNTIME_VERSIONS,
    )
    [train] = (stage for stage in rendered.graph.stages if stage.name.value.startswith("train"))
    assert [dep for dep in train.deps if isinstance(dep, ParamsDep)] == [
        ParamsDep(RepoPath(PurePosixPath("pipeline/machine.yaml")), ("machine",))
    ]
    assert RepoPath(PurePosixPath(_TRAIN_UNIT)) in rendered.units
