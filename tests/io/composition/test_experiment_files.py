"""Cases on disk render into one ``dvc.yaml`` each, beside the data file they share."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.pipeline.checkout_render import load_case
from neuralls.composition.pipeline.code_closure import ModuleKind, SourceModule, SourceTree
from neuralls.composition.pipeline.loaded import LoadedCheckout
from neuralls.composition.pipeline.operations.contract import code_entries
from neuralls.composition.pipeline.operations.registry import KINDS
from neuralls.composition.pipeline.render import RenderedPipeline, render_pipeline
from neuralls.composition.pipeline.runtime_versions import RuntimeVersions
from neuralls.composition.pipeline.workspace import pipeline_files
from neuralls.domain.pipeline.path_budget import PathBudgetError
from neuralls.platform.config.context import SymbolicRoots
from tests.pipeline_support import (
    CACHED,
    LAUNCHER,
    MACHINE_DEP,
    RUNTIME_VERSIONS,
    UNCACHED,
    dataset_files,
    stage_tuple,
)

JACOBI_ON_EVAL: dict[str, object] = {
    "datasets": [{"path": "../../datasets/eval.toml"}],
    "comparison_baseline": {"preconditioners": [{"name": "jacobi", "type": "jacobi"}]},
    "comparisons": [{"matrix_dataset": "eval", "rhs_source": {"kind": "gaussian"}}],
}
DATA_ONLY: dict[str, object] = {"datasets": [{"path": "../../datasets/eval.toml"}]}
DATASET = {
    "id": "eval",
    "source": {"matrix_path": "${NEURALLS_RAW_DIR}/a.mtx"},
    "generation": {"strategy": [{"name": "neutral_ones", "samples": 1}]},
    "output": {"dataset_format": "hdf5"},
}

NET_CONFIGS: dict[str, dict[str, object]] = {
    "jobs/net.toml": {
        "run": {"type": "train", "training": "../profiles/training.toml"},
        "model": {"name": "ScaleEquivariantFFNN", "hidden_size": 2, "num_layers": 1},
        "data": {"name": "FlexibleDataset", "module": {"name": "ArrayDataModule"}},
    },
    "profiles/training.toml": {"training": {"trainer": {"max_epochs": 1}}},
}
TRAINED_ON_EVAL: dict[str, object] = {
    "jobs": [{"id": "net", "path": "../../jobs/net.toml", "architecture": "Tiny Net"}],
    "assignments": [{"id": "net-eval", "dataset": "eval", "job": "net"}],
}


@pytest.fixture
def render_cases(tmp_path: Path) -> Callable[..., RenderedPipeline]:
    """Write each case of ``cases`` (by ``<case>/<config>``) over dataset ``eval``; render them."""

    def render(
        cases: dict[str, dict[str, object]], rewrite_dataset: bool = True
    ) -> RenderedPipeline:
        roots = SymbolicRoots.for_checkout(tmp_path)
        configs = tmp_path / "configs"
        (configs / "datasets").mkdir(parents=True, exist_ok=True)
        if rewrite_dataset:
            (configs / "datasets" / "eval.toml").write_text(
                tomli_w.dumps(DATASET), encoding="utf-8"
            )
        loaded = []
        for key, case in cases.items():
            path = configs / "cases" / f"{key}.toml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(tomli_w.dumps(case), encoding="utf-8")
            loaded.append(load_case(path, roots))
        sources = SourceTree(
            "neuralls",
            {
                module: SourceModule(ModuleKind.MODULE, "")
                for kind in KINDS.values()
                for module in code_entries(kind)
            },
        )
        return render_pipeline(
            loaded, LoadedCheckout.of(loaded, (), roots), sources, RuntimeVersions(()), LAUNCHER
        )

    return render


def _experiment_file(config: str) -> list[tuple[object, ...]]:
    """The two stages of case ``toy/<config>``: Jacobi over ``eval`` and its report."""
    directory = f"pipeline/experiments/toy/{config}/units"
    result = f"results/toy/{config}/compare/jacobi"
    return [
        (
            "compare-jacobi",
            f"python -m neuralls stage {directory}/compare/jacobi.toml",
            (
                f"{directory}/compare/jacobi.toml",
                "pipeline/data/units/dataset/eval.toml",
                *dataset_files("eval"),
                "pipeline/code/compare.toml",
                RUNTIME_VERSIONS,
            ),
            (MACHINE_DEP,),
            ((CACHED, result),),
        ),
        (
            "report",
            f"python -m neuralls stage {directory}/report.toml",
            (
                f"{directory}/report.toml",
                "pipeline/data/units/dataset/eval.toml",
                result,
                *dataset_files("eval"),
                "pipeline/code/report.toml",
                RUNTIME_VERSIONS,
            ),
            (),
            ((CACHED, f"reports/toy/{config}"),),
        ),
    ]


def test_each_experiment_has_its_own_file_and_shares_the_data_file(
    render_cases: Callable[..., RenderedPipeline],
) -> None:
    """A dataset three cases name renders once; a case that runs nothing has no file. A timed
    stage reads the machine, and a report depends on its compare stages' outs."""
    rendered = render_cases(
        {"toy/two": JACOBI_ON_EVAL, "toy/one": JACOBI_ON_EVAL, "toy/data-only": DATA_ONLY}
    )

    unit = "pipeline/data/units/dataset/eval.toml"
    assert {
        file.path.render(): [stage_tuple(stage) for stage in file.graph.stages]
        for file in rendered.files
    } == {
        "pipeline/data/dvc.yaml": [
            (
                "dataset-eval",
                f"python -m neuralls stage {unit}",
                (unit, "${roots.raw}/a.mtx", "pipeline/code/dataset.toml", RUNTIME_VERSIONS),
                (),
                (
                    *((UNCACHED, path) for path in dataset_files("eval")),
                    (CACHED, "timings/datasets/eval.toml"),
                ),
            )
        ],
        "pipeline/experiments/toy/one/dvc.yaml": _experiment_file("one"),
        "pipeline/experiments/toy/two/dvc.yaml": _experiment_file("two"),
    }


def test_only_a_changed_value_in_a_config_changes_a_rendered_file(
    render_cases: Callable[..., RenderedPipeline], tmp_path: Path
) -> None:
    """A comment in a dataset, job or profile config reruns no stage; a value changes the units
    of what reads it and no ``dvc.yaml``."""
    configs = tmp_path / "configs"
    for name, table in NET_CONFIGS.items():
        (configs / name).parent.mkdir(parents=True, exist_ok=True)
        (configs / name).write_text(tomli_w.dumps(table), encoding="utf-8")
    cases = {"toy/one": {**JACOBI_ON_EVAL, **TRAINED_ON_EVAL}}
    before = pipeline_files(render_cases(cases))
    edited = [configs / "datasets" / "eval.toml", *(configs / name for name in NET_CONFIGS)]

    def changed() -> set[str]:
        after = pipeline_files(render_cases(cases, rewrite_dataset=False))
        return {path.render() for path in after if after[path] != before[path]}

    for path in edited:
        path.write_text(f"# why\n{path.read_text(encoding='utf-8')}", encoding="utf-8")
    assert changed() == set()

    profile = configs / "profiles" / "training.toml"
    profile.write_text(
        tomli_w.dumps({"training": {"trainer": {"max_epochs": 2}}}), encoding="utf-8"
    )
    assert changed() == {"pipeline/data/units/job/net.toml"}


def test_an_out_past_windows_path_limit_is_refused(
    render_cases: Callable[..., RenderedPipeline],
) -> None:
    config = "c" * 140
    longest = f"results/toy/{config}/compare/jacobi/planned_systems.parquet"

    with pytest.raises(PathBudgetError) as raised:
        render_cases({f"toy/{config}": JACOBI_ON_EVAL})

    assert raised.value.length == 45 + len(longest) + 27
