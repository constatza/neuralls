"""Rendering a checkout on disk applies the checks that need every config file it holds."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline.checkout_render import render_checkout
from neuralls.composition.pipeline.distinct_methods import IndistinctExperimentMethodsError
from neuralls.composition.pipeline.render import OrphanConfigError
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from tests.toy_checkout_support import render_toy_checkout


def test_a_config_or_set_no_case_names_is_refused(tmp_path: Path) -> None:
    unused = tuple(
        RepoPath(PurePosixPath(f"configs/{kind}/unused.toml"))
        for kind in ("datasets", "jobs", "method_sets", "profiles", "rhs")
    )
    for path in unused:
        file = tmp_path / path.path
        file.parent.mkdir(parents=True)
        file.touch()

    with pytest.raises(OrphanConfigError) as raised:
        render_checkout(SymbolicRoots.for_checkout(tmp_path))

    assert raised.value.paths == unused


def _pod(dataset: str, **coarsening: object) -> dict[str, object]:
    fit = {"method": "pod", "rank": 2, "dataset_dir": f"${{NEURALLS_PROCESSED_DIR}}/{dataset}"}
    return {"type": "amg", "coarsening": {**fit, **coarsening}}


@pytest.fixture
def toy_configs() -> dict[str, dict[str, object]]:
    """A case comparing on dataset ``fit``, which its assignment ``net`` trains on."""
    return {
        **{
            f"datasets/{name}.toml": {
                "id": name,
                "source": {"matrix_path": "${NEURALLS_RAW_DIR}/a.mtx"},
                "generation": {"strategy": [{"name": "neutral_ones", "samples": 2}]},
            }
            for name in ("fit", "other")
        },
        "jobs/net.toml": {
            "run": {"type": "train"},
            "model": {"class": "ScaleEquivariantFFNN", "module_path": "dlkit.nn"},
            "data": {"class": "FlexibleDataset", "module": {"class": "ArrayDataModule"}},
            "training": {"trainer": {"max_epochs": 1}},
        },
        "cases/toy/default.toml": {
            "datasets": [{"path": f"../../datasets/{name}.toml"} for name in ("fit", "other")],
            "jobs": [{"id": "net", "path": "../../jobs/net.toml", "architecture": "Net"}],
            "assignments": [{"id": "net", "dataset": "fit", "job": "net"}],
            "comparisons": [
                {"id": "one", "matrix_dataset": "fit", "rhs_source": {"kind": "gaussian"}}
            ],
        },
    }


def _comparing(*methods: dict[str, object]) -> dict[str, object]:
    return {"comparison_baseline": {"preconditioners": list(methods)}}


@pytest.mark.parametrize(
    ("tables", "refused"),
    [
        pytest.param(
            _comparing(
                _pod("fit"),
                _pod("other", method="neural_pod", assignment="net", input_names=["x"]),
            ),
            (
                "amg_levels2_pre2_post2_smootheromegaauto_pod_rank2_n-1_data_fit",
                "amg_levels2_pre2_post2_smootheromegaauto_neuralpod_rank2_n-1_assignment_net",
            ),
            id="pod-and-neural-pod-of-one-rank-and-fit-dataset",
        ),
        pytest.param(
            {"assignments": [{"id": i, "dataset": "fit", "job": "net"} for i in ("net", "twin")]},
            ("neural_assignment_net", "neural_assignment_twin"),
            id="networks-of-one-architecture-and-fit-dataset",
        ),
        pytest.param(_comparing(_pod("fit"), _pod("other")), (), id="pods-of-two-fit-datasets"),
    ],
)
def test_methods_a_report_cannot_tell_apart_are_refused(
    toy_configs: dict[str, dict[str, object]],
    tmp_path: Path,
    tables: dict[str, object],
    refused: tuple[str, ...],
) -> None:
    """The render reads configs only, so labels over two fit datasets are the report's to compare."""
    toy_configs["cases/toy/default.toml"].update(tables)

    def indistinct() -> tuple[str, ...]:
        try:
            render_toy_checkout(tmp_path, toy_configs)
        except IndistinctExperimentMethodsError as error:
            assert error.key == CaseConfigKey("toy", "default")
            return error.methods
        return ()

    assert indistinct() == refused


def test_a_case_naming_sets_renders_what_the_same_case_written_out_renders(
    toy_configs: dict[str, dict[str, object]], tmp_path: Path
) -> None:
    """So a set is no stage's dep: no rendered file tells the two cases apart."""
    methods = [{"name": "jacobi", "type": "jacobi"}]
    recipe = {"rhs_source": {"kind": "gaussian"}, "seed": 3}
    case = toy_configs["cases/toy/default.toml"]
    written_out = {
        **case,
        "comparisons": [{"matrix_dataset": "fit", **recipe}],
        **_comparing(*methods),
    }
    naming_sets = {
        **case,
        "comparisons": [{"matrix_dataset": "fit", "rhs_set": "../../rhs/one.toml"}],
        "comparison_baseline": {"method_set": "../../method_sets/one.toml"},
    }
    sets = {
        "rhs/one.toml": {"recipes": [recipe]},
        "method_sets/one.toml": {"preconditioners": methods},
    }

    assert render_toy_checkout(
        tmp_path / "sets", {**toy_configs, **sets, "cases/toy/default.toml": naming_sets}
    ) == render_toy_checkout(
        tmp_path / "written-out", {**toy_configs, "cases/toy/default.toml": written_out}
    )
