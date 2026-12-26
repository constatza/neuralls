"""A symbolic load names sentinel roots, never the machine's data roots or home."""

from __future__ import annotations

from collections.abc import Callable
from itertools import permutations
from pathlib import Path

import pytest

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders.symbolic import (
    ConfigOutsideRepositoryError,
    load_symbolic_case_config,
    load_symbolic_data_config,
    load_symbolic_family_config,
)
from neuralls.platform.config.models.comparison import RawLhsSourceModel
from neuralls.platform.config.models.dataset_source import DatasetFile, SweepMember
from neuralls.platform.config.settings import RootVariable

_CASE = """\
[[datasets]]
path = "../datasets/plain.toml"

[[dataset_sweeps]]
label = "samples"
sweep = "../datasets/gaussian-cg.sweep.toml"
values = [10]

[[jobs]]
id = "job"
path = "../jobs/job.toml"

[[assignments]]
dataset = "plain"
job = "job"

[[comparisons]]
matrix_dataset = "plain"
rhs_source = {{ kind = "raw_lhs", path = "{rhs_path}", row_kind = "standard", scale = 1.0 }}
"""


@pytest.mark.usefixtures("machine_roots")
def test_a_symbolic_case_names_sentinel_roots_and_repository_paths(
    write_symbolic_case: Callable[[str], Path], symbolic_roots: SymbolicRoots
) -> None:
    """Env, profile and home name other roots (`machine_roots`); the load reads none of them."""
    expected_rhs_paths = {
        **{
            f"${{{variable.value}}}/rhs.txt": symbolic_roots.sentinels[variable] / "rhs.txt"
            for variable in RootVariable
        },
        "~/rhs.txt": symbolic_roots.home / "rhs.txt",
        "../systems/rhs.txt": symbolic_roots.repo_root / "configs" / "systems" / "rhs.txt",
    }
    configs = {
        rhs_path: load_symbolic_case_config(
            write_symbolic_case(_CASE.format(rhs_path=rhs_path)), symbolic_roots
        )
        for rhs_path in expected_rhs_paths
    }

    datasets = symbolic_roots.repo_root / "configs" / "datasets"
    config = configs["~/rhs.txt"]
    assert ([entry.source for entry in config.datasets], [job.path for job in config.jobs]) == (
        [
            DatasetFile(datasets / "plain.toml"),
            SweepMember(datasets / "gaussian-cg.sweep.toml", 10),
        ],
        [symbolic_roots.repo_root / "configs" / "jobs" / "job.toml"],
    )
    assert {
        rhs_path: [comparison.rhs_source for comparison in config.comparisons]
        for rhs_path, config in configs.items()
    } == {
        rhs_path: [RawLhsSourceModel.model_validate({"path": path, "row_kind": "standard"})]
        for rhs_path, path in expected_rhs_paths.items()
    }


def test_sentinels_are_absolute_distinct_and_outside_the_repository(
    symbolic_roots: SymbolicRoots, tmp_path: Path
) -> None:
    sentinels = [*symbolic_roots.sentinels.values(), symbolic_roots.home]
    anchor = Path(tmp_path.anchor)
    overlapping = [Path("repo"), anchor, anchor / "__neuralls_symbolic__" / "repo"]

    assert len(sentinels) == len(RootVariable) + 1
    assert all(path.is_absolute() for path in sentinels)
    assert not any(path.is_relative_to(symbolic_roots.repo_root) for path in sentinels)
    assert not any(a.is_relative_to(b) for a, b in permutations(sentinels, 2))
    for repo_root in overlapping:
        with pytest.raises(ValueError):
            SymbolicRoots(repo_root)


def _outside_path(load: Callable[[], object]) -> Path:
    with pytest.raises(ConfigOutsideRepositoryError) as error:
        load()
    return error.value.path


def test_a_symbolic_load_rejects_a_config_outside_the_repository(
    write_symbolic_case: Callable[[str], Path], symbolic_roots: SymbolicRoots, tmp_path: Path
) -> None:
    """A case, dataset, sweep or family config under a data root, home or the machine."""
    under_processed = (
        symbolic_roots.sentinels[RootVariable.PROCESSED_DIR] / "configs" / "plain.toml"
    )
    entries = {
        'path = "${NEURALLS_PROCESSED_DIR}/configs/plain.toml"': under_processed,
        'sweep = "${NEURALLS_PROCESSED_DIR}/configs/plain.toml"\nvalue = 10': under_processed,
        'path = "~/plain.toml"': symbolic_roots.home / "plain.toml",
        'path = "../../../datasets/plain.toml"': tmp_path.resolve() / "datasets" / "plain.toml",
    }
    elsewhere = tmp_path / "elsewhere.toml"
    elsewhere.write_text("", encoding="utf-8")
    loads: list[Callable[[], object]] = [
        lambda: load_symbolic_case_config(elsewhere, symbolic_roots),
        lambda: load_symbolic_data_config(DatasetFile(elsewhere), symbolic_roots),
        lambda: load_symbolic_data_config(SweepMember(elsewhere, 10), symbolic_roots),
        lambda: load_symbolic_family_config(elsewhere, symbolic_roots),
    ]

    assert {
        entry: _outside_path(
            lambda entry=entry: load_symbolic_case_config(
                write_symbolic_case(f"[[datasets]]\n{entry}\n"), symbolic_roots
            )
        )
        for entry in entries
    } == entries
    assert [_outside_path(load) for load in loads] == [elsewhere.resolve()] * len(loads)
