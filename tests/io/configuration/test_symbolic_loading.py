"""A symbolic load names sentinel roots, never the machine's data roots or home."""

from __future__ import annotations

from collections.abc import Callable
from itertools import permutations
from pathlib import Path

import pytest

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import (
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
checkpoint_path = "{checkpoint}"

[[comparisons]]
matrix_dataset = "plain"
rhs_source = {{ kind = "raw_lhs", path = "${{NEURALLS_RAW_DIR}}/rhs.txt", row_kind = "standard", scale = 1.0 }}
"""


@pytest.mark.usefixtures("machine_roots")
@pytest.mark.parametrize(
    ("checkpoint", "expected_checkpoint"),
    [
        (
            "${NEURALLS_RAW_DIR}/a.ckpt",
            lambda roots: roots.sentinels[RootVariable.RAW_DIR] / "a.ckpt",
        ),
        (
            "${NEURALLS_PROCESSED_DIR}/a.ckpt",
            lambda roots: roots.sentinels[RootVariable.PROCESSED_DIR] / "a.ckpt",
        ),
        (
            "${NEURALLS_OUTPUT_DIR}/a.ckpt",
            lambda roots: roots.sentinels[RootVariable.OUTPUT_DIR] / "a.ckpt",
        ),
        ("~/a.ckpt", lambda roots: roots.home / "a.ckpt"),
        (
            "../checkpoints/a.ckpt",
            lambda roots: roots.repo_root / "configs" / "checkpoints" / "a.ckpt",
        ),
    ],
    ids=["raw-dir", "processed-dir", "output-dir", "home", "repo-relative"],
)
def test_a_symbolic_case_names_sentinel_roots_and_repository_paths(
    write_symbolic_case: Callable[[str], Path],
    symbolic_roots: SymbolicRoots,
    checkpoint: str,
    expected_checkpoint: Callable[[SymbolicRoots], Path],
) -> None:
    """Env, profile and home name other roots (`machine_roots`); the load reads none of them."""
    config = load_symbolic_case_config(
        write_symbolic_case(_CASE.format(checkpoint=checkpoint)), symbolic_roots
    )

    datasets = symbolic_roots.repo_root / "configs" / "datasets"
    assert (
        [entry.source for entry in config.datasets],
        [job.path for job in config.jobs],
        [assignment.checkpoint_path for assignment in config.assignments],
        [comparison.rhs_source for comparison in config.comparisons],
    ) == (
        [
            DatasetFile(datasets / "plain.toml"),
            SweepMember(datasets / "gaussian-cg.sweep.toml", 10),
        ],
        [symbolic_roots.repo_root / "configs" / "jobs" / "job.toml"],
        [expected_checkpoint(symbolic_roots)],
        [
            RawLhsSourceModel.model_validate(
                {
                    "path": symbolic_roots.sentinels[RootVariable.RAW_DIR] / "rhs.txt",
                    "row_kind": "standard",
                }
            )
        ],
    )


def test_sentinels_are_absolute_distinct_and_outside_the_repository(
    symbolic_roots: SymbolicRoots,
) -> None:
    sentinels = [*symbolic_roots.sentinels.values(), symbolic_roots.home]

    assert len(sentinels) == len(RootVariable) + 1
    assert all(path.is_absolute() for path in sentinels)
    assert not any(path.is_relative_to(symbolic_roots.repo_root) for path in sentinels)
    assert not any(a.is_relative_to(b) for a, b in permutations(sentinels, 2))


@pytest.mark.parametrize(
    "repo_root",
    [
        lambda anchor: Path("repo"),
        lambda anchor: Path(anchor),
        lambda anchor: Path(anchor) / "__neuralls_symbolic__" / "repo",
    ],
    ids=["relative", "filesystem-root", "inside-the-sentinels"],
)
def test_symbolic_roots_reject_a_repository_that_overlaps_them(
    tmp_path: Path, repo_root: Callable[[str], Path]
) -> None:
    with pytest.raises(ValueError):
        SymbolicRoots(repo_root(tmp_path.anchor))


@pytest.mark.parametrize(
    ("dataset_entry", "expected_path"),
    [
        (
            'path = "${NEURALLS_PROCESSED_DIR}/configs/plain.toml"',
            lambda roots, tmp_path: (
                roots.sentinels[RootVariable.PROCESSED_DIR] / "configs" / "plain.toml"
            ),
        ),
        (
            'sweep = "${NEURALLS_PROCESSED_DIR}/configs/plain.toml"\nvalue = 10',
            lambda roots, tmp_path: (
                roots.sentinels[RootVariable.PROCESSED_DIR] / "configs" / "plain.toml"
            ),
        ),
        ('path = "~/plain.toml"', lambda roots, tmp_path: roots.home / "plain.toml"),
        (
            'path = "../../../datasets/plain.toml"',
            lambda roots, tmp_path: tmp_path / "datasets" / "plain.toml",
        ),
    ],
    ids=["dataset-config-under-a-data-root", "sweep-spec-under-a-data-root", "home", "machine"],
)
def test_a_symbolic_load_rejects_a_config_outside_the_repository(
    write_symbolic_case: Callable[[str], Path],
    symbolic_roots: SymbolicRoots,
    tmp_path: Path,
    dataset_entry: str,
    expected_path: Callable[[SymbolicRoots, Path], Path],
) -> None:
    path = write_symbolic_case(f"[[datasets]]\n{dataset_entry}\n")

    with pytest.raises(ConfigOutsideRepositoryError) as error:
        load_symbolic_case_config(path, symbolic_roots)

    assert (error.value.path, error.value.repo_root) == (
        expected_path(symbolic_roots, tmp_path.resolve()),
        symbolic_roots.repo_root,
    )


def test_a_symbolic_load_rejects_a_case_outside_the_repository(
    symbolic_roots: SymbolicRoots, tmp_path: Path
) -> None:
    case = tmp_path / "case.toml"
    case.write_text("", encoding="utf-8")

    with pytest.raises(ConfigOutsideRepositoryError) as error:
        load_symbolic_case_config(case, symbolic_roots)

    assert error.value.path == case.resolve()


@pytest.mark.parametrize(
    "load",
    [
        lambda path, roots: load_symbolic_data_config(DatasetFile(path), roots),
        lambda path, roots: load_symbolic_data_config(SweepMember(path, 10), roots),
        load_symbolic_family_config,
    ],
    ids=["dataset-file", "sweep-member", "family"],
)
def test_a_symbolic_dataset_or_family_load_rejects_a_config_outside_the_repository(
    symbolic_roots: SymbolicRoots,
    tmp_path: Path,
    load: Callable[[Path, SymbolicRoots], object],
) -> None:
    config = tmp_path / "elsewhere.toml"
    config.write_text("", encoding="utf-8")

    with pytest.raises(ConfigOutsideRepositoryError) as error:
        load(config, symbolic_roots)

    assert error.value.path == config.resolve()
