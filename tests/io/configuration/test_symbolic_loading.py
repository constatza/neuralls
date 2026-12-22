"""A symbolic load names sentinel roots, never the machine's data roots or home."""

from __future__ import annotations

from collections.abc import Callable
from itertools import permutations
from pathlib import Path

import pytest

from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.loaders import load_symbolic_case_config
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


@pytest.fixture
def write_case(symbolic_repo: Path) -> Callable[[str], Path]:
    """Write `configs/cases/case.toml` with the given assignment checkpoint path."""

    def write(checkpoint: str) -> Path:
        path = symbolic_repo / "configs" / "cases" / "case.toml"
        path.write_text(_CASE.format(checkpoint=checkpoint), encoding="utf-8")
        return path

    return write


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
    write_case: Callable[[str], Path],
    symbolic_roots: SymbolicRoots,
    checkpoint: str,
    expected_checkpoint: Callable[[SymbolicRoots], Path],
) -> None:
    """Env, profile and home name other roots (`machine_roots`); the load reads none of them."""
    config = load_symbolic_case_config(write_case(checkpoint), symbolic_roots)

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
