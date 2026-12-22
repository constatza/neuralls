"""A dataset stage depends on the files its generation reads, each glob as its literal root."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.composition.pipeline.inputs import DatasetInputs, dataset_inputs
from neuralls.composition.pipeline.rules import NonHdf5DatasetError, require_hdf5
from neuralls.domain.generation.sample_ids import FilePath, GlobPath
from neuralls.platform.config.models.data_models import (
    DataConfigFile,
    GenerationConfig,
    OutputConfig,
    SourceConfig,
    StrategyConfig,
)


def _config(
    source: SourceConfig,
    strategies: tuple[StrategyConfig, ...] = (StrategyConfig(name="neutral_ones", samples=1),),
    rhs_archive_glob: str | None = None,
) -> DataConfigFile:
    """An in-memory dataset config; its paths are only classified, never opened."""
    return DataConfigFile(
        id="ds",
        source=source,
        generation=GenerationConfig(strategy=list(strategies), rhs_archive_glob=rhs_archive_glob),
    )


@pytest.mark.parametrize(
    ("config", "expected", "expected_paths"),
    [
        pytest.param(
            _config(SourceConfig(matrix_path="raw/families/fam/held-out/*.npz")),
            DatasetInputs(
                matrices=GlobPath("raw/families/fam/held-out/*.npz"),
                parameters=(),
                solutions=None,
                rhs=None,
                rhs_archive=None,
                solution_archive=None,
            ),
            (Path("raw/families/fam/held-out"),),
            id="glob-under-a-family-dir",
        ),
        pytest.param(
            _config(
                SourceConfig(
                    matrix_path="raw/a.mtx",
                    parameters_paths=("raw/params/*/theta.txt",),
                    solution_path="raw/x.npy",
                    rhs_path="raw/b.txt",
                )
            ),
            DatasetInputs(
                matrices=FilePath(Path("raw/a.mtx")),
                parameters=(GlobPath("raw/params/*/theta.txt"),),
                solutions=FilePath(Path("raw/x.npy")),
                rhs=FilePath(Path("raw/b.txt")),
                rhs_archive=None,
                solution_archive=None,
            ),
            (Path("raw/a.mtx"), Path("raw/params"), Path("raw/x.npy"), Path("raw/b.txt")),
            id="raw-source-files",
        ),
        pytest.param(
            _config(
                SourceConfig(
                    matrix_path="raw/a.mtx",
                    rhs_path="raw/b.txt",
                    solutions_path="raw/solutions/*.txt",
                ),
                strategies=(
                    StrategyConfig(name="rhs_archive", samples=2),
                    StrategyConfig(
                        name="solution_archive", samples=2, solutions_glob="raw/own/*.npy"
                    ),
                ),
                rhs_archive_glob="raw/rhs/*.txt",
            ),
            DatasetInputs(
                matrices=FilePath(Path("raw/a.mtx")),
                parameters=(),
                solutions=None,
                rhs=FilePath(Path("raw/b.txt")),
                rhs_archive=GlobPath("raw/rhs/*.txt"),
                solution_archive=GlobPath("raw/own/*.npy"),
            ),
            (Path("raw/a.mtx"), Path("raw/b.txt"), Path("raw/rhs"), Path("raw/own")),
            id="archive-strategies-take-their-own-glob-else-the-fallback",
        ),
    ],
)
def test_dataset_inputs_name_each_file_and_glob_root_the_generation_reads(
    config: DataConfigFile, expected: DatasetInputs, expected_paths: tuple[Path, ...]
) -> None:
    inputs = dataset_inputs(config)

    assert (inputs, inputs.paths) == (expected, expected_paths)


def test_a_dataset_stored_other_than_as_hdf5_is_a_render_error() -> None:
    config = DataConfigFile(
        id="ds",
        source=SourceConfig(matrix_path="raw/a.mtx"),
        output=OutputConfig(dataset_format="zarr"),
    )

    with pytest.raises(NonHdf5DatasetError) as error:
        require_hdf5(config)

    assert (error.value.dataset_id, error.value.dataset_format) == ("ds", "zarr")
