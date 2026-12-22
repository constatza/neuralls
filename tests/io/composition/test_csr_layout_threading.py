"""``[output].sparsity_pattern`` and ``matrix_replication`` reach ``write_csr_streamed``.

They travel through the config entry point. The spy records both arguments and forwards
the call unchanged, so the dataset is still written. Matrix sources and configs come from fixtures in this module.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from neuralls.composition.generation import dataset_builder
from neuralls.composition.generation.process_data import process_data_from_config
from neuralls.domain.generation.sample_writer import StrategyRowCount
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.shared.types import DatasetFormat, MatrixReplication, SparsityPattern
from tests.fakes.generation_timings import InMemoryGenerationTimingStore

_DATASET_ID = "sparsity-threading"
_MakeConfig = Callable[[str | None], Path]


@pytest.fixture
def make_csr_config(tmp_path: Path) -> _MakeConfig:
    """Build a single-matrix CSR config; ``extra_line`` is the ``[output]`` extra line or None."""
    matrices_dir = tmp_path / "matrices"
    matrices_dir.mkdir()
    np.savetxt(matrices_dir / "matrix_only.txt", np.eye(2) * 2.0)

    def _make(extra_line: str | None) -> Path:
        extra = "" if extra_line is None else f"{extra_line}\n"
        config_path = tmp_path / f"{_DATASET_ID}.toml"
        config_path.write_text(
            f"""
id = "{_DATASET_ID}"

[source]
matrix_path = "{(matrices_dir / "matrix_*.txt").as_posix()}"
problem = "Test problem"
enumerate_by = "name"

[generation]
scaling = {{ kind = "none" }}

[[generation.strategy]]
name = "neutral_ones"
samples = 2

[output]
matrix_format = "csr"
{extra}""",
            encoding="utf-8",
        )
        return config_path

    return _make


_Recorded = tuple[SparsityPattern, MatrixReplication]


@pytest.fixture
def recorded_settings(monkeypatch: pytest.MonkeyPatch) -> list[_Recorded]:
    """Record the layout settings every streamed CSR build receives."""
    recorded: list[_Recorded] = []
    original = dataset_builder.write_csr_streamed

    def _recording(
        source: SourceSpec,
        spec: DatasetSpec,
        dataset_dir: Path,
        dataset_format: DatasetFormat,
        *,
        sparsity_pattern: SparsityPattern,
        matrix_replication: MatrixReplication,
    ) -> tuple[StrategyRowCount, ...]:
        recorded.append((sparsity_pattern, matrix_replication))
        return original(
            source,
            spec,
            dataset_dir,
            dataset_format,
            sparsity_pattern=sparsity_pattern,
            matrix_replication=matrix_replication,
        )

    monkeypatch.setattr(dataset_builder, "write_csr_streamed", _recording)
    return recorded


@pytest.mark.parametrize(
    ("extra_line", "expected"),
    [
        pytest.param(
            None,
            (SparsityPattern.RAGGED, MatrixReplication.ONE_PER_BINDING),
            id="defaults-ragged-one-per-binding",
        ),
        pytest.param(
            'sparsity_pattern = "shared"',
            (SparsityPattern.SHARED, MatrixReplication.ONE_PER_BINDING),
            id="shared-pattern",
        ),
        pytest.param(
            'matrix_replication = "duplicate_per_sample"',
            (SparsityPattern.RAGGED, MatrixReplication.DUPLICATE_PER_SAMPLE),
            id="duplicate-per-sample",
        ),
    ],
)
def test_output_layout_settings_reach_the_streamed_csr_writer(
    make_csr_config: _MakeConfig,
    recorded_settings: list[_Recorded],
    neuralls_settings: NeurallsSettings,
    extra_line: str | None,
    expected: _Recorded,
) -> None:
    process_data_from_config(
        DatasetFile(make_csr_config(extra_line)),
        neuralls_settings,
        InMemoryGenerationTimingStore(),
    )
    assert recorded_settings == [expected]
