"""A preparation error aborts the whole compare unit, through the real per-entry preparation.

Nothing here replaces `prepare_comparison_entry`: only the comparison config and source
validation are stubbed, so the tests fail if a presentation or timing error ever stops
aborting preparation before the method runs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import tomli_w
from dlkit.infrastructure.io.index import save_split_indices
from dlkit.infrastructure.types.split import IndexSplit

from neuralls.composition.assignments import comparison_prepare
from neuralls.composition.assignments.comparison_prepare import (
    matrix_scope,
    prepare_comparison_batch,
)
from neuralls.composition.assignments.comparison_resolution import (
    ComparisonResolutionContext,
)
from neuralls.composition.generation.ports import GenerationTimingStore
from neuralls.domain.generation.specs import DatasetSpec, SourceSpec
from neuralls.domain.presentation.provenance import DatasetSourceProvenance
from neuralls.domain.presentation.titles import ComparisonScopePresentation
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.models.coarsening import PODCoarseningConfig
from neuralls.platform.config.models.dataset_source import DatasetFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
    PreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.storage.generation_timing import (
    FsGenerationTimingStore,
    InvalidGenerationTimingError,
    dataset_timing_path,
)
from neuralls.platform.storage.manifest import MissingDatasetProvenanceError
from neuralls.platform.storage.manifest_io import load_dataset_presentation
from neuralls.shared.constants import SPLIT_FILENAME
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import NotationPolicy
from neuralls.shared.types import DatasetId
from tests.comparison_support import VIRTUAL_CASE_PATH, in_memory_case
from tests.dataset_support import build_test_dataset, strip_provenance
from tests.fakes.generation_timings import InMemoryGenerationTimingStore
from tests.presentation_support import pod_spec

type MethodSpecs = Callable[[list[PreconditionerConfig]], list[int]]

DATASET_ID = "ds"


@pytest.fixture
def pod_dataset_dir(tmp_path: Path, atomic_source: SourceSpec, atomic_spec: DatasetSpec) -> Path:
    """A generated dataset with provenance and the pinned train fold a POD fit reads."""
    target = tmp_path / "pod-fit"
    build_test_dataset(
        atomic_source,
        atomic_spec,
        str(target),
        source_provenance=DatasetSourceProvenance(ScientificDescription("Atomic test")),
    )
    save_split_indices(
        IndexSplit(train=(0,), validation=(), test=(), predict=None), target / SPLIT_FILENAME
    )
    return target


@pytest.fixture
def method_specs(monkeypatch: pytest.MonkeyPatch) -> MethodSpecs:
    """Make every comparison config carry the given methods; the returned list counts calls."""

    def install(specs: list[PreconditionerConfig]) -> list[int]:
        calls: list[int] = []

        def resolve_config(*_args: object) -> MagicMock:
            calls.append(1)
            return MagicMock(notation_policy=NotationPolicy.default(), preconditioners=tuple(specs))

        monkeypatch.setattr(comparison_prepare, "resolve_comparison_config", resolve_config)
        monkeypatch.setattr(comparison_prepare, "validate_comparison_sources", lambda cfg: None)
        return calls

    return install


def _prepare_expecting_abort[E: Exception](
    settings: NeurallsSettings, error: type[E], timings: GenerationTimingStore
) -> pytest.ExceptionInfo[E]:
    with pytest.raises(error) as raised:
        prepare_comparison_batch(
            in_memory_case(with_comparisons=True, settings=settings),
            VIRTUAL_CASE_PATH,
            settings,
            timings,
        )
    return raised


@pytest.mark.usefixtures("stub_input_gate", "stub_planning", "stub_matrix_scope")
class TestPreparationFailureAbortsTheUnit:
    def test_inline_pod_over_a_dataset_without_provenance_aborts(
        self,
        neuralls_settings: NeurallsSettings,
        method_specs: MethodSpecs,
        stale_dataset_dir: Path,
    ) -> None:
        spec = AMGPreconditionerConfig(
            coarsening=PODCoarseningConfig(dataset_dir=stale_dataset_dir, rank=10)
        )
        calls = method_specs([spec])

        _prepare_expecting_abort(
            neuralls_settings, MissingDatasetProvenanceError, InMemoryGenerationTimingStore()
        )

        assert calls

    def test_a_malformed_generation_timing_of_a_fit_dataset(
        self,
        tmp_path: Path,
        neuralls_settings: NeurallsSettings,
        method_specs: MethodSpecs,
        pod_dataset_dir: Path,
    ) -> None:
        method_specs([pod_spec(pod_dataset_dir, 10)])
        checkout = CheckoutRoot(tmp_path / "checkout")
        timing_path = dataset_timing_path(checkout, DatasetId(pod_dataset_dir.name))
        timing_path.parent.mkdir(parents=True)
        timing_path.write_text("duration_seconds = ", encoding="utf-8")

        raised = _prepare_expecting_abort(
            neuralls_settings, InvalidGenerationTimingError, FsGenerationTimingStore(checkout)
        )

        assert raised.value.path == timing_path


@pytest.fixture
def case_cfg_and_path(tmp_path: Path, atomic_source: SourceSpec) -> tuple[CaseConfig, Path]:
    """A case registry whose one dataset config points at `tmp_path/processed/ds`."""
    config_dir = tmp_path / "case"
    (config_dir / "datasets").mkdir(parents=True)
    dataset_config = {
        "id": DATASET_ID,
        "source": {"matrix_path": str(tmp_path / "unused.txt"), "problem": "Atomic test"},
        "generation": {
            "scaling": {"kind": "none"},
            "seed": 1,
            "strategy": [{"name": "neutral_ones", "samples": 1}],
        },
        "output": {"data_dir": str(tmp_path / "processed")},
    }
    with (config_dir / "datasets" / f"{DATASET_ID}.toml").open("wb") as handle:
        tomli_w.dump(dataset_config, handle)
    cfg = CaseConfig.model_validate(
        {
            "datasets": [
                {"id": DATASET_ID, "source": DatasetFile(Path(f"datasets/{DATASET_ID}.toml"))}
            ]
        }
    )
    return cfg, config_dir / "case.toml"


def _planned() -> MagicMock:
    planned = MagicMock()
    planned.entry.matrix_dataset = DATASET_ID
    return planned


def _scope_of(
    settings: NeurallsSettings, cfg: CaseConfig, case_path: Path
) -> ComparisonScopePresentation:
    context = ComparisonResolutionContext(
        case_config_path=case_path,
        settings=settings,
        load_dataset=load_dataset_presentation,
        case_cfg=cfg,
    )
    return matrix_scope(_planned(), context)


def test_the_matrix_scope_is_read_from_the_dataset_the_registry_resolves(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    case_cfg_and_path: tuple[CaseConfig, Path],
    atomic_source: SourceSpec,
    atomic_spec: DatasetSpec,
) -> None:
    cfg, case_path = case_cfg_and_path
    dataset_dir = tmp_path / "processed" / DATASET_ID
    build_test_dataset(
        atomic_source,
        atomic_spec,
        str(dataset_dir),
        source_provenance=DatasetSourceProvenance(ScientificDescription("Atomic test")),
    )

    scope = _scope_of(neuralls_settings, cfg, case_path)

    assert scope.dataset == load_dataset_presentation(dataset_dir)


def test_a_matrix_dataset_without_provenance_aborts_scope_resolution(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
    case_cfg_and_path: tuple[CaseConfig, Path],
    atomic_source: SourceSpec,
    atomic_spec: DatasetSpec,
) -> None:
    cfg, case_path = case_cfg_and_path
    dataset_dir = tmp_path / "processed" / DATASET_ID
    build_test_dataset(atomic_source, atomic_spec, str(dataset_dir))
    strip_provenance(dataset_dir)

    with pytest.raises(MissingDatasetProvenanceError):
        _scope_of(neuralls_settings, cfg, case_path)
