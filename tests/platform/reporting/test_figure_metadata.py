import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from tests.environment_support import SESSION_MACHINE
from tests.figure_support import JACOBI_RESULT, figure_card

from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.solver.models.figure_scope import (
    AllDatasetsScope,
    DatasetScope,
    FigureScope,
    MethodScope,
    RecipeScope,
    SystemScope,
    render_figure_scope,
)
from neuralls.domain.solver.models.group_presentation import SolverTimingContext
from neuralls.platform.reporting.figure_card import (
    FigureCard,
    card_name,
    card_payload,
    write_figure_card,
)
from neuralls.platform.reporting.figure_formats import FigureTarget
from neuralls.platform.reporting.figure_metadata import (
    CARD_PROFILE,
    MAX_SLUG_LENGTH,
    FigureKind,
    FigureMetadata,
    FigureMethod,
    FigurePlan,
    FigureSlugs,
    GroupFigureMetadata,
    MethodFigureMetadata,
    StagedFigure,
    collision_key,
)
from neuralls.shared.rhs_recipe import SinusoidalRecipe
from neuralls.shared.scientific_description.policy import NotationPolicy, RenderTarget
from neuralls.shared.system_scaling import GershgorinScaling, RhsScaling
from neuralls.shared.types import MatrixId

FIGURE = "performance_profile_fine_x_online"
CONTEXT = SolverTimingContext(
    rtol=1e-6,
    atol=1e-14,
    max_iterations=100,
    stopping_criterion="residual_norm",
    m_max=5,
    reference_precision_margin=2.0,
    timing_repeats=3,
    timing_warmup=1,
    timing_statistic="median",
    system_scaling=GershgorinScaling(),
    rhs_scaling=RhsScaling.NONE,
)


@pytest.fixture
def scope(dataset_presentation: DatasetPresentation) -> RecipeScope:
    return RecipeScope(dataset_presentation, SinusoidalRecipe(omega=6.28319))


def _card(metadata: FigureMetadata, notation: NotationPolicy) -> FigureCard:
    return figure_card(FIGURE, "Amortized Online Time per Pair", metadata, notation)


def test_figure_scopes_name_matrix_sets_separately_from_methods(
    every_scope: dict[str, FigureScope], notation: NotationPolicy
) -> None:
    plain = replace(notation, target=RenderTarget.PLAIN)
    dataset = "Comparison matrix set: Test problem | CG Errors (k=20, N=100)"
    assert {
        kind: render_figure_scope(scope, CARD_PROFILE, plain).text
        for kind, scope in every_scope.items()
    } == {
        "recipe": f"{dataset} - Sinusoidal (ω=6.28319)",
        "dataset": dataset,
        "all_datasets": "All comparison matrix sets",
        "method": "Method Jacobi",
        "system": f"{dataset} - Sinusoidal (ω=6.28319), matrix 3, RHS 7",
    }


@pytest.fixture
def every_scope(scope: RecipeScope, figure_method: FigureMethod) -> dict[str, FigureScope]:
    return {
        "recipe": scope,
        "dataset": DatasetScope(scope.dataset),
        "all_datasets": AllDatasetsScope(),
        "method": MethodScope(figure_method.presentation),
        "system": SystemScope(scope.dataset, scope.recipe, MatrixId(3), 7),
    }


def test_a_card_names_the_kind_of_its_scope(
    every_scope: dict[str, FigureScope],
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
    notation: NotationPolicy,
) -> None:
    assert {
        kind: cast(dict[str, Any], card_payload(_card(metadata_of(scope), notation))["scope"])[
            "kind"
        ]
        for kind, scope in every_scope.items()
    } == {kind: kind for kind in every_scope}


def test_a_card_is_written_as_its_payload(
    tmp_path: Path,
    scope: RecipeScope,
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
    notation: NotationPolicy,
) -> None:
    card = _card(metadata_of(scope), notation)
    payload = card_payload(card)
    path = tmp_path / card_name(FIGURE)

    write_figure_card(path, card)

    assert tomllib.loads(path.read_text(encoding="utf-8")) == payload
    assert [method["method_id"] for method in payload["methods"]] == ["jacobi"]
    assert payload["parameters"] == [
        {
            "rtol": 1e-6,
            "atol": 1e-14,
            "max_iterations": 100,
            "stopping_criterion": "residual_norm",
            "m_max": 5,
            "reference_precision_margin": 2.0,
            "timing_repeats": 3,
            "timing_warmup": 1,
            "timing_statistic": "median",
            "system_scaling": {"kind": "gershgorin", "dimension_factor": "sqrt_n"},
            "rhs_scaling": "none",
        }
    ]
    assert payload["source"] == {
        "environment": {
            "host": "fixture-host",
            "device": "cpu",
            "cpu_model": "Fixture CPU 9000",
            "cpu_logical_count": "12",
            "torch_threads": "6",
            "torch_version": "2.99.0",
            "torchalg_version": "0.7.0",
            "python_version": "3.14.1",
            "torchalg_revision": "b" * 40,
        },
        "methods": {
            "jacobi": {
                "path": JACOBI_RESULT.path.as_posix(),
                "digest": JACOBI_RESULT.digest,
                "artifact_paths": ["setup_events.parquet", "summary.toml"],
            }
        },
        "revisions": {"jacobi": "a" * 40},
    }


def test_a_method_card_has_no_group_only_fields(
    scope: RecipeScope,
    method_metadata_of: Callable[[FigureScope], MethodFigureMetadata],
    notation: NotationPolicy,
) -> None:
    payload = card_payload(_card(method_metadata_of(scope), notation))

    assert {"failure_treatment", "metric", "population", "statistic"}.isdisjoint(payload)


def test_group_metadata_rejects_a_method_figure_kind(
    metadata_of: Callable[[FigureScope], GroupFigureMetadata], scope: RecipeScope
) -> None:
    with pytest.raises(ValueError, match="not a group figure kind"):
        replace(metadata_of(scope), kind=FigureKind.RESIDUAL_HISTORY)


def test_method_metadata_rejects_a_group_figure_kind(
    method_metadata_of: Callable[[FigureScope], MethodFigureMetadata], scope: RecipeScope
) -> None:
    with pytest.raises(ValueError, match="not a method figure kind"):
        replace(method_metadata_of(scope), kind=FigureKind.SOLVE_TIME)


def test_a_card_names_the_raster_and_the_vector_file_of_its_figure(
    scope: RecipeScope,
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
    notation: NotationPolicy,
) -> None:
    payload = card_payload(_card(metadata_of(scope), notation))

    assert (payload["stem"], payload["files"]) == (
        FIGURE,
        ["performance_profile_fine_x_online.png"],
    )


def test_a_group_card_names_the_kind_of_table_beside_its_figure(
    scope: RecipeScope,
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
    notation: NotationPolicy,
) -> None:
    payload = card_payload(_card(metadata_of(scope), notation))

    assert (payload["table"], payload["table_kind"]) == (
        "performance_profile_fine_x_online.parquet",
        "series",
    )


@pytest.mark.parametrize("stem", ["", "nested/figure"])
def test_card_must_name_its_files_by_a_stem_without_directories(
    stem: str,
    scope: RecipeScope,
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
) -> None:
    with pytest.raises(ValueError):
        FigureCard(stem, "Title", "display", metadata_of(scope), SESSION_MACHINE)


def test_staged_figure_files_must_carry_the_planned_stem(
    tmp_path: Path,
    scope: RecipeScope,
    metadata_of: Callable[[FigureScope], GroupFigureMetadata],
) -> None:
    plan = FigurePlan("planned", "Title", metadata_of(scope))

    with pytest.raises(ValueError, match="planned stem"):
        StagedFigure(plan, FigureTarget(tmp_path, "other"))


def test_collision_keys_equate_filesystem_unsafe_spellings() -> None:
    assert collision_key("a b") == collision_key("a_b")
    assert collision_key("A") == collision_key("a")


def test_slugs_follow_rendered_text_and_disambiguate_in_encounter_order() -> None:
    slugs = FigureSlugs()

    assert slugs.slug("method:a", "POD (r=10)") == "POD_r_10"
    assert slugs.slug("method:b", "POD (r=10)") == "POD_r_10_2"
    assert slugs.slug("method:c", "pod (r=10)") == "pod_r_10_3"
    assert slugs.slug("method:a", "ignored once allocated") == "POD_r_10"


def test_slugs_are_truncated_and_stay_unique() -> None:
    slugs = FigureSlugs()
    long_text = "word " * 40

    first = slugs.slug("a", long_text)
    second = slugs.slug("b", long_text)

    assert len(first) <= MAX_SLUG_LENGTH
    assert len(second) <= MAX_SLUG_LENGTH
    assert first != second
