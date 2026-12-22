"""RHS recipes and system tags: the one place a system's report identity is defined."""

from __future__ import annotations

from neuralls.composition.comparison.models import MatrixRef, PlannedSystem
from neuralls.composition.comparison.recipes import rhs_recipe, system_tag
from neuralls.domain.solver.models.provenance import SharedSingleMatrix
from neuralls.platform.config.models.comparison import (
    ComparisonRhsSourceModel,
    DatasetRhsSourceModel,
    GaussianRhsSourceModel,
    RandomMask,
    RawLhsSourceModel,
    RawRhsSourceModel,
    SinusoidalRhsSourceModel,
)
from neuralls.platform.config.models.experiments import ComparisonRegistryEntry
from neuralls.shared.rhs_recipe import (
    DatasetRecipe,
    GaussianRecipe,
    RandomlyMasked,
    SinusoidalRecipe,
    recipe_key,
)
from neuralls.shared.types import DatasetId, MatrixId, RowKind


def test_a_source_maps_to_the_recipe_of_its_parameters_and_mask() -> None:
    assert [
        rhs_recipe(source)
        for source in (
            SinusoidalRhsSourceModel(omega=6.283185),
            GaussianRhsSourceModel(std=2.0),
            GaussianRhsSourceModel(mask=RandomMask(density=0.1)),
            DatasetRhsSourceModel(mask=RandomMask()),
        )
    ] == [
        SinusoidalRecipe(6.283185),
        GaussianRecipe(0.0, 2.0),
        GaussianRecipe(0.0, 1.0, RandomlyMasked(0.1)),
        DatasetRecipe(RandomlyMasked(0.1)),
    ]


def test_sources_differing_in_any_identity_field_have_distinct_recipe_keys() -> None:
    raw_fields: tuple[dict[str, object], ...] = (
        {"path": "/x"},
        {"path": "/y"},
        {"path": "/x", "sample_index": 1},
        {"path": "/x", "row_kind": RowKind.CG_INTERNAL},
        {"path": "/x", "scale": 2.0},
    )
    sources: list[ComparisonRhsSourceModel] = [
        SinusoidalRhsSourceModel(omega=3.14),
        SinusoidalRhsSourceModel(omega=6.28),
        GaussianRhsSourceModel(),
        GaussianRhsSourceModel(mask=RandomMask(density=0.1)),
        GaussianRhsSourceModel(mask=RandomMask(density=0.2)),
        *(
            model(**fields)
            for model in (RawLhsSourceModel, RawRhsSourceModel)
            for fields in raw_fields
        ),
    ]

    keys = [recipe_key(rhs_recipe(source)) for source in sources]

    assert len(set(keys)) == len(sources)


def _planned(rhs_source: ComparisonRhsSourceModel, ordinal: int = 1) -> PlannedSystem:
    return PlannedSystem(
        entry=ComparisonRegistryEntry(
            id="sweep-7-1", matrix_dataset="eval", rhs_source=rhs_source.model_dump()
        ),
        matrix=MatrixRef(matrix_id=MatrixId(7), row=14),
        rhs_row=None,
        rhs_ordinal=ordinal,
        provenance=SharedSingleMatrix(raw_matrix_index=14),
    )


def test_system_tag_binds_dataset_recipe_matrix_ordinal_and_entry_id() -> None:
    tag = system_tag(_planned(SinusoidalRhsSourceModel(omega=2.0)))

    assert tag.dataset == DatasetId("eval")
    assert tag.recipe == SinusoidalRecipe(2.0)
    assert (tag.matrix_id, tag.rhs_ordinal, tag.system_id) == (7, 1, "sweep-7-1")
