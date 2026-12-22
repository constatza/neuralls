"""A dataset-qualified POD method is named by the snapshot source of its fit data."""

from __future__ import annotations

from dataclasses import replace

from neuralls.domain.presentation.methods import PreparedMethodPresentation, qualify_method
from neuralls.domain.presentation.provenance import DatasetPresentation
from neuralls.domain.presentation.render import render_method
from neuralls.shared.scientific_description.catalog import RANK, STEPS, make_fact
from neuralls.shared.scientific_description.models import ScientificDescription
from neuralls.shared.scientific_description.policy import LEGEND_PROFILE, NotationPolicy
from neuralls.shared.types import GenerationStrategyKind, PreconditionerName

FIT_ROWS = 90
"""Rows the fit read: fewer than the fixture dataset's 100 generated rows, as under a split.
A source-named POD states them as its ``N``; a dataset qualifier keeps the generated rows."""


def _with_strategies(
    dataset: DatasetPresentation, kinds: tuple[GenerationStrategyKind, ...]
) -> DatasetPresentation:
    template = dataset.generation.strategies[0]
    rows = dataset.generation.generated_rows // len(kinds)
    strategies = tuple(replace(template, kind=kind, rows=rows) for kind in kinds)
    generation = replace(
        dataset.generation, strategies=strategies, generated_rows=rows * len(kinds)
    )
    return replace(dataset, generation=generation)


_CG = GenerationStrategyKind.CG_ERRORS


NAMING_CASES: dict[str, tuple[tuple[GenerationStrategyKind, ...], str]] = {
    "cg-errors": ((_CG,), "POD"),
    "residuals": ((GenerationStrategyKind.RESIDUALS,), "POD"),
    "jacobi-probes": ((GenerationStrategyKind.JACOBI_PROBES,), "POD"),
    "gaussian-forward": ((GenerationStrategyKind.GAUSSIAN_FORWARD,), "POD"),
    "mixture": ((_CG, GenerationStrategyKind.JACOBI_PROBES), "POD"),
    "neural": ((_CG,), "Neural"),
}


def test_only_a_source_named_pod_folds_its_strategy_facts_into_its_parenthesis(
    dataset_presentation: DatasetPresentation,
) -> None:
    """A POD method fitted on one snapshot source is named by it; any other keeps its name."""
    rank = make_fact(RANK, 100)
    named = {}
    for case, (kinds, base_name) in NAMING_CASES.items():
        dataset = _with_strategies(dataset_presentation, kinds)
        qualified = qualify_method(
            ScientificDescription(base_name, facts=(rank,)), dataset, FIT_ROWS
        )
        assert qualified.method.facts == (rank,)
        assert qualified.dataset == dataset
        rendered = render_method(qualified, LEGEND_PROFILE, NotationPolicy.default()).text
        named[case] = (qualified.method.base_name, rendered)

    assert named == {
        "cg-errors": ("POD-CG", "POD-CG (c=100, k=20, N=90)"),
        "residuals": ("POD-CG", "POD-CG (c=100, k=20, N=90)"),
        "jacobi-probes": ("POD-JP", "POD-JP (c=100, k=20, N=90)"),
        "gaussian-forward": ("POD", "POD (c=100) | Gaussian Solutions (k=20, N=100)"),
        "mixture": (
            "POD",
            (
                "POD (c=100) | Mixture (N=100) + CG Errors (k=20, N=50)"
                " + Jacobi-Filtered Probes (k=20, N=50)"
            ),
        ),
        "neural": ("Neural", "Neural (c=100) | CG Errors (k=20, N=100)"),
    }


def test_pod_jp_label_states_the_sweeps_as_k(dataset_presentation: DatasetPresentation) -> None:
    template = dataset_presentation.generation.strategies[0]
    probes = replace(
        template, kind=GenerationStrategyKind.JACOBI_PROBES, parameters=(make_fact(STEPS, 10),)
    )
    dataset = replace(
        dataset_presentation,
        generation=replace(dataset_presentation.generation, strategies=(probes,)),
    )
    method = ScientificDescription("POD", facts=(make_fact(RANK, 100),))

    rendered = render_method(
        qualify_method(method, dataset, FIT_ROWS), LEGEND_PROFILE, NotationPolicy.default()
    )

    assert rendered.text == "POD-JP (c=100, k=10, N=90)"


def _prepared_pod(
    dataset: DatasetPresentation, generated_rows: int, fit_rows: int
) -> PreparedMethodPresentation:
    cg = _with_strategies(dataset, (GenerationStrategyKind.CG_ERRORS,))
    strategy = replace(cg.generation.strategies[0], rows=generated_rows)
    generation = replace(cg.generation, strategies=(strategy,), generated_rows=generated_rows)
    method = ScientificDescription("POD", facts=(make_fact(RANK, 100),))
    configured = qualify_method(method, replace(cg, generation=generation), fit_rows)
    return PreparedMethodPresentation(
        PreconditionerName(f"pod-{generated_rows}-{fit_rows}"), configured, method.facts
    )


def test_pod_compact_identity_agrees_with_its_rendered_label(
    dataset_presentation: DatasetPresentation,
) -> None:
    """Two split ratios of one dataset differ; two datasets of one fit size coincide."""
    policy = NotationPolicy.default()
    pairs = {
        "one-dataset-two-split-ratios": ((100, 90), (100, 80)),
        "two-datasets-one-fit-size": ((100, 90), (120, 90)),
    }
    agreement = {}
    for case, (first, second) in pairs.items():
        a, b = (_prepared_pod(dataset_presentation, *rows) for rows in (first, second))
        labels = {render_method(m.compact, LEGEND_PROFILE, policy).text for m in (a, b)}
        agreement[case] = (a.compact_identity() == b.compact_identity(), len(labels) == 1)

    assert agreement == {
        "one-dataset-two-split-ratios": (False, False),
        "two-datasets-one-fit-size": (True, True),
    }
