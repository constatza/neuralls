"""A stage's code dep holds no code its work does not use.

``pipeline/code/<operation>.toml`` lists every module a stage can execute, and DVC reruns the
stage when one changes: a pipeline module in the compare closure would rerun hours of timed
solves for an edit to the rendering, a compare module in the train closure retrain every model.
``neuralls pipeline render --check`` keeps the files equal to the rendered closures.
"""

from __future__ import annotations

import tomllib
from dataclasses import replace

import pytest
from tests.architecture_support import REPO_ROOT

from neuralls.composition.pipeline.code_closure import (
    ModuleName,
    SourceTree,
    code_closure,
    code_closure_document,
    read_source_tree,
)
from neuralls.composition.pipeline.operations.contract import MachineUse, code_entries
from neuralls.composition.pipeline.operations.registry import KINDS
from neuralls.domain.pipeline.operation import COMPARE

RENDER_ONLY = (
    "neuralls.composition.pipeline",
    "neuralls.domain.pipeline.stage",
    "neuralls.platform.config.job_unit",
    "neuralls.platform.config.loaders.symbolic",
    "neuralls.platform.config.pipeline_files",
    "neuralls.platform.config.unit_writer",
)
"""Plumbing no work function runs; a package excludes its submodules too."""
THREAD_PLACEMENT = "neuralls.platform.process_threads"
FAMILY_BUILDERS = "neuralls.domain.generation.families"
RUNTIME_ENVIRONMENT = "neuralls.platform.tracking.runtime_environment"
ANALYSES = (
    "neuralls.platform.config.analysis_units",
    "neuralls.platform.config.loaders.case_file",
    "neuralls.platform.config.models.analyses",
    "neuralls.platform.config.models.case_file",
)
"""What only a whole case file and an analysis stage read: in the closure of a stage that reads
no analysis, the next analysis kind would retrain every model and rerun every comparison."""

EXCLUDED = {
    "family": (
        *RENDER_ONLY,
        *ANALYSES,
        RUNTIME_ENVIRONMENT,
        "neuralls.platform.config.models.experiments",
    ),
    "dataset": (*RENDER_ONLY, *ANALYSES, FAMILY_BUILDERS, RUNTIME_ENVIRONMENT),
    "train": (
        *RENDER_ONLY,
        *ANALYSES,
        FAMILY_BUILDERS,
        "neuralls.composition.solvers",
        "neuralls.domain.solver.comparison",
        "neuralls.domain.generation.orchestration",
        "neuralls.domain.generation.runner",
        "neuralls.domain.generation.strategies",
    ),
    "compare": (
        *RENDER_ONLY,
        *ANALYSES,
        FAMILY_BUILDERS,
        "neuralls.composition.assignments.assembler",
    ),
    "report": (
        *RENDER_ONLY,
        *ANALYSES,
        FAMILY_BUILDERS,
        RUNTIME_ENVIRONMENT,
        "neuralls.composition.assignments.comparison_execute",
        "neuralls.composition.solvers",
    ),
    "scaling": (
        *RENDER_ONLY,
        FAMILY_BUILDERS,
        RUNTIME_ENVIRONMENT,
        "neuralls.composition.comparison",
        "neuralls.composition.solvers",
        "neuralls.platform.storage.dataset_hold",
    ),
}


@pytest.fixture(scope="module")
def sources() -> SourceTree:
    """The package's own source."""
    return read_source_tree(REPO_ROOT / "src" / "neuralls")


def _modules(operation: str) -> frozenset[str]:
    """The modules the rendered code dep of ``operation`` lists."""
    with (REPO_ROOT / "pipeline" / "code" / f"{operation}.toml").open("rb") as handle:
        return frozenset(tomllib.load(handle)["modules"])


@pytest.mark.parametrize("operation", sorted(kind.value for kind in KINDS))
def test_a_closure_excludes_what_its_work_does_not_use(operation: str) -> None:
    leaked = sorted(
        name
        for name in _modules(operation)
        for excluded in EXCLUDED[operation]
        if name == excluded or name.startswith(f"{excluded}.")
    )
    assert leaked == []


def test_an_edit_to_the_thread_placement_reruns_the_timed_stages_alone() -> None:
    """Times taken on other CPUs or under other pool caps are not comparable, and no machine
    fact records either."""
    timed = {name.value for name, kind in KINDS.items() if kind.machine is MachineUse.TIMED}
    holding = {name.value for name in KINDS if THREAD_PLACEMENT in _modules(name.value)}
    assert holding == timed == {"compare", "train"}


def test_only_an_edit_to_code_compare_runs_changes_its_code_dep(sources: SourceTree) -> None:
    """``layout.py`` places the rendered files; no compare runs it."""
    entries = code_entries(KINDS[COMPARE])

    def document_after_editing(module: str) -> object:
        name = ModuleName(module)
        edited = replace(
            sources.modules[name], text=f"{sources.modules[name].text}\n_EDITED = True\n"
        )
        tree = replace(sources, modules={**sources.modules, name: edited})
        return code_closure_document(code_closure(tree, entries))

    before = code_closure_document(code_closure(sources, entries))

    assert document_after_editing("neuralls.composition.pipeline.layout") == before
    assert document_after_editing(entries[0]) != before
