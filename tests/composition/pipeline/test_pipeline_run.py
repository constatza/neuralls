"""``neuralls run`` starts DVC on what is rendered now, and never lets it restore an old run."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from neuralls.composition.pipeline import pipeline_run
from neuralls.composition.pipeline.pipeline_run import ReproFlag, StalePipelineError, repro
from neuralls.composition.pipeline.workspace import WorkspaceDiff
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.stage import StageName
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.pipeline_files import experiment_file

CHECKOUT = Path("checkout")
CLEAN = WorkspaceDiff((), (), ())
EDITED = WorkspaceDiff((RepoPath(PurePosixPath("pipeline/data/dvc.yaml")),), (), ())
DVC_EXIT = 7


class FakeCheckout:
    """A checkout of experiment ``toy/one`` that differs from its render by ``diff``, whose DVC
    records the arguments it was started with."""

    def __init__(self) -> None:
        self.diff = CLEAN
        self.started: list[tuple[tuple[str, ...], Path]] = []

    def run_dvc(self, arguments: tuple[str, ...], checkout: Path) -> int:
        self.started.append((arguments, checkout))
        return DVC_EXIT


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> FakeCheckout:
    fake = FakeCheckout()
    stages = {experiment_file(CaseConfigKey("toy", "one")): (StageName("report"),)}
    monkeypatch.setattr(pipeline_run, "check_rendered_checkout", lambda _: fake.diff)
    monkeypatch.setattr(pipeline_run, "working_checkout_root", lambda _: CheckoutRoot(CHECKOUT))
    monkeypatch.setattr(pipeline_run, "read_dvc_files", lambda _: stages)
    monkeypatch.setattr(pipeline_run, "run_dvc", fake.run_dvc)
    return fake


def test_dvc_reproduces_the_target_without_its_run_cache(checkout: FakeCheckout) -> None:
    assert repro("toy/one:report", (ReproFlag.DRY,), CHECKOUT) == DVC_EXIT
    assert checkout.started == [
        (
            (
                "repro",
                "--no-run-cache",
                "--dry",
                "--glob",
                "pipeline/experiments/toy/one/dvc.yaml:report",
            ),
            CHECKOUT,
        )
    ]


def test_a_stale_render_is_refused_before_dvc_starts(checkout: FakeCheckout) -> None:
    checkout.diff = EDITED
    with pytest.raises(StalePipelineError) as refused:
        repro("toy/one", (), CHECKOUT)
    assert (refused.value.diff, checkout.started) == (EDITED, [])
