#!/usr/bin/env python3
"""Check that a dataset checkouts share stays whole, on the checkout in the current directory.

    python3 tools/verify_shared_datasets/check.py               extract the steps, model-check them
    python3 tools/verify_shared_datasets/check.py --self-test   show each promise failing on a broken step order
    python3 tools/verify_shared_datasets/check.py --write-steps save the extracted steps as CodeSteps.tla

Exit 0: every promise holds. 1: one broke, or CodeSteps.tla does not match the code. 2: could not check.
Needs uv, Java 8 or later, Linux, and network once, for TLC.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tools.model_check import (
    CODE_STEPS,
    Broken,
    Held,
    Job,
    by_process,
    code_steps_module,
    main,
    promises_in,
    read_from_code,
    run_tlc,
    saved_steps_match,
)

SPEC = HERE / "SharedDatasets.tla"
LOCKS, NO_DATA_LOCK = "locks.cfg", "no-data-lock.cfg"
SITUATIONS = {
    LOCKS: "locks heeded",
    NO_DATA_LOCK: "dataset.h5 without a lock that is heeded",
}
PROMISES = {
    "FinishedDatasetIsOneBuild": "a finished dataset is whole and all of one build",
    "OutputIsOfOneDataset": "a run writes output only if all it read was one whole dataset",
    "RefusedBuildChangedNothing": "a build refused because the dataset is in use changed nothing",
    "NoRunWorksInVain": "no build stops a run that has begun to read the data",
}
WORDS = {
    "TakeBuildLock": "asks for build.lock",
    "ReleaseBuildLock": "releases build.lock",
    "ClaimData": "opens dataset.h5 for writing without emptying it, if it can",
    "ReleaseClaim": "closes dataset.h5 again",
    "OpenMark": "opens manifest.json for writing (now empty)",
    "FillMark": "finishes writing the mark of an unfinished build",
    "OpenData": "creates dataset.h5 anew (now empty)",
    "FillData": "finishes writing dataset.h5",
    "DigestData": "computes the digest of dataset.h5",
    "ReadBindings": "reads the matrix bindings back from dataset.h5",
    "OpenSplit": "opens split.json for writing (now empty)",
    "FillSplit": "finishes writing split.json",
    "OpenMembers": "opens members.json for writing (now empty)",
    "FillMembers": "finishes writing members.json",
    "OpenManifest": "opens manifest.json for writing (now empty)",
    "FillManifest": "finishes writing the finished dataset's manifest",
    "HoldData": "opens dataset.h5 to hold it",
    "ReleaseData": "lets go of dataset.h5",
    "NoteManifest": "notes when manifest.json was written, and its digest",
    "NoteSplit": "notes the digest of split.json",
    "ReadManifest": "reads manifest.json",
    "ReadSplit": "reads split.json",
    "ReadMembers": "reads members.json",
    "CheckMembers": "checks that members.json describes split.json",
    "ReadData": "reads dataset.h5",
    "CheckManifest": "checks manifest.json against what it noted",
    "CheckSplit": "checks split.json against what it noted",
    "WriteOutput": "writes its output",
}
ENDED = {
    "running": "starts",
    "stopped": "stops here (killed, or it raised)",
    "refused": "is refused: the dataset is in use",
    "vain": "refuses the dataset after it has read data",
}


@dataclass(frozen=True, slots=True)
class Steps:
    build: tuple[str, ...]
    run: tuple[str, ...]
    checks_write_time: bool

    def job(self, config: str, promises: tuple[str, ...]) -> Job:
        steps = code_steps_module(
            {
                "BuildSteps": self.build,
                "RunSteps": self.run,
                "ChecksWriteTime": self.checks_write_time,
            }
        )
        return Job(SPEC, steps, HERE / config, promises)


def story(steps: Steps, broken: Broken) -> list[str]:
    """TLC's counterexample as numbered sentences."""
    lines: list[str] = []
    for before, after in pairwise(broken.states):
        was, now = by_process(before, "status"), by_process(after, "status")
        at, then = by_process(before, "at"), by_process(after, "at")
        for process in was:
            kind, order = ("build", steps.build) if process[0] == "b" else ("run", steps.run)
            if then[process] != at[process]:
                lines.append(f"{kind} {process} {WORDS[order[int(at[process])]]}")
            elif was[process] != now[process]:
                lines.append(f"{kind} {process} {ENDED[now[process]]}")
    return [f"  {n}. {line}" for n, line in enumerate(lines, 1)]


def check(repo: Path, write_steps: bool) -> bool:
    facts = read_from_code(repo, HERE / "test_code_steps.py")
    steps = Steps(facts.steps["build"], facts.steps["run"], facts.findings["checks_write_time"])
    jobs = [steps.job(config, promises_in(HERE / config)) for config in SITUATIONS]
    well = saved_steps_match(HERE / CODE_STEPS, jobs[0].steps, write=write_steps)
    for scope, job, verdict in zip(SITUATIONS.values(), jobs, run_tlc(jobs), strict=True):
        match verdict:
            case Broken(promise):
                well = False
                print(f"BROKEN {scope}: {PROMISES[promise]} ({promise})")
                print("\n".join(story(steps, verdict)))
            case Held(states):
                print(f"OK {scope}: {len(job.promises)} promises hold ({states} states)")
    return well


def _without(steps: tuple[str, ...], *names: str) -> tuple[str, ...]:
    return tuple(step for step in steps if step not in names)


def _after(steps: tuple[str, ...], anchor: str, *names: str) -> tuple[str, ...]:
    """``steps`` with ``names`` moved to just after ``anchor``."""
    rest = _without(steps, *names)
    place = rest.index(anchor) + 1
    return (*rest[:place], *names, *rest[place:])


def self_test() -> bool:
    """Each promise must fail, with a story to show, on a step order with its guard broken."""
    text = (HERE / CODE_STEPS).read_text(encoding="utf-8")
    build, run = (tuple(re.findall(r'"(\w+)"', part)) for part in text.split("RunSteps"))
    code = Steps(build, run, "ChecksWriteTime == TRUE" in text)
    claim = ("ClaimData", "ReleaseClaim")
    final = ("OpenManifest", "FillManifest")
    members = ("ReadMembers", "CheckMembers")
    start_check = run.index("CheckManifest")
    variants = [
        (
            "build.lock is released once the dataset is marked",
            "FinishedDatasetIsOneBuild",
            LOCKS,
            replace(code, build=_after(build, "ReleaseClaim", "ReleaseBuildLock")),
        ),
        (
            "a build does not mark the dataset",
            "FinishedDatasetIsOneBuild",
            LOCKS,
            replace(code, build=_without(build, "OpenMark", "FillMark")),
        ),
        (
            "the final manifest is written before the split",
            "FinishedDatasetIsOneBuild",
            LOCKS,
            replace(code, build=_after(build, "DigestData", *final)),
        ),
        (
            "a build marks the dataset before it claims it",
            "RefusedBuildChangedNothing",
            LOCKS,
            replace(code, build=_after(build, "FillMark", *claim)),
        ),
        (
            "a build does not claim dataset.h5",
            "NoRunWorksInVain",
            LOCKS,
            replace(code, build=_without(build, *claim)),
        ),
        (
            "a run does not hold dataset.h5",
            "NoRunWorksInVain",
            LOCKS,
            replace(code, run=_without(run, "HoldData", "ReleaseData")),
        ),
        (
            "a run does not check the dataset at its start",
            "NoRunWorksInVain",
            LOCKS,
            replace(code, run=(*run[:start_check], *run[start_check + 1 :])),
        ),
        (
            "a run reads the data before it notes the manifest",
            "OutputIsOfOneDataset",
            LOCKS,
            replace(code, run=("ReadData", *run)),
        ),
        (
            "a run reads the members before it notes the manifest",
            "OutputIsOfOneDataset",
            LOCKS,
            replace(code, run=(*members, *_without(run, *members))),
        ),
        (
            "a run does not check the dataset at its end",
            "OutputIsOfOneDataset",
            NO_DATA_LOCK,
            replace(code, run=_without(run, "CheckManifest", "CheckSplit")),
        ),
        (
            "a run checks the manifest's bytes, not when it was written",
            "OutputIsOfOneDataset",
            NO_DATA_LOCK,
            replace(code, checks_write_time=False),
        ),
    ]
    verdicts = run_tlc(variant.job(scope, (promise,)) for _, promise, scope, variant in variants)
    well = True
    for (what, promise, _, variant), verdict in zip(variants, verdicts, strict=True):
        told = story(variant, verdict) if isinstance(verdict, Broken) else []
        said = "NOT A VARIANT" if variant == code else "caught" if told else "MISSED"
        print(f"{said} {what}: {promise} ({len(told)} steps)")
        well = well and variant != code and bool(told)
    return well


if __name__ == "__main__":
    sys.exit(main(__doc__, check, self_test))
