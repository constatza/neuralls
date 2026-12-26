#!/usr/bin/env python3
"""Check that a result names the model it ran, on the checkout in the current directory.

    python3 tools/verify_trained_models/check.py               extract the steps, model-check them, replay the overlaps
    python3 tools/verify_trained_models/check.py --self-test   show each promise failing on a broken step order
    python3 tools/verify_trained_models/check.py --write-steps save the extracted steps as CodeSteps.tla

Exit 0: every promise holds. 1: one broke, or the model or CodeSteps.tla does not match the code. 2: could not check.
Needs uv, Java 8 or later, and network once, for TLC.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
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

SPEC = HERE / "TrainedModels.tla"
TURNS, OVERLAP, NO_LOCK = "taking-turns.cfg", "overlapping.cfg", "no-lock.cfg"
TOGETHER = {
    TURNS: "runs taking turns, killed anywhere",
    NO_LOCK: "runs overlapping inside one checkout too, as without DVC's lock",
}
"""The situations whose promises are checked in one run; OVERLAP's are checked one by one."""

PROMISES = {
    "ResultNamesTheModelItRan": "a finished result records the md5 of the model it ran",
    "RecordNamesItsOwnTraining": "a fit record names the checkpoint its own training made",
    "ArchiveHoldsWhatItsNameSays": "<md5>.ckpt in the archive holds the bytes of that md5",
    "RecordedModelIsArchived": "the model a fit record names is in the archive",
    "OwnTrainingLeavesNoStaleRecord": "a checkout's own training leaves no record beside another model",
}
REPLAYED = {
    True: "  replayed on the real code: it happens",
    False: "  replayed on the real code: it does NOT happen; suspect the model",
    None: "  no replay on the real code exists yet",
}
WORDS = {
    "RemoveRecord": "removes its old fit record",
    "OpenCheckpoint": "opens model.ckpt for writing (now empty)",
    "FillCheckpoint": "finishes writing its model to model.ckpt",
    "HashCheckpoint": "computes the md5 of model.ckpt",
    "HashSource": "computes the md5 of its own job's checkpoint",
    "LookUpArchive": "looks whether <md5>.ckpt is archived",
    "OpenArchivePartial": "opens its staging file for <md5>.ckpt (now empty)",
    "FillArchivePartialFromCheckpoint": "copies model.ckpt into its staging file",
    "FillArchivePartialFromSource": "copies its own job's checkpoint into its staging file",
    "OpenArchiveInPlace": "opens <md5>.ckpt for writing (now empty)",
    "FillArchiveInPlaceFromCheckpoint": "copies model.ckpt into <md5>.ckpt",
    "FillArchiveInPlaceFromSource": "copies its own job's checkpoint into <md5>.ckpt",
    "RenameArchive": "renames its staging file to <md5>.ckpt",
    "WriteRecord": "writes its fit record",
    "ReadRecord": "reads the fit record",
    "CheckCheckpoint": "checks model.ckpt against the fit record",
    "CheckArchived": "checks the archived copy against the fit record",
    "LoadCheckpoint": "loads model.ckpt",
    "LoadArchived": "loads <md5>.ckpt from the archive",
    "WriteResult": "writes its result",
}


@dataclass(frozen=True)
class Steps:
    train: tuple[str, ...]
    compare: tuple[str, ...]
    shared_partial_name: bool

    def job(self, config: str, promises: tuple[str, ...]) -> Job:
        steps = code_steps_module(
            {
                "TrainSteps": self.train,
                "CompareSteps": self.compare,
                "SharedPartialName": self.shared_partial_name,
            }
        )
        return Job(SPEC, steps, HERE / config, promises)


def extract(repo: Path) -> tuple[Steps, dict[str, bool]]:
    """The steps the code of ``repo`` takes, and whether each finding replays on it."""
    facts = read_from_code(repo, HERE / "test_code_steps.py")
    found = facts.findings
    replays = {k.removeprefix("replay:"): v for k, v in found.items() if k.startswith("replay:")}
    steps = Steps(facts.steps["train"], facts.steps["compare"], found["shared_partial_name"])
    return steps, replays


def story(steps: Steps, broken: Broken) -> list[str]:
    """TLC's counterexample as numbered sentences."""
    lines: list[str] = []
    for before, after in pairwise(broken.states):
        home = by_process(before, "home")
        was, now = by_process(before, "status"), by_process(after, "status")
        at, then = by_process(before, "at"), by_process(after, "at")
        for run in was:
            kind, order = ("training", steps.train) if run[0] == "t" else ("compare", steps.compare)
            who = f"{kind} {run} in {home[run]}"
            if then[run] != at[run]:
                lines.append(f"{who} {WORDS[order[int(at[run])]]}")
            elif was[run] != now[run]:
                lines.append(
                    f"{who} {'starts' if now[run] == 'running' else 'stops here (killed, or it raised)'}"
                )
    return [f"  {n}. {line}" for n, line in enumerate(lines, 1)]


def check(repo: Path, write_steps: bool) -> bool:
    steps, replays = extract(repo)
    overlap_promises = promises_in(HERE / OVERLAP)
    jobs = [steps.job(config, promises_in(HERE / config)) for config in TOGETHER]
    jobs += [steps.job(OVERLAP, (name,)) for name in overlap_promises]
    well = saved_steps_match(HERE / CODE_STEPS, jobs[0].steps, write=write_steps)
    verdicts = run_tlc(jobs)

    for (config, scope), verdict in zip(TOGETHER.items(), verdicts, strict=False):
        match verdict:
            case Broken(promise):
                well = False
                print(f"BROKEN {scope}: {PROMISES[promise]} ({promise})")
                print("\n".join(story(steps, verdict)))
            case Held(states):
                count = len(promises_in(HERE / config))
                print(f"OK {scope}: {count} promises hold ({states} states)")

    for name, verdict in zip(overlap_promises, verdicts[len(TOGETHER) :], strict=True):
        promise, replayed = PROMISES[name], replays.get(name)
        match verdict:
            case Broken():
                well = False
                print(f"BROKEN runs of two checkouts overlapping: {promise} ({name})")
                print("\n".join(story(steps, verdict)))
                print(REPLAYED[replayed])
            case Held() if replayed:
                well = False
                print(
                    f"MODEL WRONG {promise} ({name}): holds in the model, yet the replay breaks it on the real code"
                )
            case Held(states):
                print(f"OK runs of two checkouts overlapping: {promise} ({states} states)")
    return well


def _without(steps: tuple[str, ...], name: str) -> tuple[str, ...]:
    return tuple(s for s in steps if s != name)


def _moved(steps: tuple[str, ...], name: str, before: str) -> tuple[str, ...]:
    rest = _without(steps, name)
    return (*rest[: rest.index(before)], name, *rest[rest.index(before) :])


def _renamed(steps: tuple[str, ...], names: dict[str, str]) -> tuple[str, ...]:
    return tuple(names.get(s, s) for s in steps)


def self_test() -> bool:
    """Each promise must fail, with a story to show, on a step order with its guard broken."""
    text = (HERE / CODE_STEPS).read_text(encoding="utf-8")
    train, compare = (tuple(re.findall(r'"(\w+)"', part)) for part in text.split("CompareSteps"))
    shared = "SharedPartialName == TRUE" in text
    in_place = {
        "OpenArchivePartial": "OpenArchiveInPlace",
        "FillArchivePartialFromSource": "FillArchiveInPlaceFromSource",
    }
    from_shared = {"FillArchivePartialFromSource": "FillArchivePartialFromCheckpoint"}

    def training(steps: tuple[str, ...]) -> Steps:
        return Steps(steps, compare, shared)

    variants = [
        (
            "compare loads model.ckpt, not the archived copy",
            "ResultNamesTheModelItRan",
            OVERLAP,
            Steps(train, _renamed(compare, {"LoadArchived": "LoadCheckpoint"}), shared),
        ),
        (
            "training hashes model.ckpt, not its own file",
            "RecordNamesItsOwnTraining",
            OVERLAP,
            training(_renamed(train, {"HashSource": "HashCheckpoint"})),
        ),
        (
            "training archives model.ckpt, not its own file",
            "ArchiveHoldsWhatItsNameSays",
            OVERLAP,
            training(_renamed(train, from_shared)),
        ),
        (
            "trainings share one staging name",
            "ArchiveHoldsWhatItsNameSays",
            OVERLAP,
            Steps(train, compare, True),
        ),
        (
            "the archive copy is written in place, not renamed",
            "ArchiveHoldsWhatItsNameSays",
            TURNS,
            training(_renamed(_without(train, "RenameArchive"), in_place)),
        ),
        (
            "the record is written before the archive copy",
            "RecordedModelIsArchived",
            TURNS,
            training(_moved(train, "WriteRecord", "LookUpArchive")),
        ),
        (
            "the old record is not removed first",
            "OwnTrainingLeavesNoStaleRecord",
            TURNS,
            training(_without(train, "RemoveRecord")),
        ),
    ]
    verdicts = run_tlc(variant.job(scope, (promise,)) for _, promise, scope, variant in variants)
    well = True
    for (what, promise, _, variant), verdict in zip(variants, verdicts, strict=True):
        unchanged = variant == Steps(train, compare, shared)
        told = story(variant, verdict) if isinstance(verdict, Broken) else []
        said = "NOT A VARIANT" if unchanged else "caught" if told else "MISSED"
        print(f"{said} {what}: {promise} ({len(told)} steps)")
        well = well and not unchanged and bool(told)
    return well


if __name__ == "__main__":
    sys.exit(main(__doc__, check, self_test))
