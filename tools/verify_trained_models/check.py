#!/usr/bin/env python3
"""Check that a result names the model it ran, on the checkout in the current directory.

    python3 tools/verify_trained_models/check.py               extract the steps, model-check them, replay the overlaps
    python3 tools/verify_trained_models/check.py --self-test   show each promise failing on a broken step order
    python3 tools/verify_trained_models/check.py --write-steps save the extracted steps as CodeSteps.tla

Exit 0: every promise holds. 1: one broke, or the model or CodeSteps.tla does not match the code. 2: could not check.
Needs uv, Java 8 or later, and network once, for TLC.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
TLC_URL = "https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar"
TLC_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
TLC_JAR = Path.home() / ".cache" / "verify-trained-models" / "tla2tools-1.7.4.jar"
TLC_TIMEOUT_S = 300
PARALLEL_TLC = 3  # each holds at most 1 GiB
TLC_WORKERS = 4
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


class CannotCheck(Exception):
    """The check itself did not run."""


@dataclass(frozen=True)
class Steps:
    train: tuple[str, ...]
    compare: tuple[str, ...]
    shared_partial_name: bool

    def module(self) -> str:
        def seq(steps: tuple[str, ...]) -> str:
            return "<<" + ",\n      ".join(f'"{s}"' for s in steps) + ">>"

        return (
            "------------------------------ MODULE CodeSteps ------------------------------\n"
            "\\* Written by check.py --write-steps from the running code. Do not edit.\n"
            f"TrainSteps ==\n    {seq(self.train)}\n"
            f"CompareSteps ==\n    {seq(self.compare)}\n"
            f"SharedPartialName == {str(self.shared_partial_name).upper()}\n"
            "=============================================================================\n"
        )


def tlc_jar() -> Path:
    if not TLC_JAR.exists():
        TLC_JAR.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(TLC_URL) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != TLC_SHA256:
            raise CannotCheck(f"{TLC_URL} does not have the pinned sha256")
        staging = TLC_JAR.with_suffix(f".{os.getpid()}")
        staging.write_bytes(content)
        staging.replace(TLC_JAR)
    if hashlib.sha256(TLC_JAR.read_bytes()).hexdigest() != TLC_SHA256:
        raise CannotCheck(f"{TLC_JAR} does not have the pinned sha256; delete it and rerun")
    return TLC_JAR


def extract(repo: Path) -> tuple[Steps, dict[str, bool]]:
    """The steps the code of ``repo`` takes, and whether each finding replays on it."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "steps.json"
        command = [
            *("uv", "run", "--frozen", "python", "-m", "pytest"),
            *("-c", "pyproject.toml", "--rootdir", ".", "-p", "tests.conftest"),
            *("-p", "no:cacheprovider", "-n", "0", "-m", "", "-q"),
            str(HERE / "test_code_steps.py"),
        ]
        run = subprocess.run(
            command,
            cwd=repo,
            env=os.environ | {"VERIFY_STEPS_OUT": str(out)},
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode != 0:
            raise CannotCheck(
                f"the steps could not be read from the code:\n{run.stdout[-6000:]}{run.stderr[-2000:]}"
            )
        facts = json.loads(out.read_text(encoding="utf-8"))
    replays = {k.removeprefix("replay:"): v for k, v in facts.items() if k.startswith("replay:")}
    steps = Steps(tuple(facts["train"]), tuple(facts["compare"]), facts["shared_partial_name"])
    return steps, replays


def model_check(steps: Steps, config: str, invariants: list[str]) -> tuple[str | None, str]:
    """The first broken invariant of ``invariants`` (None: all hold) and TLC's output."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(HERE / "TrainedModels.tla", work)
        (work / "CodeSteps.tla").write_text(steps.module(), encoding="utf-8")
        head = (HERE / config).read_text(encoding="utf-8").split("INVARIANTS")[0]
        (work / "run.cfg").write_text(
            f"{head}INVARIANTS {' '.join(invariants)}\n", encoding="utf-8"
        )
        run = subprocess.run(
            # TLC unpacks its standard modules under fixed names into the temporary folder, so
            # runs that share one could read a module another is still writing.
            ["java", f"-Djava.io.tmpdir={tmp}", "-Xmx1g", "-XX:+UseSerialGC"]
            + ["-cp", str(tlc_jar()), "tlc2.TLC"]
            + ["-workers", str(TLC_WORKERS), "-config", "run.cfg", "TrainedModels"],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
            timeout=TLC_TIMEOUT_S,
        )
    broken = re.search(r"Invariant (\w+) is violated", run.stdout)
    if broken:
        return broken[1], run.stdout
    if "No error has been found" not in run.stdout:
        raise CannotCheck(f"TLC stopped:\n{run.stdout[-3000:]}{run.stderr[-1000:]}")
    return None, run.stdout


def model_check_all(jobs: list[tuple[Steps, str, list[str]]]) -> list[tuple[str | None, str]]:
    """`model_check` of each job, a few at a time, in the order of ``jobs``."""
    tlc_jar()
    with ThreadPoolExecutor(PARALLEL_TLC) as pool:
        return list(pool.map(lambda job: model_check(*job), jobs))


def _by_run(state: str, variable: str) -> dict[str, str]:
    body = re.search(rf"/\\ {variable} = \[(.*?)\](?=\n|$)", state, re.DOTALL)
    return dict(re.findall(r'(\w+) \|-> "?(\w+)"?', body[1])) if body else {}


def story(steps: Steps, output: str) -> list[str]:
    """TLC's counterexample as numbered sentences."""
    states = re.split(r"^State \d+:.*$", output, flags=re.MULTILINE)[1:]
    lines: list[str] = []
    for before, after in pairwise(states):
        home = _by_run(before, "home")
        was, now = _by_run(before, "status"), _by_run(after, "status")
        at, then = _by_run(before, "at"), _by_run(after, "at")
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


def distinct_states(output: str) -> str:
    return re.findall(r"(\d+) distinct states found", output)[-1]


def _promises_in(config: str) -> list[str]:
    """The promises that ``config`` checks: the names after its INVARIANTS."""
    return (HERE / config).read_text(encoding="utf-8").split("INVARIANTS")[1].split()


def check(repo: Path, *, write_steps: bool) -> int:
    steps, replays = extract(repo)
    saved = HERE / "CodeSteps.tla"
    failed = False
    if write_steps:
        saved.write_text(steps.module(), encoding="utf-8")
        print(f"wrote {saved}")
    elif not saved.exists() or saved.read_text(encoding="utf-8") != steps.module():
        failed = True
        print("OUT OF DATE CodeSteps.tla does not hold the code's step order. Extracted now:")
        print(steps.module())

    overlap_promises = _promises_in(OVERLAP)
    jobs = [(steps, config, _promises_in(config)) for config in TOGETHER]
    jobs += [(steps, OVERLAP, [name]) for name in overlap_promises]
    results = model_check_all(jobs)

    for (config, scope), (broken, output) in zip(TOGETHER.items(), results, strict=False):
        if broken:
            failed = True
            print(f"BROKEN {scope}: {PROMISES[broken]} ({broken})")
            print("\n".join(story(steps, output)))
        else:
            count = len(_promises_in(config))
            print(f"OK {scope}: {count} promises hold ({distinct_states(output)} states)")

    overlaps = results[len(TOGETHER) :]
    for name, (broken, output) in zip(overlap_promises, overlaps, strict=True):
        promise, replayed = PROMISES[name], replays.get(name)
        if broken:
            failed = True
            print(f"BROKEN runs of two checkouts overlapping: {promise} ({name})")
            print("\n".join(story(steps, output)))
            print(REPLAYED[replayed])
        elif replayed:
            failed = True
            print(
                f"MODEL WRONG {promise} ({name}): holds in the model, yet the replay breaks it on the real code"
            )
        else:
            print(
                f"OK runs of two checkouts overlapping: {promise} ({distinct_states(output)} states)"
            )
    return int(failed)


def _without(steps: tuple[str, ...], name: str) -> tuple[str, ...]:
    return tuple(s for s in steps if s != name)


def _moved(steps: tuple[str, ...], name: str, before: str) -> tuple[str, ...]:
    rest = _without(steps, name)
    return (*rest[: rest.index(before)], name, *rest[rest.index(before) :])


def _renamed(steps: tuple[str, ...], names: dict[str, str]) -> tuple[str, ...]:
    return tuple(names.get(s, s) for s in steps)


def self_test() -> int:
    """Each promise must fail, with a story to show, on a step order with its guard broken."""
    text = (HERE / "CodeSteps.tla").read_text(encoding="utf-8")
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
    missed = 0
    for (what, promise, _, variant), (found, output) in zip(
        variants,
        model_check_all([(variant, scope, [promise]) for _, promise, scope, variant in variants]),
        strict=True,
    ):
        unchanged = variant == Steps(train, compare, shared)
        told = story(variant, output) if found else []
        verdict = "NOT A VARIANT" if unchanged else "caught" if told else "MISSED"
        print(f"{verdict} {what}: {promise} ({len(told)} steps)")
        missed += unchanged or not told
    return int(bool(missed))


def main() -> int:
    options = set(sys.argv[1:])
    if options - {"--self-test", "--write-steps"}:
        print(__doc__)
        return 2
    try:
        if "--self-test" in options:
            return self_test()
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        )
        return check(Path(top.stdout.strip()), write_steps="--write-steps" in options)
    except (CannotCheck, OSError, subprocess.SubprocessError) as error:
        print(f"CANNOT CHECK {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
