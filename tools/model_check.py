"""What the checks under tools/ share: reading steps from the code, and running TLC on a spec.

Each check keeps a TLA+ spec, the order of steps its test reads from the running code, and its
situations as ``.cfg`` files, all in its own directory.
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
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

TLC_URL = "https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar"
TLC_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
TLC_JAR = Path.home() / ".cache" / "neuralls-model-check" / "tla2tools-1.7.4.jar"
TLC_TIMEOUT_S = 300
PARALLEL_TLC = 3  # each holds at most 1 GiB
TLC_WORKERS = 4
CODE_STEPS = "CodeSteps.tla"
_USAGE_ERROR = 2


class CannotCheck(Exception):
    """The check itself did not run."""


@dataclass(frozen=True, slots=True)
class Job:
    """One run of TLC: do the ``promises`` hold in the situation ``config``?

    Attributes:
        spec: The TLA+ module, a file that extends CodeSteps.
        steps: The text of the CodeSteps module to check it with.
        config: The ``.cfg`` file of the situation; its own INVARIANTS are replaced.
        promises: The names of the invariants to check.
    """

    spec: Path
    steps: str
    config: Path
    promises: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Held:
    """Every promise holds, in ``states`` distinct states."""

    states: str


@dataclass(frozen=True, slots=True)
class Broken:
    """``promise`` breaks; ``states`` leads there, one TLC state each."""

    promise: str
    states: tuple[str, ...]


type Verdict = Held | Broken


def _tlc_jar() -> Path:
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


def _run_tlc(jar: Path, job: Job) -> Verdict:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(job.spec, work)
        (work / CODE_STEPS).write_text(job.steps, encoding="utf-8")
        head = job.config.read_text(encoding="utf-8").split("INVARIANTS")[0]
        (work / "run.cfg").write_text(
            f"{head}INVARIANTS {' '.join(job.promises)}\n", encoding="utf-8"
        )
        run = subprocess.run(
            # TLC unpacks its standard modules under fixed names into the temporary folder, so
            # runs that share one could read a module another is still writing.
            ["java", f"-Djava.io.tmpdir={tmp}", "-Xmx1g", "-XX:+UseSerialGC"]
            + ["-cp", str(jar), "tlc2.TLC"]
            + ["-workers", str(TLC_WORKERS), "-config", "run.cfg", job.spec.stem],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
            timeout=TLC_TIMEOUT_S,
        )
    broken = re.search(r"Invariant (\w+) is violated", run.stdout)
    if broken:
        states = re.split(r"^State \d+:.*$", run.stdout, flags=re.MULTILINE)[1:]
        return Broken(broken[1], tuple(states))
    if "No error has been found" not in run.stdout:
        raise CannotCheck(f"TLC stopped:\n{run.stdout[-3000:]}{run.stderr[-1000:]}")
    return Held(re.findall(r"(\d+) distinct states found", run.stdout)[-1])


def run_tlc(jobs: Iterable[Job]) -> list[Verdict]:
    """The verdict on each job, a few at a time, in the order of ``jobs``."""
    jar = _tlc_jar()
    with ThreadPoolExecutor(PARALLEL_TLC) as pool:
        return list(pool.map(lambda job: _run_tlc(jar, job), jobs))


def promises_in(config: Path) -> tuple[str, ...]:
    """The promises that ``config`` checks: the names after its INVARIANTS."""
    return tuple(config.read_text(encoding="utf-8").split("INVARIANTS")[1].split())


def by_process(state: str, variable: str) -> dict[str, str]:
    """The value of ``variable``, a function of the processes, in one of TLC's states."""
    body = re.search(rf"/\\ {variable} = \[(.*?)\](?=\n|$)", state, re.DOTALL)
    return dict(re.findall(r'(\w+) \|-> "?(\w+)"?', body[1])) if body else {}


def code_steps_module(definitions: dict[str, tuple[str, ...] | bool]) -> str:
    """The text of the CodeSteps module that gives each name its steps or its truth value."""

    def value(of: tuple[str, ...] | bool) -> str:
        if isinstance(of, bool):
            return f" {str(of).upper()}"
        return "\n    <<" + ",\n      ".join(f'"{step}"' for step in of) + ">>"

    return (
        "------------------------------ MODULE CodeSteps ------------------------------\n"
        "\\* Written by check.py --write-steps from the running code. Do not edit.\n"
        + "".join(f"{name} =={value(of)}\n" for name, of in definitions.items())
        + "=============================================================================\n"
    )


@dataclass(frozen=True, slots=True)
class CodeFacts:
    """What a check's test read from the running code: orders of steps, and yes-or-no findings."""

    steps: dict[str, tuple[str, ...]]
    findings: dict[str, bool]


def _parse_facts(document: dict[str, list[str] | bool]) -> CodeFacts:
    return CodeFacts(
        steps={name: tuple(value) for name, value in document.items() if isinstance(value, list)},
        findings={name: value for name, value in document.items() if isinstance(value, bool)},
    )


def read_from_code(repo: Path, test_file: Path) -> CodeFacts:
    """What ``test_file`` writes to VERIFY_STEPS_OUT when pytest runs it on the code of ``repo``."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "steps.json"
        command = [
            *("uv", "run", "--frozen", "python", "-m", "pytest"),
            *("-c", "pyproject.toml", "--rootdir", ".", "-p", "tests.conftest"),
            *("-p", "no:cacheprovider", "-n", "0", "-m", "", "-q"),
            str(test_file),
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
        return _parse_facts(json.loads(out.read_text(encoding="utf-8")))


def saved_steps_match(saved: Path, now: str, *, write: bool) -> bool:
    """Whether ``saved`` holds the steps read ``now``; with ``write``, make it so."""
    if write:
        saved.write_text(now, encoding="utf-8")
        print(f"wrote {saved}")
        return True
    if saved.exists() and saved.read_text(encoding="utf-8") == now:
        return True
    print("OUT OF DATE CodeSteps.tla does not hold the code's step order. Extracted now:")
    print(now)
    return False


def main(
    usage: str | None, check: Callable[[Path, bool], bool], self_test: Callable[[], bool]
) -> int:
    """Run one check's command line; ``check`` and ``self_test`` return whether all is well.

    ``check`` takes the checkout of the current directory and whether to save the steps.
    """
    options = set(sys.argv[1:])
    if options - {"--self-test", "--write-steps"}:
        print(usage)
        return _USAGE_ERROR
    try:
        if "--self-test" in options:
            return int(not self_test())
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        )
        return int(not check(Path(top.stdout.strip()), "--write-steps" in options))
    except (CannotCheck, OSError, subprocess.SubprocessError) as error:
        print(f"CANNOT CHECK {error}")
        return _USAGE_ERROR
