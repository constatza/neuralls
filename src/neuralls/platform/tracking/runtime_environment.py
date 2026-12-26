"""Collect the execution environment every timing of a compare method depends on.

The facts are constant for one method's process, so its result directory records them once in
``environment.toml``, never per row or in a parquet table (see `shared.runtime_environment`).
The machine facts a pipeline stage is keyed on are collected here too.
"""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

import torch
from loguru import logger

from neuralls.domain.pipeline.machine import MachineFact, MachineFacts, UnreportedMachineFactError
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.domain.pipeline.revision import (
    LockCommit,
    checkout_revision_of,
    lock_commit_of,
)
from neuralls.platform.installed_packages import installed_commit, installed_version
from neuralls.shared.runtime_environment import (
    CheckoutRevision,
    MachineEnvironment,
    RuntimeEnvironment,
    Unreported,
)

TORCHALG_DISTRIBUTION = "torchalg"
"""Name of the installed distribution whose version is recorded."""

CPUINFO_PATH = Path("/proc/cpuinfo")
"""Linux source of the CPU model string; `platform.processor()` only names the architecture there."""

CPUINFO_MODEL_KEY = "model name"
"""Key of the CPU model line in `/proc/cpuinfo`."""

CPU_DEVICE_NAME = "cpu"
"""Device name recorded when the solves run on the CPU."""

PACKAGE_DIRECTORY = Path(__file__).resolve().parent
"""A directory inside the neuralls checkout, where its git revision is read."""

GIT_TIMEOUT_SECONDS = 10
"""Upper bound on each git call that reads the checkout revision."""

_UNTRACKED_FILES = "--untracked-files=normal"


def _cpuinfo_model(cpuinfo_path: Path) -> str | Unreported:
    """The first `model name` line of a cpuinfo file, or `Unreported` when there is none."""
    try:
        lines = cpuinfo_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return Unreported.UNKNOWN
    for line in lines:
        key, separator, value = line.partition(":")
        if separator and key.strip() == CPUINFO_MODEL_KEY and value.strip():
            return value.strip()
    return Unreported.UNKNOWN


def _cpu_model(cpuinfo_path: Path) -> str | Unreported:
    """The CPU model: cpuinfo where it exists, else `platform.processor()`, else `Unreported`."""
    from_cpuinfo = _cpuinfo_model(cpuinfo_path)
    if from_cpuinfo is not Unreported.UNKNOWN:
        return from_cpuinfo
    return platform.processor().strip() or Unreported.UNKNOWN


def _torchalg_version() -> str | Unreported:
    """The installed `torchalg` version, or `Unreported` when it is not an installed distribution."""
    return installed_version(TORCHALG_DISTRIBUTION) or Unreported.UNKNOWN


class GitCommandError(RuntimeError):
    """A git command that could not run or exited non-zero.

    Attributes:
        command: The git arguments, after ``git -C <directory>``.
        detail: What git wrote to stderr, or why it could not run.
    """

    def __init__(self, command: tuple[str, ...], detail: str) -> None:
        self.command = command
        self.detail = detail
        super().__init__(f"git {' '.join(command)} failed: {detail}")


def _git_lines(directory: Path, *args: str) -> tuple[str, ...]:
    """The lines ``git -C directory <args>`` prints.

    Raises:
        GitCommandError: git cannot run, times out or exits non-zero; carries its stderr.
    """
    try:
        done = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            encoding="utf-8",
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GitCommandError(args, str(error)) from error
    if done.returncode != 0:
        raise GitCommandError(args, f"exit {done.returncode}: {done.stderr.strip()}")
    return tuple(done.stdout.splitlines())


def _head(directory: Path) -> str:
    match _git_lines(directory, "rev-parse", "HEAD"):
        case (head,):
            return head.strip()
        case printed:
            raise GitCommandError(("rev-parse", "HEAD"), f"printed {printed!r}, not one commit")


def checkout_revision(directory: Path) -> CheckoutRevision:
    """The commit of the checkout containing ``directory``, dirty after a code change.

    Which changes count is `checkout_revision_of`'s rule: the run branch's lock and stage outs
    never mark a revision dirty. Untracked files are listed whatever ``status.showUntrackedFiles``
    says, so a new source file marks the revision dirty.

    Raises:
        GitCommandError: A git command failed.
    """
    porcelain = _git_lines(directory, "status", "--porcelain", _UNTRACKED_FILES)
    return checkout_revision_of(_head(directory), porcelain)


def lock_commit(checkout: Path, experiment_lock: RepoPath, data_lock: RepoPath) -> LockCommit:
    """Which commit's locks the results of one experiment in ``checkout`` are recorded in.

    Raises:
        GitCommandError: A git command failed.
    """
    locks = (experiment_lock.render(), data_lock.render())
    tracked = _git_lines(checkout, "ls-files", "--", *locks)
    status = _git_lines(checkout, "status", "--porcelain", _UNTRACKED_FILES, "--", *locks)
    return lock_commit_of(_head(checkout), experiment_lock.path, tracked, status)


def _torchalg_revision() -> str | Unreported:
    """The git commit `torchalg` was installed from, or `Unreported` when it was not a VCS install."""
    return installed_commit(TORCHALG_DISTRIBUTION) or Unreported.UNKNOWN


def neuralls_revision() -> CheckoutRevision | Unreported:
    """The git revision of the running neuralls checkout, as a method's environment records it.

    `Unreported` when git fails, with one warning carrying git's error: an environment records
    what it could read.
    """
    try:
        return checkout_revision(PACKAGE_DIRECTORY)
    except GitCommandError as error:
        logger.warning("The neuralls revision is unreported: {}", error)
        return Unreported.UNKNOWN


def _device_name(device: torch.device) -> str:
    """The CUDA device name, or `CPU_DEVICE_NAME` for any non-CUDA device."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return CPU_DEVICE_NAME


def collect_runtime_environment(
    device: torch.device, *, cpuinfo_path: Path = CPUINFO_PATH
) -> RuntimeEnvironment:
    """Read the environment of the running process; never raises for an unreported fact.

    Args:
        device: Device the method's solves run on.
        cpuinfo_path: Linux cpuinfo file to read the CPU model from.
    """
    machine = MachineEnvironment(
        host=platform.node() or Unreported.UNKNOWN,
        device_name=_device_name(device),
        cpu_model=_cpu_model(cpuinfo_path),
        cpu_logical_count=os.cpu_count() or Unreported.UNKNOWN,
        torch_threads=torch.get_num_threads(),
        torch_version=torch.__version__,
        torchalg_version=_torchalg_version(),
        python_version=platform.python_version(),
        torchalg_revision=_torchalg_revision(),
    )
    return RuntimeEnvironment(machine, neuralls_revision())


def _reported[T](fact: MachineFact, value: T | Unreported) -> T:
    """``value``, unless the platform left ``fact`` unreported.

    Raises:
        UnreportedMachineFactError: ``value`` is `Unreported`.
    """
    match value:
        case Unreported():
            raise UnreportedMachineFactError(fact)
        case _:
            return value


def collect_machine_facts(
    device: torch.device, threads: int, *, cpuinfo_path: Path = CPUINFO_PATH
) -> MachineFacts:
    """The facts of this machine a pipeline stage's timings depend on.

    The same readers as `collect_runtime_environment`, without the code revision and the
    library versions, which a stage's code and runtime-version deps already cover. Unlike a
    method's environment, which records what it could read, a machine's facts key every
    timing it takes, so none may be unknown.

    Args:
        device: Device the machine's timed stages run on.
        threads: Threads every stage runs with.
        cpuinfo_path: Linux cpuinfo file to read the CPU model from.

    Raises:
        UnreportedMachineFactError: The platform reports no host name, CPU model or CPU count.
    """
    return MachineFacts(
        host=_reported(MachineFact.HOST, platform.node() or Unreported.UNKNOWN),
        cpu_model=_reported(MachineFact.CPU_MODEL, _cpu_model(cpuinfo_path)),
        cpu_logical_count=_reported(
            MachineFact.CPU_LOGICAL_COUNT, os.cpu_count() or Unreported.UNKNOWN
        ),
        threads=threads,
        device=_device_name(device),
    )
