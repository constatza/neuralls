"""The runtime environment is collected from the process and read back from its string fields."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path, PurePosixPath

import pytest
import torch
from tests.environment_support import SESSION_ENVIRONMENT

from neuralls.domain.pipeline.machine import MachineFact, UnreportedMachineFactError
from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform import installed_packages
from neuralls.platform.tracking import runtime_environment
from neuralls.platform.tracking.runtime_environment import (
    GitCommandError,
    collect_machine_facts,
    collect_runtime_environment,
    lock_commit,
)
from neuralls.shared.runtime_environment import (
    CleanRevision,
    EnvironmentCountError,
    EnvironmentFieldsError,
    MachineEnvironment,
    RuntimeEnvironment,
    Unreported,
    decode_environment,
    encode_environment,
)

CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: Fixture CPU 9000 @ 3.2GHz
processor\t: 1
model name\t: Fixture CPU 9000 @ 3.2GHz
"""


@pytest.fixture
def cpuinfo_file(tmp_path: Path) -> Path:
    path = tmp_path / "cpuinfo"
    path.write_text(CPUINFO, encoding="utf-8")
    return path


@pytest.fixture
def absent_cpuinfo(tmp_path: Path) -> Path:
    return tmp_path / "no-cpuinfo"


@pytest.fixture
def encoded() -> dict[str, str]:
    """The fields a result directory's ``environment.toml`` holds for `SESSION_ENVIRONMENT`."""
    return encode_environment(SESSION_ENVIRONMENT)


@pytest.fixture
def pinned_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix every process-level fact the collector reads except the CPU model."""
    monkeypatch.setattr(runtime_environment.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(runtime_environment.torch, "get_num_threads", lambda: 6)
    monkeypatch.setattr(runtime_environment.torch, "__version__", "2.99.0")
    monkeypatch.setattr(runtime_environment.platform, "python_version", lambda: "3.14.1")
    monkeypatch.setattr(runtime_environment.platform, "processor", lambda: "")
    monkeypatch.setattr(runtime_environment.platform, "node", lambda: "fixture-host")
    monkeypatch.setattr(installed_packages.metadata, "version", lambda name: "0.7.0")
    monkeypatch.setattr(
        runtime_environment, "checkout_revision", lambda directory: CleanRevision("a" * 40)
    )
    monkeypatch.setattr(runtime_environment, "_torchalg_revision", lambda: "b" * 40)


@pytest.mark.usefixtures("pinned_process")
def test_collects_the_cpu_environment(cpuinfo_file: Path) -> None:
    env = collect_runtime_environment(torch.device("cpu"), cpuinfo_path=cpuinfo_file)

    assert env == RuntimeEnvironment(
        MachineEnvironment(
            host="fixture-host",
            device_name="cpu",
            cpu_model="Fixture CPU 9000 @ 3.2GHz",
            cpu_logical_count=12,
            torch_threads=6,
            torch_version="2.99.0",
            torchalg_version="0.7.0",
            python_version="3.14.1",
            torchalg_revision="b" * 40,
        ),
        revision=CleanRevision("a" * 40),
    )


@pytest.mark.usefixtures("pinned_process")
def test_collects_the_cuda_device_name(cpuinfo_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runtime_environment.torch.cuda, "get_device_name", lambda device: "Fixture GPU"
    )

    env = collect_runtime_environment(torch.device("cuda"), cpuinfo_path=cpuinfo_file)

    assert env.machine.device_name == "Fixture GPU"


@pytest.mark.usefixtures("pinned_process")
def test_cpu_model_falls_back_to_the_platform_processor(
    absent_cpuinfo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_environment.platform, "processor", lambda: "Fallback CPU")

    env = collect_runtime_environment(torch.device("cpu"), cpuinfo_path=absent_cpuinfo)

    assert env.machine.cpu_model == "Fallback CPU"


@pytest.mark.usefixtures("pinned_process")
def test_collection_survives_every_unreported_fact(
    absent_cpuinfo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(runtime_environment.os, "cpu_count", lambda: None)
    monkeypatch.setattr(installed_packages.metadata, "version", missing)

    env = collect_runtime_environment(torch.device("cpu"), cpuinfo_path=absent_cpuinfo)

    machine = env.machine
    assert (machine.cpu_model, machine.cpu_logical_count, machine.torchalg_version) == (
        Unreported.UNKNOWN,
        Unreported.UNKNOWN,
        Unreported.UNKNOWN,
    )


def test_the_encoded_fields_read_back_as_the_environment(encoded: dict[str, str]) -> None:
    assert decode_environment(encoded) == SESSION_ENVIRONMENT


def test_only_an_explicit_unknown_reads_back_as_unreported(encoded: dict[str, str]) -> None:
    env = decode_environment({**encoded, "host": "unknown", "cpu_logical_count": "unknown"})

    assert (env.machine.host, env.machine.cpu_logical_count) == (
        Unreported.UNKNOWN,
        Unreported.UNKNOWN,
    )


@pytest.mark.parametrize(
    ("dropped", "added", "missing", "unexpected"),
    [
        ("host", {}, {"host"}, set()),
        ("revision", {"hostname": "x"}, {"revision"}, {"hostname"}),
    ],
    ids=["missing", "missing-and-unexpected"],
)
def test_fields_other_than_the_codecs_are_refused(
    encoded: dict[str, str],
    dropped: str,
    added: dict[str, str],
    missing: set[str],
    unexpected: set[str],
) -> None:
    fields = {key: value for key, value in encoded.items() if key != dropped} | added

    with pytest.raises(EnvironmentFieldsError) as raised:
        decode_environment(fields)

    assert (raised.value.missing, raised.value.unexpected) == (missing, unexpected)


def test_a_malformed_count_is_refused(encoded: dict[str, str]) -> None:
    with pytest.raises(EnvironmentCountError) as raised:
        decode_environment({**encoded, "torch_threads": "six"})

    assert (raised.value.key, raised.value.text) == ("torch_threads", "six")


@pytest.mark.usefixtures("pinned_process")
def test_a_machine_fact_the_platform_does_not_report_is_an_error(
    cpuinfo_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_environment.platform, "node", lambda: "")

    with pytest.raises(UnreportedMachineFactError) as raised:
        collect_machine_facts(torch.device("cpu"), 1, cpuinfo_path=cpuinfo_file)

    assert raised.value.fact is MachineFact.HOST


LOCKS = (
    RepoPath(PurePosixPath("pipeline/experiments/a/b/dvc.lock")),
    RepoPath(PurePosixPath("pipeline/data/dvc.lock")),
)


def test_a_lock_commit_git_cannot_read_is_an_error(tmp_path: Path) -> None:
    """Outside a git checkout publish names no commit: git's failure is raised, never unknown."""
    with pytest.raises(GitCommandError) as error:
        lock_commit(tmp_path, *LOCKS)

    assert error.value.command == ("ls-files", "--", *(lock.render() for lock in LOCKS))
