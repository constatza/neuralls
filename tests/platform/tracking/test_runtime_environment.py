"""The runtime environment is collected from the process and flattened to stable `env.*` params."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path

import pytest
import torch
from tests.environment_support import SESSION_ENVIRONMENT

from neuralls.domain.pipeline.machine import MachineFact, UnreportedMachineFactError
from neuralls.platform import installed_packages
from neuralls.platform.tracking import runtime_environment
from neuralls.platform.tracking.runtime_environment import (
    ENV_PARAM_PREFIX,
    collect_machine_facts,
    collect_runtime_environment,
    read_environment_params,
)
from neuralls.shared.runtime_environment import (
    RuntimeEnvironment,
    Unreported,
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
def logged_params() -> dict[str, str]:
    """The `env.*` params a session run logged for `SESSION_ENVIRONMENT`."""
    return {
        f"{ENV_PARAM_PREFIX}{key}": value
        for key, value in encode_environment(SESSION_ENVIRONMENT).items()
    }


@pytest.fixture
def pinned_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix every process-level fact the collector reads except the CPU model."""
    monkeypatch.setattr(runtime_environment.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(runtime_environment.torch, "get_num_threads", lambda: 6)
    monkeypatch.setattr(runtime_environment.torch, "__version__", "2.99.0")
    monkeypatch.setattr(runtime_environment.platform, "python_version", lambda: "3.14.1")
    monkeypatch.setattr(runtime_environment.platform, "processor", lambda: "")
    monkeypatch.setattr(installed_packages.metadata, "version", lambda name: "0.7.0")
    monkeypatch.setattr(runtime_environment, "_git_revision", lambda directory: "a" * 40)
    monkeypatch.setattr(runtime_environment, "_torchalg_revision", lambda: "b" * 40)


@pytest.mark.usefixtures("pinned_process")
def test_collects_the_cpu_environment(cpuinfo_file: Path) -> None:
    env = collect_runtime_environment(torch.device("cpu"), cpuinfo_path=cpuinfo_file)

    assert env == RuntimeEnvironment(
        device_name="cpu",
        cpu_model="Fixture CPU 9000 @ 3.2GHz",
        cpu_logical_count=12,
        torch_threads=6,
        torch_version="2.99.0",
        torchalg_version="0.7.0",
        python_version="3.14.1",
        revision="a" * 40,
        torchalg_revision="b" * 40,
    )


@pytest.mark.usefixtures("pinned_process")
def test_collects_the_cuda_device_name(cpuinfo_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runtime_environment.torch.cuda, "get_device_name", lambda device: "Fixture GPU"
    )

    env = collect_runtime_environment(torch.device("cuda"), cpuinfo_path=cpuinfo_file)

    assert env.device_name == "Fixture GPU"


@pytest.mark.usefixtures("pinned_process")
def test_cpu_model_falls_back_to_the_platform_processor(
    absent_cpuinfo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_environment.platform, "processor", lambda: "Fallback CPU")

    env = collect_runtime_environment(torch.device("cpu"), cpuinfo_path=absent_cpuinfo)

    assert env.cpu_model == "Fallback CPU"


@pytest.mark.usefixtures("pinned_process")
def test_collection_survives_every_unreported_fact(
    absent_cpuinfo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(runtime_environment.os, "cpu_count", lambda: None)
    monkeypatch.setattr(installed_packages.metadata, "version", missing)

    env = collect_runtime_environment(torch.device("cpu"), cpuinfo_path=absent_cpuinfo)

    assert (env.cpu_model, env.cpu_logical_count, env.torchalg_version) == (
        Unreported.UNKNOWN,
        Unreported.UNKNOWN,
        Unreported.UNKNOWN,
    )


def test_the_logged_params_read_back_as_the_environment(logged_params: dict[str, str]) -> None:
    assert read_environment_params(logged_params) == SESSION_ENVIRONMENT


def test_a_session_that_logged_no_environment_reads_back_as_unreported() -> None:
    env = read_environment_params({"unrelated": "value"})

    assert env == RuntimeEnvironment(*(Unreported.UNKNOWN,) * 9)


def test_a_session_logged_before_revisions_were_recorded_reports_them_unknown(
    logged_params: dict[str, str],
) -> None:
    params = {key: value for key, value in logged_params.items() if "revision" not in key}

    env = read_environment_params(params)

    assert (env.revision, env.torchalg_revision, env.device_name) == (
        Unreported.UNKNOWN,
        Unreported.UNKNOWN,
        "cpu",
    )


@pytest.mark.usefixtures("pinned_process")
def test_a_machine_fact_the_platform_does_not_report_is_an_error(
    cpuinfo_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime_environment.platform, "node", lambda: "")

    with pytest.raises(UnreportedMachineFactError) as raised:
        collect_machine_facts(torch.device("cpu"), 1, cpuinfo_path=cpuinfo_file)

    assert raised.value.fact is MachineFact.HOST
