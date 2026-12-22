"""Test isolation for every test: per-test roots and environment, tempfile, figures, logging.

Fixtures shared across directories live in ``tests/shared_fixtures.py``; see its docstring for
why this conftest imports neither ``neuralls`` nor MLflow at module level.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.figure
import pytest
from loguru import logger

pytest_plugins = ("tests.io_guard",)

SHARED_FIXTURES_PLUGIN = "tests.shared_fixtures"


def _is_xdist_controller(config: pytest.Config) -> bool:
    """True in the pytest-xdist process that schedules tests on workers and runs none itself."""
    return not hasattr(config, "workerinput") and bool(getattr(config.option, "numprocesses", 0))


def pytest_configure(config: pytest.Config) -> None:
    """Register the shared fixtures on every process that runs tests."""
    if _is_xdist_controller(config):
        return
    config.pluginmanager.import_plugin(SHARED_FIXTURES_PLUGIN)


# Tests that draw figures directly (without a report entry point) must not open a GUI window.
matplotlib.use("Agg", force=True)


def _patch_dlkit_environment(
    runtime_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patch DLKit's imported environment singleton to the per-test root."""
    from dlkit.infrastructure.config.environment import env as dlkit_env

    monkeypatch.setattr(dlkit_env, "internal_dir", str(runtime_root / ".dlkit"), raising=False)


@pytest.fixture
def runtime_root(tmp_path: Path) -> Path:
    """Per-test runtime root for all generated artifacts."""
    return (tmp_path / "runtime").resolve()


@pytest.fixture
def output_root(runtime_root: Path) -> Path:
    """Per-test output root."""
    return runtime_root / "output"


@pytest.fixture
def processed_root(runtime_root: Path) -> Path:
    """Per-test processed data root."""
    return runtime_root / "processed"


@pytest.fixture
def figures_root(runtime_root: Path) -> Path:
    """Per-test figures root."""
    return runtime_root / "figures"


@pytest.fixture
def mlflow_tracking_dir(runtime_root: Path) -> Path:
    """Per-test MLflow tracking root."""
    return runtime_root / "mlruns"


@pytest.fixture
def mlflow_artifact_dir(runtime_root: Path) -> Path:
    """Per-test MLflow artifact root."""
    return runtime_root / "mlartifacts"


@pytest.fixture(autouse=True)
def isolate_default_paths_with_tmp_path(
    runtime_root: Path,
    output_root: Path,
    processed_root: Path,
    figures_root: Path,
    mlflow_tracking_dir: Path,
    mlflow_artifact_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect ambient defaults without creating files for pure tests."""
    env_map = {
        "NEURALLS_PROCESSED_DIR": str(processed_root),
        "NEURALLS_OUTPUT_DIR": str(output_root),
        # Force DLKit test artifacts away from repository-level tests/artifacts/.
        "DLKIT_TEST_MODE": "1",
        "DLKIT_TEST_ARTIFACT_ROOT": str(runtime_root / "dlkit_artifacts"),
        # Keep DLKit internals local to the test temp root.
        "DLKIT_ROOT_DIR": str(runtime_root),
        "DLKIT_INTERNAL_DIR": str(runtime_root / ".dlkit"),
    }
    monkeypatch.chdir(runtime_root.parent)
    for key, value in env_map.items():
        monkeypatch.setenv(key, value)
    # The shell's MLflow store would outrank every store a test configures.
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    from neuralls.shared import constants as neuralls_constants

    path_values = {
        "DEFAULT_OUTPUT_DIR": Path(env_map["NEURALLS_OUTPUT_DIR"]).resolve(),
        "DEFAULT_PROCESSED_DATA_DIR": Path(env_map["NEURALLS_PROCESSED_DIR"]).resolve(),
        "DEFAULT_FIGURES_DIR": figures_root.resolve(),
        "DEFAULT_MLRUNS_DIR": mlflow_tracking_dir.resolve(),
        "DEFAULT_MLARTIFACTS_DIR": mlflow_artifact_dir.resolve(),
    }
    for name, value in path_values.items():
        monkeypatch.setattr(neuralls_constants, name, value, raising=False)

    _patch_dlkit_environment(runtime_root, monkeypatch)


@pytest.fixture(autouse=True)
def redirect_tempfile_under_pytest_tmp(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Send library `tempfile` use (batch work roots, staging dirs) under pytest's managed tmp."""
    monkeypatch.setattr(
        tempfile, "tempdir", str(tmp_path_factory.mktemp("tempfile")), raising=False
    )


@pytest.fixture(autouse=True)
def skip_figure_encoding(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `Figure.savefig` a no-op for path targets: tests never encode image files.

    Figures and images are not test subjects, so a str/Path target is not rendered.
    Non-path targets (file-like buffers) still reach the original `savefig`.
    A test whose real MLflow store logs the figure path, or whose report directory copies
    it, opts in with `@pytest.mark.figure_placeholders`: the path then gets an empty
    placeholder file.
    """
    original = matplotlib.figure.Figure.savefig
    leave_placeholder = request.node.get_closest_marker("figure_placeholders") is not None

    def skip_path_targets(
        self: matplotlib.figure.Figure, fname: object, *args: object, **kwargs: object
    ) -> None:
        if isinstance(fname, str | Path):
            if leave_placeholder:
                Path(fname).touch()
            return
        original(self, fname, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", skip_path_targets)
    # Layout only positions artists for the encoded image; nothing asserts on it and it
    # dominates the cost of drawing a figure that is never written.
    monkeypatch.setattr(matplotlib.figure.Figure, "tight_layout", lambda self, *a, **k: None)


@pytest.fixture(scope="session", autouse=True)
def configure_logging():
    """Configure loguru to be safe against closed streams during cleanup."""

    def safe_sink(message):
        try:
            sys.stderr.write(message)
        except ValueError:
            pass  # Ignore "I/O operation on closed file"

    logger.remove()
    logger.add(safe_sink)
