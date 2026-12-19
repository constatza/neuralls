"""file:// URIs resolve to local paths through the shared resolver."""

from __future__ import annotations

from pathlib import Path

from dlkit.infrastructure.io import url_resolver

from neuralls.platform.config.resolution import resolve_local_path


def test_resolve_local_path_accepts_file_uri(tmp_path: Path) -> None:
    """file:// URIs round-trip through the shared local resolver."""
    expected = (tmp_path / "mlartifacts/run-1/artifacts").resolve()
    uri = url_resolver.build_uri(expected, scheme="file")

    resolved = resolve_local_path(uri, base_dir=tmp_path / "unrelated")

    assert resolved == expected
