from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuralls.platform.storage.text_files import write_checkout_text, write_share_text


@pytest.mark.parametrize("write", [write_checkout_text, write_share_text])
def test_an_out_is_written_as_utf8_with_lf_and_leaves_only_itself(
    tmp_path: Path, write: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "out.toml"
    path.write_bytes(b"old = 1\r\n")

    write(path, "κ = 2\nk = 3\n")

    assert (path.read_bytes(), sorted(tmp_path.iterdir())) == (
        "κ = 2\nk = 3\n".encode(),
        [path],
    )
