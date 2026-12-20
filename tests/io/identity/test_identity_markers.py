"""Identity markers on config models: coverage walk and digest behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuralls.shared.digest import canonical_digest
from tests.io.identity.conftest import DataConfigFactory


def test_data_config_digest_stable(make_identity_data_config: DataConfigFactory) -> None:
    assert canonical_digest(make_identity_data_config()) == canonical_digest(
        make_identity_data_config()
    )


@pytest.mark.parametrize("override", [{"seed": 1}, {"samples": 9}], ids=lambda o: next(iter(o)))
def test_data_config_digest_changes_on_identity_field(
    make_identity_data_config: DataConfigFactory, override: dict[str, object]
) -> None:
    assert canonical_digest(make_identity_data_config()) != canonical_digest(
        make_identity_data_config(**override)
    )


def test_data_config_digest_ignores_cosmetic(
    make_identity_data_config: DataConfigFactory,
) -> None:
    base = canonical_digest(make_identity_data_config())
    assert base == canonical_digest(make_identity_data_config(dataset_id="renamed"))
    assert base == canonical_digest(make_identity_data_config(data_dir=Path("workspace/elsewhere")))
