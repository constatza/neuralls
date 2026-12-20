"""Regression tests for log_extra_feature_names_tag declaration-order preservation.

Bug fixed: tag_value was built with ``sorted(extra_names)`` instead of
``",".join(extra_names)``, destroying positional ordering of feature names.
Since parameter files are stored as ``parameters_0.npy``, ``parameters_1.npy``
in declaration order, losing the order caused wrong arrays to be bound at
comparison time.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mlflow.tracking import MlflowClient
from tests.fakes.mlflow_client import FakeMlflowClient

from neuralls.platform.tracking.extra_features import (
    EXTRA_FEATURE_NAMES_TAG,
    fetch_extra_feature_names,
    log_extra_feature_names_tag,
)

_TRACKING_URI: str = "sqlite:///test.db"
_RUN_ID: str = "run-abc-123"


@pytest.mark.parametrize(
    ("names", "tag"),
    [
        (("zebra", "apple"), "zebra,apple"),
        (("apple", "zebra"), "apple,zebra"),
        (("only_one",), "only_one"),
        ((), ""),
    ],
    ids=["non-alphabetical", "alphabetical", "single", "empty"],
)
def test_names_round_trip_through_the_tag_in_declaration_order(
    names: tuple[str, ...], tag: str, tmp_path: Path
) -> None:
    """The tag joins names in declaration order and fetching splits them back.

    Regression: the old ``sorted()`` call turned ``("zebra", "apple")`` into
    ``"apple,zebra"``, binding the wrong ``parameters_<i>`` arrays.
    """
    log_client = MagicMock(spec=MlflowClient)
    with patch(
        "neuralls.platform.tracking.extra_features.MlflowClient",
        return_value=log_client,
    ):
        log_extra_feature_names_tag(_TRACKING_URI, _RUN_ID, names)
    log_client.set_tag.assert_called_once_with(_RUN_ID, EXTRA_FEATURE_NAMES_TAG, tag)

    fetch_client = FakeMlflowClient(artifact_root=tmp_path)
    run_id = fetch_client.add_run("training", checkpoints={}, tags={EXTRA_FEATURE_NAMES_TAG: tag})
    assert fetch_extra_feature_names(run_id, client=fetch_client) == names
