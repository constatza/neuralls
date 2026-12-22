"""Storing a training run's extra feature names as an MLflow run tag."""

from __future__ import annotations

from collections.abc import Iterable

from mlflow.tracking import MlflowClient

EXTRA_FEATURE_NAMES_TAG: str = "neuralls.extra_feature_names"


def log_extra_feature_names_tag(
    tracking_uri: str,
    run_id: str,
    extra_names: Iterable[str],
) -> None:
    """Log extra feature names as a run tag on an existing MLflow run.

    Args:
        tracking_uri: MLflow tracking URI.
        run_id: Existing MLflow run ID to tag.
        extra_names: Set of extra feature names declared in the model TOML.
    """
    client = MlflowClient(tracking_uri=tracking_uri)
    tag_value = ",".join(extra_names)
    client.set_tag(run_id, EXTRA_FEATURE_NAMES_TAG, tag_value)


__all__ = [
    "EXTRA_FEATURE_NAMES_TAG",
    "log_extra_feature_names_tag",
]
