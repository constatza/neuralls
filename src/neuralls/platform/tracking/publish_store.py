"""The MLflow lookups publishing needs beside its writes: the experiment and an earlier publish."""

from __future__ import annotations

from dataclasses import dataclass

from mlflow.tracking import MlflowClient

from neuralls.platform.config.tracking_store import TrackingStore
from neuralls.platform.tracking.mlflow import ensure_experiment_on, quote_filter_value
from neuralls.shared.digest import Digest

REPORT_DIGEST_TAG = "neuralls.report_digest"
"""Session-run tag holding the content digest of the report directory it was published from."""

_FINISHED = "FINISHED"


@dataclass(frozen=True, slots=True)
class MlflowPublishStore:
    """Finds or creates experiments of ``store`` and finds sessions published into them.

    ``client`` is bound to ``store``; every lookup and creation goes through it.
    """

    store: TrackingStore
    client: MlflowClient

    def experiment(self, name: str) -> str:
        """The id of the experiment ``name``, created with the store's artifact location if new."""
        return ensure_experiment_on(self.client, name, self.store)

    def published_session(self, experiment_id: str, report_digest: Digest) -> str | None:
        """The finished session run published from the report of ``report_digest``, if any.

        A publish that failed part way left a failed session, which does not count: the
        report is published again.
        """
        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"attributes.status = '{_FINISHED}' and "
                f"tags.`{REPORT_DIGEST_TAG}` = '{quote_filter_value(report_digest)}'"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        return runs[0].info.run_id if runs else None
