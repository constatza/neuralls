"""In-memory ``PublishStore`` that finds earlier publishes among a recording writer's runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from neuralls.platform.tracking.publish_store import REPORT_DIGEST_TAG
from neuralls.shared.digest import Digest
from tests.fakes.run_writer import RecordingRunWriter


@dataclass(slots=True)
class RecordingPublishStore:
    """Experiments are named ``exp-1``, ``exp-2``, ... in the order they are first asked for."""

    writer: RecordingRunWriter
    experiments: list[str] = field(default_factory=list)

    def experiment(self, name: str) -> str:
        if name not in self.experiments:
            self.experiments.append(name)
        return f"exp-{self.experiments.index(name) + 1}"

    def published_session(self, experiment_id: str, report_digest: Digest) -> str | None:
        return next(
            (
                run_id
                for run_id, run in self.writer.runs.items()
                if run.experiment_id == experiment_id
                and run.status == "FINISHED"
                and run.tags.get(REPORT_DIGEST_TAG) == report_digest
            ),
            None,
        )
