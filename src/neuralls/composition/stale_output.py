"""An out made from inputs that are no longer the current ones, and the stage that must write it again.

Compare, eval and the report raise it from inside a stage's work, so this module is in their code
closures. It says which stage by the experiment, the operation and the subject alone; where that
stage's ``dvc.yaml`` lies and how DVC runs it again is the pipeline's knowledge
(`composition/pipeline/rerun.py`), which the CLI adds to the message. An edit to the pipeline's
layout therefore reruns no timed stage.
"""

from __future__ import annotations

from dataclasses import dataclass

from neuralls.domain.pipeline.operation import OperationName
from neuralls.platform.config.case_path import CaseConfigKey


@dataclass(frozen=True, slots=True)
class ExperimentStage:
    """One stage of an experiment, by what it does.

    Attributes:
        key: The experiment.
        operation: The stage's operation.
        subject: What it runs the operation on: an assignment or a method.
    """

    key: CaseConfigKey
    operation: OperationName
    subject: str

    def __str__(self) -> str:
        """``<case>/<config>: <operation> <subject>``."""
        return f"{self.key}: {self.operation.value} {self.subject}"


class StaleOutputError(ValueError):
    """An out that is not of its current inputs. DVC may call the stage that wrote it up to date.

    Attributes:
        stage: The stage whose forced rerun replaces the out.
    """

    stage: ExperimentStage
