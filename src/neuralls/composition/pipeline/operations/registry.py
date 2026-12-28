"""Every operation, in the order their stages are rendered.

Only the render and ``neuralls stage`` import this module: it reaches every operation, so a
module that imported it would put all of them into its code closure.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from neuralls.composition.pipeline.operations import (
    compare,
    dataset,
    family,
    report,
    scaling,
    train,
)
from neuralls.composition.pipeline.operations.contract import (
    DataOperation,
    ExperimentOperation,
    Operation,
)
from neuralls.domain.pipeline.operation import OperationName

DATA_OPERATIONS: Final[tuple[DataOperation, ...]] = (family.OPERATION, dataset.OPERATION)
EXPERIMENT_OPERATIONS: Final[tuple[ExperimentOperation, ...]] = (
    train.OPERATION,
    compare.OPERATION,
    report.OPERATION,
    scaling.OPERATION,
)
KINDS: Final[Mapping[OperationName, Operation]] = {
    operation.name: operation for operation in (*DATA_OPERATIONS, *EXPERIMENT_OPERATIONS)
}
"""Each operation by the name a unit's ``operation`` key gives it."""
