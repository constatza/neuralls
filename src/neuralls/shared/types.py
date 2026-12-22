"""Shared domain types used across multiple neuralls subpackages.

Types placed here satisfy two criteria:
- They carry no domain logic (pure data / TypedDict / StrEnum)
- They are imported by more than one top-level subpackage

Moving cross-boundary types here prevents upward dependencies, e.g. io → generation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import Literal, NewType

import numpy as np
from scipy.sparse import csr_array

from neuralls.shared.digest import Digest

DatasetFormat = Literal["zarr", "npy", "hdf5"]
"""Supported dataset storage families for generated datasets."""

MatrixId = NewType("MatrixId", int)
"""A raw physical matrix index within a comparison dataset directory."""

MatrixSampleId = NewType("MatrixSampleId", int)
"""The id generation bound a matrix sample to (a dataset's ``matrix_sample_index`` value).

It names a matrix, not a storage position: a multi-matrix dataset stores one matrix copy per
row, so the same id occupies several stored rows. Used as the key of per-matrix scale factors.
"""

DatasetId = NewType("DatasetId", str)
"""A `[[datasets]]` registry id — a dataset reference, never a free-form label."""

AssignmentId = NewType("AssignmentId", str)
"""An `[[assignments]]` registry id: the dataset-and-job pairing a checkpoint ref may name."""

SystemId = NewType("SystemId", str)
"""A stable logical identifier for one matrix-and-RHS system."""

PreconditionerName = NewType("PreconditionerName", str)
"""A stable configured name for one preconditioner variant."""


@dataclass(frozen=True, slots=True)
class NoFitDataEvidence:
    """The method has no fit or training dataset."""


@dataclass(frozen=True, slots=True)
class InlineFitEvidence:
    """The method fits from a dataset during comparison setup."""


@dataclass(frozen=True, slots=True)
class VerifiedCheckpointDataEvidence:
    """A checkpoint's training dataset was verified against this digest."""

    digest: Digest


@dataclass(frozen=True, slots=True)
class UnavailableCheckpointDataEvidence:
    """A checkpoint has no verifiable single training dataset."""

    reason: str


type MethodDataEvidence = (
    NoFitDataEvidence
    | InlineFitEvidence
    | VerifiedCheckpointDataEvidence
    | UnavailableCheckpointDataEvidence
)

SessionRunId = NewType("SessionRunId", str)
"""The MLflow run id of one comparison session — never a method, report, or training run id."""

RunId = NewType("RunId", str)
"""The MLflow run id of one stored run (a method workload), as figure sources cite it."""

SetupEventId = NewType("SetupEventId", str)
"""A stable identity for one method setup against one matrix."""

GroupId = NewType("GroupId", str)
"""Rendered identity of one comparison group — used as a filename stem and an
MLflow key segment, so it is produced once from a structured key, never parsed."""

EntryRole = Literal["feature", "target"]
"""Runtime dataset entry roles understood by neuralls bridge code."""


class LayoutType(StrEnum):
    """Physical matrix layout in a generated dataset."""

    MANY_MATRICES = "many_matrices"
    BROADCAST_SINGLE = "broadcast_single"
    SHARED_PATTERN = "shared_pattern"
    """CSR samples that share one indptr/indices pattern; data is (N, nnz)."""


class MatrixFormat(StrEnum):
    """Storage format of a system matrix A.

    Selected by ``[output].matrix_format``; one format per dataset.
    """

    DENSE = "dense"
    CSR = "csr"


class SparsityPattern(StrEnum):
    """How CSR samples of one dataset relate to each other's sparsity pattern.

    Selected by ``[output].sparsity_pattern``; never inferred from the data.
    """

    SHARED = "shared"
    """One pattern for every sample: indptr and indices are stored once, data is (N, nnz)."""
    RAGGED = "ragged"
    """Each sample keeps its own pattern; accepts any matrices."""


class MatrixReplication(StrEnum):
    """How many copies of each CSR matrix a dataset stores; ``[output].matrix_replication``.

    Readers tell the two apart from the stored copy count and the rows' matrix ids, so
    either one reads back the same matrix for every row.
    """

    ONE_PER_BINDING = "one_per_binding"
    """Each distinct matrix id once, in the order the rows first reference it."""
    DUPLICATE_PER_SAMPLE = "duplicate_per_sample"
    """One copy per row (one copy in all when the source holds a single matrix)."""


SystemMatrix = np.ndarray | csr_array
"""A system matrix in either supported format: dense ndarray or CSR."""

type MatrixReader = Callable[[Path], SystemMatrix]
"""Reads one matrix file; the domain consumes it, ``platform/storage`` implements it."""


class MatrixNormType(StrEnum):
    """Matrix norm types for dataset metadata."""

    SPECTRAL = "spectral"
    FROBENIUS = "frobenius"
    NUCLEAR = "nuclear"
    ONE = "one"
    INF = "inf"


class InnerProductKind(StrEnum):
    """Inner product a POD basis is fitted in.

    ``ENERGY`` weighs the projection error with the train-fold mean matrix, so the
    basis minimizes the error in that matrix's energy norm instead of the Euclidean one.
    """

    EUCLIDEAN = "euclidean"
    ENERGY = "energy"


class RowKind(int, Enum):
    """Semantic category of a dataset row."""

    STANDARD = 0
    CG_INTERNAL = 1

    def __str__(self) -> str:
        """Return the lowercase name of the enum member."""
        return self.name.lower()


class ComparisonRhsSourceKind(StrEnum):
    """Supported RHS sources for comparison workflows."""

    GAUSSIAN = "gaussian"
    SINUSOIDAL = "sinusoidal"
    RAW_LHS = "raw_lhs"
    RAW_RHS = "raw_rhs"
    DATASET = "dataset"


class ComputeDevice(StrEnum):
    """Device type a phase (fit, setup, solve) ran on; `ComputeDevice(torch_device.type)` rejects unknown types."""

    CPU = "cpu"
    CUDA = "cuda"


FitDevice = ComputeDevice
"""Device a POD basis was fitted and timed on; independent of the solver and checkpoint devices."""


class FitDeviceSetting(StrEnum):
    """Configured choice of `FitDevice`: AUTO is CUDA when a GPU is visible, else CPU."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class CostProvenance(StrEnum):
    """Where a recorded stage cost's wall-clock number actually came from.

    A comparison run's generation/setup cost for a checkpoint- or
    dataset-backed preconditioner is either timed live or charged back from
    history. A cost that could not be charged back is not a provenance: it has
    no number at all (`domain.solver.models.cost.Unavailable`).
    """

    MEASURED = "measured"
    """Timed fresh, this run — the number is the real cost."""

    HISTORICAL = "historical"
    """Charged back from an earlier MLflow run or a dataset manifest — the
    number is the real cost, just not paid by this run."""


class PreconditionerFamily(StrEnum):
    """Plot-style grouping for preconditioner variants that share a config `type`.

    ``PreconditionerType.AMG`` covers classical AMG, POD coarsening and the learned
    local prolongator (POD-SA), and ``NEURAL``/``NEURAL_AMG`` are both "neural" for
    comparison-plot purposes — these names give those merged groups a real, checkable
    identity instead of ad hoc strings. Every other preconditioner type is
    already its own distinct group, so it uses its own `PreconditionerType`
    member directly rather than duplicating it here (see
    ``platform.config.models.preconditioner_family.preconditioner_family``).
    """

    AMG = "amg"
    POD = "pod"
    POD_SA = "pod_sa"
    NEURAL = "neural"

    def abbreviation(self) -> str:
        """Compact plot-legend base name for this family.

        Exhaustive ``match`` (no wildcard) so a future member forces a
        visible update here rather than silently falling through.

        Returns:
            str: e.g. ``"POD"``; a dataset-qualified POD method is renamed by its
                snapshot source (``domain/presentation/methods.py::qualify_method``).
                ``"POD-SA"`` is the learned local prolongator: pooled POD modes of each
                aggregate inside a smoothed-aggregation hierarchy, a different coarse
                space from a global POD basis, so it never shares the POD name.
        """
        match self:
            case PreconditionerFamily.AMG:
                return "AMG"
            case PreconditionerFamily.POD:
                return "POD"
            case PreconditionerFamily.POD_SA:
                return "POD-SA"
            case PreconditionerFamily.NEURAL:
                return "Neural"


class GenerationStrategyKind(StrEnum):
    """Canonical generation strategy identifiers used after config validation."""

    RANDOM = "random"
    NORMAL = "normal"
    KRYLOV = "krylov"
    RHS_ARCHIVE = "rhs_archive"
    SOLUTION_ARCHIVE = "solution_archive"
    VALIDATED_ARCHIVE = "validated_archive"
    SCALED_SOLUTIONS = "scaled_solutions"
    SPARSE_RHS = "sparse_rhs"
    RESIDUALS = "residuals"
    CG_ERRORS = "cg_errors"
    EIGENVECTOR_FORWARD = "eigenvector_forward"
    EIGENVECTOR_INVERSE = "eigenvector_inverse"
    GAUSSIAN_FORWARD = "gaussian_forward"
    GAUSSIAN_INVERSE = "gaussian_inverse"
    UNIFORM_FORWARD = "uniform_forward"
    UNIFORM_INVERSE = "uniform_inverse"
    CONSTANT_FORWARD = "constant_forward"
    CONSTANT_INVERSE = "constant_inverse"
    NEUTRAL_ONES = "neutral_ones"
    JACOBI_PROBES = "jacobi_probes"
    SINUSOIDAL_FIELD = "sinusoidal_field"


class EigenvectorSelection(StrEnum):
    """Which eigenvalues an eigenvector strategy draws its basis from."""

    SMALLEST = "smallest"
    LARGEST = "largest"
    RANDOM = "random"
