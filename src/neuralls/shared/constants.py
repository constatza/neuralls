"""Constants and configuration values for graph-cg project.

This module centralizes magic values used across the codebase to improve
maintainability and avoid duplication.
"""

from __future__ import annotations

from pathlib import Path

from neuralls.shared.types import MatrixNormType

# =============================================================================
# Exit Codes
# =============================================================================
EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_KEYBOARD_INTERRUPT = 130

# =============================================================================
# Default Paths
# =============================================================================
# Dynamically determine project root relative to this file (src/neuralls/constants.py)
# src/neuralls/shared/constants.py -> src/neuralls/shared -> src/neuralls -> src -> project_root
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# Default Experiment Config Filenames
EXP_MODEL_CONFIG_NAME = "model.toml"
EXP_DATA_CONFIG_NAME = "data.toml"
EXP_SOLVER_CONFIG_NAME = "solver.toml"

# =============================================================================
# CG Solver Defaults
# =============================================================================
DEFAULT_RTOL = 1e-6  # Relative tolerance for CG solves
DEFAULT_ATOL = 1e-14  # Absolute tolerance for convergence (in addition to relative tolerance)

# =============================================================================
# Comparison Reporting
# =============================================================================

MAX_TIMING_REPEATS = 10  # Cap on timed (and warm-up) executions per measured region

# Prediction diagnostic thresholds
PREDICTION_NORM_EPSILON = 1e-12  # Epsilon for safe division in prediction norm ratio

# FCG (Flexible Conjugate Gradient) Algorithm Parameters
DEFAULT_M_MAX = 20  # Maximum history length for truncated orthogonalization in FCG


# =============================================================================
# Data Generation Defaults
# =============================================================================
DEFAULT_NUM_SAMPLES = 6000

DEFAULT_WRITE_BATCH_SIZE = 1024

# Default seed and ratios for a dataset's pinned train/validation/test split
# (see composition/generation/split_pinning.py). A dataset config's `[split]`
# section overrides them; the split is a pure function of the dataset's
# matrix bindings and these values, so it is reproducible from the config alone.
DEFAULT_SPLIT_SEED = 20240521
DEFAULT_SPLIT_TEST_RATIO = 0.1
DEFAULT_SPLIT_VAL_RATIO = 0.1
# Name of the pinned split file written next to a dataset's manifest.
SPLIT_FILENAME = "split.json"
"""Rows generated and written per batch. Bounds the working set; does not change output."""

LF_NEWLINE = "\n"
"""The line ending of every rendered pipeline file, on every OS, so a Windows render matches a
POSIX one byte for byte."""

# Dataset artifacts (zarr dense format)
DATASET_MANIFEST_FILENAME = "manifest.json"
MATRIX_ZARR_DIRNAME = "matrix.zarr"
RHS_ZARR_FILENAME = "rhs.zarr"
SOLUTIONS_ZARR_FILENAME = "solutions.zarr"
PARAMETERS_ZARR_PREFIX = "parameters_"
"""Prefix for per-matrix parameters zarr dirs: ``parameters_0.zarr``, ``parameters_1.zarr``, …"""

# Strategy-specific iteration parameters
# These are now configured at the strategy level (not generation level):
# - DEFAULT_KRYLOV_ITERATIONS: Used by krylov strategy for Krylov subspace dimension
DEFAULT_KRYLOV_ITERATIONS = 15

DEFAULT_RANDOM_SEED = 42

# Uncertainty estimates in comparison reports
BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE_LEVEL = 0.95
# The solver's recursive residual and the independently recomputed true residual can drift apart
# by rounding; a true residual ten times the stopping level is a clear violation, not noise.
RESIDUAL_MISMATCH_FACTOR = 10.0
DEFAULT_SHUFFLE = True

# =============================================================================
# Comparison/Evaluation Defaults
# =============================================================================
DEFAULT_TEST_SAMPLE_INDEX = 0  # Which sample to extract for single-sample comparison tasks

# MLflow metric keys logged on every training/fit multirun sweep child (any
# job kind — dlkit hardcodes `duration_seconds=0.0` for every executor, so
# these are measured from outside dlkit at the sweep-orchestration boundary
# instead; see `composition/assignments/training_batch.py`). Diagnostic
# metrics on the training run itself — a comparison run's own `setup_cost`
# is now always freshly measured around every preconditioner's `.setup()`
# call (every `torchalg.Preconditioner` requires one), so it no longer reads
# these back as a historical charge-back the way an earlier design did.
TRAINING_CHILD_DURATION_METRIC_KEY = "training_child_duration_seconds"
TRAINING_CHILD_PEAK_MEMORY_METRIC_KEY = "training_child_peak_memory_bytes"


# =============================================================================
# Matrix Norm Types (for dataset metadata)
# =============================================================================
# Convenience aliases for backward compatibility
MATRIX_NORM_SPECTRAL = MatrixNormType.SPECTRAL.value
MATRIX_NORM_FROBENIUS = MatrixNormType.FROBENIUS.value
MATRIX_NORM_NUCLEAR = MatrixNormType.NUCLEAR.value
MATRIX_NORM_ONE = MatrixNormType.ONE.value
MATRIX_NORM_INF = MatrixNormType.INF.value

# Default matrix norm for dataset metadata
DEFAULT_MATRIX_NORM_TYPE = MatrixNormType.SPECTRAL


# =============================================================================
# File I/O
# =============================================================================
FILE_MODE_READ_BINARY = "rb"
FILE_MODE_WRITE_BINARY = "wb"
FILE_MODE_READ_TEXT = "r"
FILE_MODE_WRITE_TEXT = "w"
FILE_ENCODING_UTF8 = "utf-8"

# =============================================================================
# UI/Output Symbols
# =============================================================================
SYMBOL_SUCCESS = "✓"
SYMBOL_ERROR = "✗"
SYMBOL_ROCKET = "🚀"
SYMBOL_CHART = "📊"
SYMBOL_CHECKMARK = "✅"
SYMBOL_WARNING = "⚠️"

# =============================================================================
# Noise Analysis
# =============================================================================
NOISE_STRATEGY_NONE = "none"
DEFAULT_NOISE_LEVEL = 0.05
DEFAULT_NOISE_SEED = None

# =============================================================================
# Validation Thresholds
# =============================================================================
MIN_MATRIX_SIZE = 1
MIN_TOLERANCE = 1e-15
MAX_ITERATIONS_UPPER_LIMIT = 1_000_000

# =============================================================================
# Plot Settings
# =============================================================================
DEFAULT_PLOT_DPI = 150
DEFAULT_PLOT_FIGSIZE = (10, 6)
DEFAULT_PLOT_STYLE = "seaborn-v0_8-darkgrid"

DEFAULT_LABEL_ROTATION_DEG = 30.0
"""Rotation of report-figure method labels on the x axis; steep enough to fit long labels."""

MAX_LABEL_ROTATION_DEG = 90.0
"""Largest label rotation: vertical text. Beyond it labels would read upside down."""

DEFAULT_MIN_BOX_SAMPLES = 5
"""Fewest systems of a method for which a distribution figure draws a box; fewer are points only."""

DEFAULT_MIN_VIOLIN_SAMPLES = 30
"""Fewest systems of a method for which a distribution figure draws a violin density."""

# =============================================================================
# Comparison RHS masking
# =============================================================================
DEFAULT_RHS_MASK_DENSITY = 0.1
MAX_RHS_MASK_DENSITY = 0.5
MASK_STREAM_TAG = 0x4D41534B
"""Spawn key (ASCII "MASK") that separates the mask's random stream from the RHS draw's, both derived from one system seed."""

REGENERATE_DATASETS_COMMAND = "neuralls generate <case-config.toml>"
"""The command that rewrites every dataset of a case; it always writes, replacing an existing one."""

# =============================================================================
# Tracking namespace
# =============================================================================
PROJECT_NAME = "neuralls"
"""The project's namespace on a shared tracking server: every experiment name and every server
artifact location starts with it, so neuralls runs stay apart from other projects' runs."""

PROJECT_TAG = "neuralls.project"
"""Tag every run neuralls creates carries, holding `PROJECT_NAME`."""
