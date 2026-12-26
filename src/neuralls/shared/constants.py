"""Constants and configuration values for graph-cg project.

This module centralizes magic values used across the codebase to improve
maintainability and avoid duplication.
"""

from __future__ import annotations

from pathlib import Path

# =============================================================================
# Exit Codes
# =============================================================================
EXIT_FAILURE = 1

# =============================================================================
# Default Paths
# =============================================================================
# Dynamically determine project root relative to this file (src/neuralls/constants.py)
# src/neuralls/shared/constants.py -> src/neuralls/shared -> src/neuralls -> src -> project_root
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# =============================================================================
# CG Solver Defaults
# =============================================================================
DEFAULT_RTOL = 1e-6  # Relative tolerance for CG solves
DEFAULT_ATOL = 1e-14  # Absolute tolerance for convergence (in addition to relative tolerance)

# =============================================================================
# Comparison Reporting
# =============================================================================

MAX_TIMING_REPEATS = 10  # Cap on timed (and warm-up) executions per measured region

# FCG (Flexible Conjugate Gradient) Algorithm Parameters
DEFAULT_M_MAX = 20  # Maximum history length for truncated orthogonalization in FCG

# =============================================================================
# Data Generation Defaults
# =============================================================================

DEFAULT_WRITE_BATCH_SIZE = 1024
"""Rows generated and written per batch. Bounds the working set; does not change output."""

# Default seed and ratios for a dataset's pinned train/validation/test split
# (see composition/generation/split_pinning.py). A dataset config's `[split]`
# section overrides them; the split is a pure function of the dataset's
# matrix bindings and these values, so it is reproducible from the config alone.
DEFAULT_SPLIT_SEED = 20240521
DEFAULT_SPLIT_TEST_RATIO = 0.1
DEFAULT_SPLIT_VAL_RATIO = 0.1
# Name of the pinned split file written next to a dataset's manifest.
SPLIT_FILENAME = "split.json"

LF_NEWLINE = "\n"
"""The line ending of every rendered pipeline file, on every OS, so a Windows render matches a
POSIX one byte for byte."""

# Dataset artifacts (zarr dense format)
DATASET_MANIFEST_FILENAME = "manifest.json"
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
DEFAULT_SHUFFLE = True

# =============================================================================
# Validation Thresholds
# =============================================================================
MIN_TOLERANCE = 1e-15
MAX_ITERATIONS_UPPER_LIMIT = 1_000_000

# =============================================================================
# Plot Settings
# =============================================================================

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

REGENERATE_DATASETS_COMMAND = "neuralls run -f -s data:dataset-<id>"
"""The command that writes one dataset again, even one DVC calls up to date."""

# =============================================================================
# Tracking namespace
# =============================================================================
PROJECT_NAME = "neuralls"
"""The project's namespace on a shared tracking server: every experiment name and every server
artifact location starts with it, so neuralls runs stay apart from other projects' runs."""

PROJECT_TAG = "neuralls.project"
"""Tag every run neuralls creates carries, holding `PROJECT_NAME`."""
