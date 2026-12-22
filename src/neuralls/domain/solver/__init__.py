"""Solver workflow models and comparison orchestration.

Solver and preconditioner algorithms are owned by :mod:`torchalg`. This package
keeps neuralls workflow DTOs, configuration models, validation helpers, and
comparison/reporting orchestration. It re-exports nothing: importing one of its
modules (training reads ``models.cost``) must not load the comparison code.
"""
