"""Data generation for synthetic linear system datasets.

Strategies (normal, Krylov, residual and error traces, eigenvectors, archives) are mixed in
user-specified proportions. Import each module where it is used: this package re-exports
nothing, so a module that needs only a plan type (``plan.py``) does not load the strategies,
the runner or their numerical dependencies.

Modules:
    - plan, specs: the generation plan and dataset specs parsed from config
    - orchestration: the streamed workflow (``open_batch_stream``)
    - runner: the strategy registry and dispatcher (``run_generation``)
    - strategies: the strategies; importing the package registers every one with the runner,
      which ``strategy_rows`` and ``provenance``, the registry's readers, do

Usage:
    Build datasets through composition.generation.dataset_builder.build_dataset, which
    plans with open_batch_stream and writes batches as they are produced.
"""
