# Composition Module

The composition package owns wiring and config-driven assembly.

## Package Map

- `assignments/`: registry loading, assignment wiring, training, eval, comparison, inference. Training is `training_batch.py` (reuse check and the dlkit multirun sweep) plus `training_metric_report.py` (`write_metric_report`, the sweep's aggregate bar chart and label map uploaded to MLflow). Evaluation is three modules: `evaluation_prepare.py` (`prepare_eval_run_specs` and the `PreparedEvaluation` family: case and assignments to dlkit run specs), `evaluation.py` (`EvaluationRunResult`, `EvaluationBatchResult`, the sweep, child finalization and `eval_batch`) and `evaluation_metric_report.py` (`write_eval_metric_report`). Comparison is a pipeline of modules: `comparison_topology.py` (`ComparisonTopology`, `resolve_comparison_topology`, which takes the loaded `CaseConfig` and so never reads the case file itself, `failure_boundary`, shared with the report workflow), `comparison_resolution.py` (assignment-derived specs, checkpoint resolution and digests), `comparison_prepared.py` (`PreparedComparisonExecution`, `PreparedComparisonBatch`, `partition_pending`), `comparison_prepare.py` (per-entry validation, resolution and presentation), `comparison_schedule.py` (method -> matrix -> RHS schedule, input loading, session reuse check), `comparison_execute.py` (method runs, outcome projection, batch-level sink inputs), and `comparison_batch.py`, whose `run_comparison_batch(path, ...)` loads the case config from disk and delegates to `run_loaded_comparison_batch(case_cfg, path, ...)`, the thin orchestrator that opens the session run; `case_pipeline` and tests that hold an in-memory `CaseConfig` call the loaded variant directly, so the case file is read once per command
- `comparison/`: single-run comparison assembly around application/domain logic
- `generation/`: config-driven dataset orchestration, dataset persistence wiring, and default services (`default_services.py` holds the final-iterate CG solver and `FS_ARCHIVE_SOURCE`, the production `ArchiveSource` that `domain/generation` reads archive files through; each streamed generation run wraps it in its own `CachingArchiveSource`). `family_generation.py::generate_family(config)` builds and writes every member of a family config, replacing existing files, and returns the written paths in order. A dataset's generation takes every source path from `pipeline/inputs.py::dataset_inputs` (`DataGenerationContext.inputs`): the matrices, parameter files, solution bindings and RHS stream, and each archive strategy's files (its own glob, else the generation-level or `[source]` fallback), so it reads exactly what its stage declares
- `pipeline/`: the DVC pipeline's stage inputs and render rules. `inputs.py` holds one resolver per stage kind, `family_inputs(config)` (`FamilyInputs`: no file, members are built from the unit's seeds) and `dataset_inputs(config)` (`DatasetInputs`: each source a `domain/generation/sample_ids.py::SourcePath`, `GlobPath` or `FilePath`; `paths` lists every file and glob literal root once, absolute under sentinel roots at render and the machine's roots at run time; no `[source] matrix_path` is `MissingMatrixSourceError(dataset_id)`). `rules.py::require_hdf5(config)` raises `NonHdf5DatasetError(dataset_id, dataset_format)` for a dataset not stored as HDF5, since a dataset stage's outs are the fixed files `dataset.h5`, `split.json` and `manifest.json`
- `inference/`: inference data-loading composition helpers
- `pipeline/`: DVC pipeline assembly; `code_closure.py` (a stage's code deps: the `ast` import closure of its entry modules, one docstring-free `ast.dump` digest per module) and `runtime_versions.py` (runtime package pins from `uv.lock`, a git package by commit); see `pipeline/README.md`
- `preconditioners/`: config-to-`torchalg` preconditioner factory wiring; one `(PreconditionerType, MatrixFormat)` table selects the dense or sparse CSR builder (Identity, Jacobi, ILU, IC0, AMG, ADAPTIVE_SA_AMG, BOOTSTRAP_AMG, NeuralAMG, Neural)
- `solvers/`: config/workflow-to-`torchalg` solver runner adapters; `solve_pcg_block` accepts a dense ndarray or a `csr_array`, converts CSR once per block of right-hand sides into a sparse CSR tensor and solves the block in one torchalg `BatchedPCGSolver().solve` call, in the generating process, keeping only the final iterate
- `tracking/`: tracking tag and run-spec assembly; `tracking/services.py` holds the `TrackingServices` port (clients, identity stores, artifact lease managers, comparison runs) and the `MLFLOW_TRACKING` default; `tracking/comparison_runs.py` holds the `ComparisonRuns` port (`session` yields a `SessionRun`, whose `method_run` yields a `MethodRun`; each run carries its own `failures` sink)

## Semantic Difference

Composition is the only layer allowed to know both the abstract workflow shape
and the concrete adapter set needed to run it. If a module mostly wires config
models, ports, and runtime collaborators together, it belongs here. If it
starts doing reusable numerical work, it belongs in `domain`. If it starts
owning concrete IO or MLflow mechanics, that code belongs in `platform`.

Comparison references are explicit configuration that only the report reads. The case
`[comparison_baseline].reference_preconditioner` parses into `CaseConfig.report`
(`ReportSettings`) and is the reference of every entry; no entry overrides it. Compare
never reads it, so it is in no comparison identity and a reference that names no compared
method never stops a compare batch. The report resolves it on each system from the
session's method runs (`postprocessing/report_inputs.py::system_references`): a reference
that names no method child of the session, whatever its status, raises
`ReferenceNotInSessionError` with the session's method names. On a system planned by a
FINISHED method run of the reference it is the `ConfiguredReference` (a setup failure or
divergence there only censors its pairs); otherwise it is `ReferenceUnavailable` with a
typed cause, `ReferenceRunFailed(run_id)` when the reference's method child did not finish
(`platform/tracking/session_artifacts.py::session_unfinished_method_runs`) or
`ReferenceNotRun` when its finished run never planned the system (a skip while compare
resolved it reads this way, its cause only in the compare log). A report group with one
unavailable system is unavailable as a whole, and no fallback is chosen from observed
outcomes. Paired outputs (`speed_ratio_summary` over a group's observations, on
the online time per pair) use the reference/method speed ratio;
performance profiles still normalize independently by the fastest method on
each problem.

Comparison figures are planned with typed metadata before drawing. Titles name
the timing quantity and unit of analysis (for example `Amortized Online Time per System`
and `Solve-only Workload Total`),
while each figure's card (`<stem>.toml`, uploaded beside the figure's PNG file into the run of the figure's
scope) carries report scope, counts, actual dataset/recipe membership and weights, solver
tolerances, iteration and normalization settings, repeat policy, reference/failure semantics, the metric, population and statistic drawn, the evidence under the numbers (the bootstrap interval where one is drawn, else why none is (too few matrices, or a statistic that never draws one), the RHS counts that share a matrix's setup on online metrics, per-method outcome counts, and timing spread with a warning when each solve was timed once),
the methods drawn and the stored method runs and artifacts the figure came from; group figures also get a same-stem `.parquet` of the frame the figure draws, of the kind its recipe names (a per-method summary, a curve's points, per-system pairs, speed-ratio statistics or workload totals). Method-child
residual and energy figures use unique method-qualified names; system figures keep short stems
because a stem only needs to be unique within one run directory. One `MLflowReportSink`
finalizes `figure_index.toml` exactly once on the root report run, after checking that every
uploaded figure has its PNG file and its card, and uploads the session's `splits.toml` beside it (`run_comparison_report` downloads it first, so a session that predates it is refused before any report run exists); reports with no figures still receive an empty index.

`compare` is compute-only: it times solves and persists each method's raw tables
(`platform/reporting/benchmark_events.py::MethodBenchmarkArtifacts`) under the
case config's experiment. `neuralls report` (`assignments/comparison_report.py::run_comparison_report`, returning `ReportReused | ReportCreated`; the notation and report-settings digests are `canonical_digest` prefixes, the latter of `ReportSettings` (reference and figure style, which compare never reads, so editing them draws a new report of the same session), and the schema version tag, `REPORT_SCHEMA_VERSION`, changes with card keys, table schemas, metric keys, index fields or human-readable scope semantics, so a report written by older code is not reused)
reads the newest finished session in the case config's experiment (or the session `--session-run-id` names) back through
`platform/reporting/stored_benchmark.py::read_stored_benchmark`, rebuilds typed events
(`comparison/postprocessing/report_inputs.py`), draws every figure and logs every metric
into a tree of nested runs under that session, in the session's own experiment (so a named session of an older experiment still reports), organised by
aggregation scope (`domain/solver/models/report_scope.py::ReportScope`): the root run
(all matrix sets) is a child of the session, named and tagged like every session root with stage `report` (`tracking/run_specs.py::build_report_run_spec`: `report · <start> · <revision>`, `neuralls.config`, `neuralls.stage`, and the session's `title` tag as its own title and description when the session has one), plus phase `report`, the source session, the notation and report-settings digests and the report
schema version; it contains one run per matrix set, each contains one run per RHS type of
that set. A system has no run of its own: its per-method metrics and its residual and
energy figures (each with its card) go into its RHS type's run, the figures under
`systems/<system id>/` and the metrics keyed `system/<system id>/{metric}/{method}`, where the
key is the planned system id made MLflow-safe (`tracking/report_sink.py::system_key`; matrix and
RHS ordinal alone are not unique, since two entries on one dataset and recipe may differ only in
seed, method or selection, and two ids that sanitize alike raise `SystemKeyCollisionError`), so the type `ReportScope` holds only the scopes that
have a run. Every group metric is keyed `{metric}/{method}`; the
root also holds the method figures and the figure index. `ReportSink.report_system(scope, metrics, figures)`
takes the system's `StagedFigure`s (a `FigurePlan` plus the drawn file) so system figures carry the same cards. Postprocessing writes only
through the `ReportSink` Protocol (`postprocessing/ports.py`: `register_method_figures`, `report`, `report_system`, `finalize`); `MLflowReportSink` maps a
scope to its run through `ScopeRunTree`, creating a scope's ancestors first, and writes nothing after `finalize()`. Re-running without `--force` reuses
a finished report with the same tags and a valid `figure_index.toml`; a report failure never touches the compute session.
`run` chains `report` after `compare`.

## Matrix format dispatch

`preconditioners/factory.py` selects a builder by `(PreconditionerType,
MatrixFormat)` from one module-level table. A missing pair raises `ValueError`
naming both halves; nothing falls back to another format. Every sparse-mapped
type has a CSR entry backed by the torchalg sparse sibling. Sparse AMG uses
the aggregation preset or torchalg's POD strategy; target-dimension
coarsening has no CSR builder. Comparison loading and scheduling retain CSR
through classical method setup and solve. Neural types have a dense entry
only: comparison densifies their matrix before setup and solve, while direct
CSR factory calls densify with an INFO log. Their predictor and model-input
adapter never densify. Because the densified matrix also drives their PCG matrix-vector
products, neural solve times are not directly comparable to classical CSR solve times;
whether the solver loop can stay sparse is an open investigation.

## Dense streamed dataset commit

`generation/dense_streaming.py` writes a dense dataset batch by batch into a sibling
staging directory, `<name>.partial`, through
`platform/storage/staged_commit.py::commit_staged_directory`, so the final name never holds
a partial dataset. `SampleWriter.finalize` closes the array
store (the HDF5 file handle, or the zarr group) before the commit runs, because Windows
refuses to rename a directory with an open file. The commit then renames the staging
directory to the final name with `os.replace`; only after that rename does `dataset_builder`
stamp the provenance into the manifest. Every rename goes through one helper that never
targets an occupied name and retries only `PermissionError` (transient Windows locks) a
bounded number of times, then reports the failure through `_raise_storage_error`.

Generation always writes. When the final directory already exists, it is first renamed aside
to `<name>.old`, the staged directory is renamed into place, and the aside copy is deleted
last. If the staged rename fails, the aside copy is renamed back before the error propagates,
so the previous dataset is never lost. At the start of a commit, a leftover `.old` is
restored to the final name when the final name is missing (it is then the only copy of the
previous dataset) and deleted when the final name exists. Stale `.partial` directories are
removed before a new commit starts.

## Streamed dataset commit (the only generation path)

`dataset_builder.build_dataset` is the single generation entry point. Every build streams
batches from the generator into a staging directory and renames it to the final name only
after the manifest is written. Dense and CSR matrices, and zarr and hdf5 storage, all take
this path. Nothing buffers the whole dataset: no accumulator, no whole-payload build, no
second writer. The entry point refuses `npy` with a ValueError that names zarr and hdf5 as
the supported generation formats (`npy` datasets stay readable).

- `generation/dense_streaming.py` writes dense zarr and hdf5 datasets, batch by batch, through
  `SampleWriter`.
- `generation/csr_streaming.py` writes CSR datasets. The dense arrays (rhs, solutions, row kind,
  matrix sample index, parameters) use the same `SampleWriter`; the CSR matrix goes through
  `open_csr_matrix_stream` at the manifest's matrix address (`dataset.zarr/matrix` or the
  `matrix` group of `dataset.h5`). `[output].matrix_replication` sets the stored copies:
  `one_per_binding` (the default) writes each distinct matrix id once, at the first batch
  that references it, sized up front from `BatchStream.matrix_sample_ids`;
  `duplicate_per_sample` writes one copy per row. A single source matrix is stored once
  under either. The readers find a row's copy from the stored count and
  `matrix_sample_index` (`platform/storage/README.md`), so both layouts read back the same
  matrix for every row. Changing it (or its default) changes the stored bytes, not the
  dataset's content digest. It is CSR only, like `sparsity_pattern`: dense
  matrices stay one per row, because DLKit's dense matrix feature reads them row-aligned
  with the RHS.
- `generation/streamed_write.py` holds what both of the above share: planning the batch
  stream and rejecting an inexact row count (`open_prepared_stream`), closing a
  partially-written store without masking the real error (`release_after_failure`), and
  building the manifest facts common to both formats except `layout` (`manifest_facts`), and
  committing the staged directory while returning the rows each strategy wrote
  (`commit_with_rows`).
- `generation/generation_log.py` is the operator log of a run. The domain returns its outcomes
  as data and never logs; this module renders them: the planned `RowsCapped` notices when the
  stream opens (`log_planned_notices`), one progress line per batch plus the batch's solve and
  invalid-pair notices as the batch is written (`logged_batches`), one warning per field the
  bindings disagreed on (`logged_scale_summary`), and each strategy's realized description
  once after the commit (`log_strategy_rows`). `render_row_cap` states the cap in its unit (a
  run total for archive pairs, per binding for a solution file); `render_solve_notice` matches
  every `SolveNotice` variant exhaustively.

Both writers return the per-strategy row counts that `SampleWriter` recorded from the batches it
actually wrote; `build_dataset` turns them into the dataset's provenance, so nothing is recomputed
from the spec. `source_provenance` is a required argument, filled from the required
`[source] problem` (generation refuses to start without it, naming the config). After the commit,
`_stamp_dataset_provenance` receives the finished `DatasetPresentation` and raises
`DatasetProvenanceMismatchError` when the manifest's persisted sample count is missing or differs
from the provenance total.

`build_dataset` measures the build (every strategy and the storage writes, on the CPU) and returns
a `GeneratedDataset`: the directory and a `shared/device.py::ResourceUsage` (wall time, peak
memory). The timing is never written into the dataset directory: the comparison
depends on `manifest.json`, so the manifest holds only what the config and the generated data
determine, and two generations of one config write byte-equal datasets, manifest included.
`process_data_from_config` keeps the timing through the `GenerationTimingStore` port
(`generation/ports.py`), keyed by the dataset id (`DataConfigFile.id`): it discards the dataset's
earlier timing before the build and writes the new one after the split is pinned, so a generation
that fails part-way leaves no timing, never the previous generation's. The production store,
`FsGenerationTimingStore`, keeps it at `<checkout>/timings/datasets/<dataset id>.toml`, the
layout `platform/storage/generation_timing.py::dataset_timing_path` owns.
`generation/default_services.py::generation_timings_for(config_path)` builds it from the
checkout holding a config (`find_checkout_root`: the nearest ancestor with `.git`, else
`CheckoutNotFoundError`); the CLI calls it once per config and hands the store to generation and
to the comparison. `timings/` is git-ignored: DVC caches and pushes it from the machine that ran
the stage.

The CSR layout is the configured `[output].sparsity_pattern`, passed through `process_config`,
`_execute_plan` and the executors into `build_dataset`. `shared` maps to `SHARED_PATTERN` (one
indptr/indices, data of shape (N, nnz)); the stream raises on the first sample whose pattern
differs from sample 0, before the dataset is committed. `ragged` (the default) maps to
`MANY_MATRICES`. The layout is never inferred from the data, so the generation path never calls
`choose_layout`. The manifest is written by `save_csr_stream_manifest`; for zarr the shape and
layout come from `describe_csr_matrix_group`.

A plan whose strategy counts are open-ended (for example a generated strategy with `samples = -1`
and no file list to size it) has no file grid to pre-size from. Archive sources are always sized
from their file lists, so they never reach this refusal. `BatchPlan.require_exact` raises a ValueError
that names the open-ended strategies; there is no fallback.

## Boundary

Composition is where config models, platform adapters, workflow DTOs, and
domain services are connected. Entry modules that still assemble concrete
collaborators belong here rather than under `application`.

Composition assumes that platform has already resolved configuration and
runtime concerns into concrete values and adapters. Its job is to select the
right collaborators, construct workflow-local DTOs, and hand execution to
application or platform entrypoints without re-implementing path, environment,
or client policy.

Preconditioner assembly follows the same boundary. Platform config validates
shared schedule fields such as `start_iter`, `limit_iters`, and `fallback`;
composition maps those values into `torchalg` preconditioner objects without
owning the algorithms or iteration-switching policy. This adapter is an
anti-corruption layer between neuralls config/IO concepts and torchalg runtime
objects; it must not reimplement solver or preconditioner APIs.

Solver runner assembly follows the same ownership split. Composition may adapt
NumPy-backed workflow archives into tensors before calling `torchalg`, and may
reshape `torchalg` outputs for existing dataset/reporting DTOs, but it does not
own CG/PCG/FCG algorithms.

For DLKit training and eval, composition now consumes already-loaded lower-case DLKit
jobs. DLKit owns TOML parsing, profile references under `[run]`, section merge
order, and typed validation. Composition owns only runtime materialization:
dataset entry injection, workspace path patching, and tracking enablement on
top of the validated job object.

That materialization is split on purpose. `job_loader.py` is the only local
boundary that asks platform to load one typed DLKit job. `assembler.py` then
applies only the minimal mode-specific startup patching needed to create a
runnable assignment workspace, while `job_materializer.py` owns the later
training-only runtime patch sequence for dataset entries, split pinning,
dataloader defaults and workspace callback wiring. It leaves tracking alone:
`training.py::prepare_training_settings` points a training job at the session
store.

Train/validation/test splits belong to the dataset, and generation owns them.
`generation/split_pinning.py::plan_split` (pure) derives the split from the
dataset's `matrix_sample_index` and its config's `[split]` section
(`test_ratio`, `val_ratio`, `seed`); `pin_split` stores it through the
`SplitStore` port (`generation/ports.py`; `platform/storage/split_store.py::FsSplitStore`
keeps `split.json` in the dataset directory, wired as `default_services.FS_SPLIT_STORE`)
right after the dataset is written, replaces it only when its
content actually changes, and logs when it does. `[split]` changes no generated
byte; training and comparison identities include the split file's content digest, so a changed split
invalidates exactly the models and comparisons that depended on it. Training,
search, evaluation and comparison (including its POD fits) only read the file (via DLKit's
`ExternalFileSplitStrategy` or `load_split_indices`) and never create or alter
it, so two runs against the "same" dataset cannot land on different
partitions. For a many-matrix dataset (`matrix_sample_index` has more than one
unique value) the split is computed at the matrix-group level first and then
expanded back to rows, so every row belonging to one matrix lands in the same
fold. `assignments/runtime_split_patcher.py::patch_split_settings` points
`settings.data.splits.filepath` at the pinned file for every
`TrainLikeJobConfig` kind and raises `StageInputsStale` (naming
`neuralls generate`) when none exists; the job's own `data.splits` ratios are
not consulted. `job_materializer.py::materialize_training_job` runs this stage
right after dataset entries are injected.

**Job kinds.** `platform/config/dlkit_bridge.py::load_job_config` reads a job's
`run.type` first: `"pod"` is a neuralls recipe validated into
`platform/config/models/pod_job.py::PODJobConfig` (`[pod]` `rank`, `inner_product`,
`n_snapshots`; nothing else), every other type goes to dlkit's `load_job`. dlkit never
runs a POD recipe. `assignments/assembler.py::load_assignment_batch` leaves POD
assignments out of training with one log line, so a case of POD assignments only trains
nothing, and `assignments/evaluation.py::eval_batch` leaves them out of evaluation, since
they have no checkpoint; `assignments/job_loader.py::load_dlkit_job` is the one narrowing
point every dlkit stage loads through. In a comparison,
`assignments/assignment_subjects.py::pod_spec_from_assignment` turns the recipe and the
assignment's dataset into an `AMGPreconditionerConfig` with a `PODCoarseningConfig`
(`dataset_dir`, `rank`, `inner_product`, `n_snapshots`), which the comparison fits once per
method; it references no checkpoint, so it needs no model resolution. The recipe's inner
product reaches `PODCoarseningConfig.inner_product`, so an energy fit is labelled `W=Ā` and
has its own slug, and two fits that differ only in inner product are distinct methods.
Euclidean labels and slugs carry nothing. A POD rank is a mode count (the coarse
dimension), never an energy fraction.

`comparison/input_gate.py::require_current_inputs` runs before any planning and
checks that each `matrix_dataset` carries scientific provenance and that its
`split.json` equals what the dataset's `[split]` config yields now. Either missing
raises `StageInputsStale` naming the stage to run, as does a dataset never generated
(no manifest; reason `NOT_GENERATED`, naming `neuralls generate`). Whether a dataset is current with its config
and sources is DVC's job, not the gate's; comparison never generates, splits or
trains. A held-out evaluation dataset declares its own fold in its dataset
TOML (e.g. `test_ratio = 1.0`).

For DLKit-supervised training, composition is also the only layer allowed to
translate repository storage names into runtime dataset-entry names. That
translation is owned by a composition-level runtime dataset contract. The
current supervised bridge maps dataset `rhs` artifacts to feature entry `x`,
dataset `solutions` artifacts to target entry `y`, and the dataset `matrix`
artifact to auxiliary feature entry `matrix`. The storage format (`zarr` or
`npy`) is resolved in platform storage before composition turns those artifacts
into format-neutral resolved dataset-entry specs. Platform adapters then
translate those specs into concrete DLKit entries such as `NpyEntry` or
`ZarrEntry`. Domain terms such as `solutions` remain valid on disk, but
composition does not expose `solutions` as a runtime target alias.

Additional runtime model inputs are opt-in and come from exactly one source:
extra `[[data.features]]` declarations in the DLKit job or data profile. Composition
preserves their declaration order and binds them positionally to persisted
`parameters_0`, `parameters_1`, ... dataset artifacts. Model hyperparameters in
`[model]` are never treated as dataset inputs.

This bridge is intentionally declarative at the config boundary. DLKit job and
profile TOMLs remain the source of truth for runtime entry names, transforms,
and supported entry-routing metadata, while composition only patches in the
resolved on-disk paths and neutral runtime semantics at execution time.
DLKit-specific entry construction and optional metadata application stay in
platform code.

Training assembly keeps feature specs path-backed instead of eagerly opening
dataset arrays inside `neuralls`, but that does not guarantee fully lazy `.npy`
training. DLKit's current
`FlexibleDataset` still materializes non-lazy path entries during dataset
construction, even though `NpyEntry` can forward format-specific load kwargs
such as `mmap_mode`.

Eval-only assembly reuses the same supervised dataset contract as training but
does not recreate split policy. For each assignment it resolves the latest
finished training run, asks platform tracking for lease-backed local paths to
that run's checkpoint and `splits/*.json` artifact, and patches the resolved
split file into `data.splits.filepath` — producing one fully-resolved,
assignment-specific `InferenceJobConfig` per child. Missing or ambiguous split
artifacts are hard failures because regenerating ratios would evaluate a
different test set. The lease scope spans both settings preparation and the
DLKit sweep, so remote artifact scratch files stay alive only for the execution
window and no persistent `_downloads` tree is created under eval outputs.

Eval assembly delegates sweep orchestration to DLKit the same way training
does: every prepared assignment becomes one DLKit multirun `RunSpec`, and the
whole case config's selected assignments dispatch as a single
`run_multirun_spec()` sweep. DLKit's `MultiRunOrchestrator` owns the parent
run's lifecycle, per-child MLflow run creation and `mlflow.parentRunId`
tagging, and per-child failure isolation; composition's only remaining job is
building each child's settings ahead of dispatch and finalizing (saving
metrics/figures, tagging bookkeeping params) each successful `ChildOutcome`
afterward. Resolving a distinct `InferenceJobConfig` per assignment before
dispatch — rather than sharing one settings object across the sweep — is what
lets one job evaluated across several datasets correctly evaluate each child
against the dataset it was actually trained on, instead of the exotic
mixed-job-batch case.

Prediction payload normalization follows the same rule. Composition accepts
DLKit's raw boundary output once, normalizes it into the canonical prediction
key `y_pred`, and then hands the normalized payload to diagnostics and artifact
staging. Downstream reporting code does not keep a fallback list of prediction
aliases. Training diagnostics are scalar `eval/*` MLflow metrics (MAE, MSE, RMSE,
R², prediction/target std ratio, normalized mean shift); parity, residual and
error-histogram figures come only from DLKit's `[plots]` callbacks (training)
and `evaluate()` (eval), never from neuralls plotting code.

Training, eval, inference, comparison, and generation assembly all follow the same
rule: composition may decide which collaborators participate in a workflow, but
it must not absorb low-level IO mechanics, config normalization policy, or
tensor-level runtime behavior.

For MLflow naming, composition propagates one experiment name per case config:
`CaseConfigPath.experiment_name`, `<case>/<config>` from the config's path.

Every entry point takes `NeurallsSettings` as a required argument: only the CLI loads settings, and composition never builds settings of its own. The case config path is a `CaseConfigPath` (`platform/config/case_path.py`, re-exported by `composition/config.py`): its constructor rejects a relative path, and the CLI builds it once with `CaseConfigPath.resolve(config)`. `run_case_pipeline`, `run_comparison_batch`, `run_loaded_comparison_batch`, `run_assignment_sweep`, `run_comparison_report` and `eval_batch` take it instead of a `Path`, unwrap `.path` (or `.config_dir`) for the planning, preparation and identity code below them, and never resolve anything themselves. The session tag `case_config_path` therefore always carries the absolute spelling, and no new entry point can forget to resolve it; the tag is informational only, since `report` finds sessions by experiment and phase and an absolute path differs between machines. Dataset input digests memoize on the path as given; the digest itself is path-independent.

Training, evaluation, comparison and report of one case config all write to that
experiment; the entry points derive it once from their `CaseConfigPath` and pass the
name down to checkpoint lookups (`TrainingLookup`, `neural_specs_from_assignments`)
and to `resolve_comparison_topology`, so no case config declares experiment names.

That experiment lives in the machine's one MLflow store. Each training, evaluation and
comparison session resolves it once through
`platform/tracking/mlflow.py::resolve_session_tracking(settings)`: `MLFLOW_TRACKING_URI`,
else the profile's `tracking_uri`, else `<output_dir>/mlruns/mlflow.db`, a fallback it logs
as a warning. The `TrackingStore` then travels down as a value; training and evaluation
patch it into each dlkit job's `tracking.uri`, the only store dlkit reads. No case config
names a store, and the output root comes only from settings or an explicit override, never
from a store.

A training sweep returns its session as `training_batch.py::TrackedSession(store,
parent_run_id)`, or none when every assignment was reused. When dlkit reports a
`mlflow_tracking_uri` that names another store, finalization raises
`_training_artifacts.py::TrackingStoreMismatchError` with both URIs and leaves that dlkit run
unmarked, since it lives in a store the session does not write to. Two servers are one store
when their URLs are equal; two sqlite databases are one store when their paths resolve to the
same file, because dlkit reports the resolved path; a server and a sqlite database never are.

Batch training adds one session-scoped parent run per case-config invocation.
That parent is named by its stage, launch time and code revision (see MLflow run
naming below) and exists only to group the per-assignment child runs. Evaluation and comparison open the
same kind of session root: a comparison session parents one run per method, and each
`neuralls report` of it adds a report root beneath it. Method discovery and the compare
reuse gate select children by `phase = comparison_method`, so a report child, finished or
failed, never makes a session look complete or incomplete.

Comparison parent-run summary metrics sanitize each preconditioner label into an
MLflow-safe metric-key segment before appending it under namespaced keys such as
`iterations/<preconditioner>`. Composition does not implement that MLflow policy
itself: it delegates metric-key sanitization, comparison-run metric logging, and
child-run writes to `platform.tracking` through the `ComparisonRuns` port, while
only assembling child tag payloads and deciding when the logging happens.

**Realized facts through execution.** `_execute_method_run` passes the method's `PreparedMethodPresentation` (looked up in the first execution's `PreparedComparisonPresentation` by method id) to `execute_method_workload`. Facts only the built object knows are read once per matrix right after its single setup and kept as plain `SystemRealization`s on the returned `CompletedMethodWorkload`, so no preconditioner outlives its matrix for the sake of labeling. Group reporting asks `reduce_realized_facts` for the facts invariant over each group; the `CompletedMethodWorkload` carries an `ExecutedMethod` (prepared method plus its realizations, empty when no setup succeeded) and refuses one that belongs to another method or that realizes a system it did not plan.

**Presentation preflight.** `comparison_prepare.py::prepare_comparison_entry` resolves each method's data origin from its checkpoint training-run identity and current dataset digest before presentation, method-child reuse, or execution, and carries the origin on `PreparedComparisonExecution`. A recorded training-dataset digest mismatch blocks preparation. A checkpoint is verified only while its dataset's pinned split (`method_data_origin.py::read_pinned_split` over `FS_SPLIT_STORE`) has the split digest its training run recorded: re-pinning with other ratios keeps the dataset digest, so a differing or missing split leaves the training data unavailable ("training split differs from the pinned split") rather than charging a share of rows the checkpoint never read. A verified origin carries that `PinnedSplit` and the `FitFolds` its job read (`train_and_validation`: every checkpoint is a neural training or search job's; a POD basis is fitted in the comparison and is always an inline fit). `assignments/presentation_preflight.py` builds each comparison's typed scientific presentation inside `comparison_prepare.py::prepare_comparison_entry`, after checkpoint resolution and before the session reuse gate, the session run, or any execution. `describe_method` describes a resolved config through `composition/preconditioners/descriptions.py` and qualifies it only for an inline fit dataset or a verified checkpoint training dataset, with the rows that fit read (`fit_rows`, the POD label's `N`): an inline POD fit's train fold of the split pinned now (`SplitStore` port, `split_pinning.py::pinned_train_rows`), cut to `n_snapshots` by the same `PODCoarseningConfig.inline_fit_rows` the inline fit slices with, and a verified checkpoint's `FitFolds` of its `PinnedSplit` (`method_data_origin.py::fold_rows`, which also sizes the generation share). An unverified checkpoint stays a standalone method without `N`. The injected `DatasetPresentationLoader` (`Path -> DatasetPresentation`; the batch runners wire `platform/storage/manifest_io.py::load_dataset_presentation`, tests pass an in-memory mapping), so the dataset appears exactly once and the assignment id never does. `prepare_comparison_presentation` runs the cohort through `domain/presentation/planner.py`, and `compose_comparison_title` yields an explicit `EditorialPresentation` or, absent one, the matrix dataset's presentation, never a registry id. Each `PreparedComparisonExecution` carries the resulting `PreparedComparisonPresentation` and title and, on construction, proves that the presentation's methods are exactly the resolved specs' names in the same order and that a scope title is the presentation's own scope. `prepare_comparison_batch` returns a `PreparedComparisonBatch` (items are the closed union `PendingComparison = ComparisonOutcome | PreparedComparisonExecution`; item `i` must be the state of planned system `i`), the only type session orchestration and `comparison_execute.py::execute_all` accept. A missing dataset provenance, a neural method without an `architecture` name, or two indistinguishable methods raises out of `prepare_comparison_batch`, so no MLflow run opens and no method executes. A neural stub made from an assignment takes its architecture name from the job registry entry's explicit `architecture`, never its `display_name` title; registry-id fallbacks do not exist anywhere (a missing `display_name` stays absent, and `effective_display_name`/`resolve_display_name` are gone).

Prepared executions key each resolved data origin by method name and require the keys to match the resolved methods. The method-major schedule rejects conflicting origins for one method across comparison entries before execution or reuse.

**CLI, log and summary text.** Results carry typed presentations, never display strings: `AssignmentSucceeded.presentation`/`AssignmentFailed.presentation` (the closed `AssignmentResult` union) and `EvaluationRunResult.presentation` are `TrainingPresentation`s, and `ComparisonCompleted`/`ComparisonReused` carry the `NamedRun` MLflow opens for the system (`ComparisonCompleted` also carries the text `summary` the CLI logs) (`PreparedComparisonExecution.run_name`, built by `tracking/run_specs.py::comparison_run`). `ComparisonEntryFailed.run` is that `NamedRun`, or `UndescribedComparison` when the failure came before the methods and dataset resolved (no title exists yet). `composition/display.py` is the only place the CLI turns these into text (`comparison_label`, `assignment_label`, `generation_label`), so a printed line is the plain text of the run name MLflow shows. Training and evaluation batches log `render_training_label(presentation)`; the bar charts they upload label each bar with `training_legend` and the label-map JSON stores `assignment_label` beside the machine `assignment_id`. `training_presentations` rejects two assignments that render alike (`IndistinguishableTrainingError`) before any run opens. Comparison summaries (`format_results_summary`) head each line with the method's description; per-method and per-matrix log lines in `execute_method_workload` name the method and dataset by their presentations (`datasets` and `notation` are explicit arguments), and a skipped report group is named by its scope. `GenerationResult` carries the dataset's stamped presentation. The remaining id-bearing log lines (pre-title comparison preparation, checkpoint hashing, checkpoint resolution, solver algorithm names) are listed with reasons in the `cli-and-logs` scope of `tests/architecture/test_human_facing_text_contract.py`.

**MLflow run naming.** `tracking/run_specs.py` builds every run spec from typed presentations and returns a `NamedRun` (never text): every session root run (training, evaluation, comparison, and the report root under a comparison session) is `SessionRunName(stage, started, revision)`, rendered `"{stage} · {YYYY-MM-DD HH:MM} · {revision}"` (e.g. `compare · 2026-11-18 07:26 · d5d807fe`): `session_stage` maps the `phase` tag value to the stage word (`train`, `eval`, `compare`, `report`), and the revision is the neuralls checkout's `git describe` (`platform/tracking/runtime_environment.py::neuralls_revision`, the same reader `collect_runtime_environment` uses; a comparison passes its collected environment's `revision`) cut to 8 characters with any `-dirty` suffix kept, or left out when unreported. Sessions of one config share an experiment, so stage, start and revision tell them apart; what a session ran on is its scientific title, `summarized_session_title(titles, session_counts(planned))` for comparisons and `session_title` for training and evaluation, which `SessionRunTags` renders into the `title` tag and the run description (`mlflow.note.content`) beside `neuralls.config` (the config key's experiment name), `neuralls.stage`, the unchanged `phase` lookup tag and the ISO `started_at`; only a comparison session labels its dataset title as a comparison matrix set. A comparison parent is `ComparisonRunName` (the comparison title plus `system_qualifier(planned)`, which adds the held-out matrix and RHS draw that tell sibling systems apart; the planner leaves an editorial display name unqualified), a method child is `MethodRunName(prepared.compact)`, and training and evaluation runs are `TrainingRunName`/`EvaluationRunName` over a `TrainingSubject`. `assignments/assignment_subjects.py::training_subject` describes what an assignment trains exactly as a comparison describes it (its neural architecture, qualified by its dataset and the train and validation rows of its pinned split the job reads; an explicit assignment `display_name` becomes an editorial title beside the dataset; a POD recipe has no training subject, since the comparison fits it), and `training_presentations` builds all of them before the first run opens, so a missing provenance or architecture name aborts the batch. Tags keep `*_id` and `*_label` apart (`BenchmarkMethodRunTags.method_id`/`method_label`). The ad-hoc `run_inference` entry point opens no MLflow run: it has no presentation to name one by.

Comparison plot legends are a separate concern from that MLflow metric-key
policy. `composition.preconditioners.descriptions` builds each display name as a
`ScientificDescription`: the family abbreviation plus *configured* facts (every
algorithmic parameter with defaults included, seeds for aSA/BAMG, scheduling
controls only when non-default, a neural model's validated `architecture` name, taken only from the job registry entry's `architecture`, never its `display_name` title) and
*realized* facts read from the constructed `torchalg` object (the realized coarse
dimension of aggregation, target-dimension and POD-SA AMG and, for aSA/BAMG, the realized level
count; POD realizes nothing, since its configured rank is its coarse dimension). No fact is dropped for
length. Figures render the structured objects under the case's
`notation_policy` (`[comparison_baseline.presentation]`, parsed into `CaseConfig.presentation`, carried to the sinks as
`ComparisonPresentation.notation` and the sinks' constructor argument), at the
final Matplotlib call (`platform/reporting/figure_text.py`). The case's `[comparison_baseline.figure_style]` (`FigureStyleConfig`: x-label rotation, distribution row limits, `show_titles`) is `CaseConfig.report.figure_style`, which `run_comparison_report` passes to `MLflowReportSink` the same way. Composition supplies
only validated workflow provenance: inline POD carries its fit dataset, and a checkpoint method carries a training dataset only when its digest is verified. The comparison matrix set remains the scope for every method.
The comparison summary and the figure sinks keep solver results and style metadata keyed by
their original preconditioner key and pass a typed `Legend`; they never re-key
results by presentation text. Assignment-generated
preconditioners use the unique assignment id as that key, never the optional
display name. The batch boundary rejects duplicate keys before checkpoint
resolution, and execution rejects missing, duplicate, or unexpected evaluation
entries as well as a solver result carrying the wrong key. Two methods
with identical compact structured facts raise `DuplicateMethodPresentationError`
at preflight, before any run opens; no stable key is ever appended to a label.
Group reporting takes the dataset presentations (`report_all_levels(datasets=...)`)
and states each group's scope as a typed `GroupScope`. This keeps labels
truthful to what was built, distinguishes equal-rank bases fitted on different
datasets, and preserves a one-to-one mapping even when generation/training is
skipped or one model cannot be resolved.
Comparison participants are exactly those declared by the resolved typed
configuration. Neither composition nor the domain solver injects a baseline or
infers preconditioner semantics from a config `name`; names are opaque result
identifiers, while `PreconditionerType` is the sole semantic discriminator.
This leaves baseline selection open to future solver-specific configuration
without adding type-specific filters to shared execution code.
The same composition wrapper derives one canonical scientific context per
comparison (`matrix=... | rhs=...`). It logs that context once at comparison
start alongside the execution-only `device=...` field, and reuses only the
matrix/RHS context as the title of every diagnostic plot, with the loaded
linear-system size on a second `N=...` line. Per-preconditioner progress logs
stay concise because those values cannot change within a comparison run.

Comparison execution deliberately excludes raw and preconditioned condition-number
estimation. Spectral estimation is an optional standalone analysis concern, not a
prerequisite for CG: iterative eigensolvers may require thousands of expensive
preconditioner applications on large or clustered systems and must not block the
solver-comparison workflow.
A classical method's matrix and right-hand sides stay on the CPU through setup, and
`domain.solver.comparison.solve_system` moves the system, the reference solution and a
module preconditioner once per system to the device torchalg's cost-based placement picks
(`torchalg.placement.choose_device`), before the solve timer starts. A neural method's
operands are staged on the model device instead (`comparison_run._operand_device`): its
preconditioner feeds the bound matrix to the model on every apply, and torchalg keeps an
accelerator-resident solve where it is.

Plot *styling* (color, as opposed to the label text above) is a
further separate concern, driven by `PreconditionerComparisonEntry.color_key`
alongside `.family`. `comparison_run.py::execute_method_workload`
populates it via `platform/config/models/preconditioner_family.py::pod_color_key`, which reads the raw (unresolved)
`PreconditionerConfig` — POD's fit dataset (`coarsening.dataset_dir`)
becomes the color key, so a POD sweep over many fit datasets separates into
distinct colors instead of shading one family-wide color. Non-POD configs
yield `None` and fall back to family-based styling in
`platform.reporting.series_style.resolve_styles`.

Case-driven comparison selection is made once, by the planner (below): the
runner receives one `PlannedSystem` per linear system and never decides which
matrix or row it solves. Generated and raw sources load the planned matrix row
of the configured matrix dataset, while a `dataset` source delegates to platform
storage to resolve one canonical `(matrix, rhs, lhs)` triplet for its planned
held-out row. `gaussian` and `sinusoidal` are the two *generated* RHS
kinds (`composition/comparison/rhs_generation.py`, dispatched through the one
`GeneratedSourceHandler`): each synthesizes its vector on the fly from `dim`
alone, independent of any dataset row, and is therefore never rescaled by a
matrix-derived scale (the `generated` trait of its source model,
`platform/config/models/comparison.py`, read by `_linear_system.py::_rhs_is_generated`).
`_linear_system.py` applies the case's `system_scaling` (a `SystemScaling`, default
Gershgorin with `sqrt_n`) and then its `rhs_scaling` (`none`, or `unit`: divide the RHS by
its own 2-norm, a zero RHS left alone). A matrix loaded from a dataset carries its stored
`PersistedMatrixScaling` (the dataset's scaling and that matrix's `alpha`, read by matrix
id from the manifest): it is never rescaled, a case asking for a different scaling raises
`ScalingMismatchError(dataset_scaling, case_scaling)`, and only a `raw_rhs` vector is
divided by that `alpha`; `dataset`, `raw_lhs` and generated RHS are already consistent or
independently configured. A raw matrix file gets one fresh `alpha` for the matrix and (unless
generated) the RHS. A known solution is checked against `Ax = b` before the RHS scaling.
`sinusoidal`'s `omega` is total phase swept across the vector (e.g. `2*pi*k`
for `k` full cycles), normalized by vector length the same way as the
`sinusoidal_field` generation strategy, so it reads as a cycle count
independent of system size rather than a per-step frequency.

**Planning.** Comparison consumes hashes and never touches datasets: after
`input_gate.require_current_inputs` proves every dataset is generated and
pinned under today's config, `composition/comparison/plan.py::plan_comparisons`
turns every `[[comparisons]]` and `[[comparison_sweeps]]` entry into concrete
`PlannedSystem` values (`composition/comparison/models.py`). Each carries a
concrete `ComparisonRegistryEntry` (unique id, derived RHS seed), a
`MatrixRef(matrix_id, row)`, the `rhs_row` for the `dataset` kind, and the
matrix's leakage provenance. A *matrix id* is the sample id the generator bound
rows to (`matrix_sample_index`); the *row* is the dataset row that matrix and
parameter-array readers take (a comparison's `matrix_index` is that row, checked
against the dataset's row count); the matrix readers find the row's stored copy
through `dataset_readers.matrix_row`. They coincide only by accident, so
the planner never derives one from the other: it reads the pinned test fold
(`platform/storage/dataset_shape.py::load_held_out_fold`, matrix id -> held-out
rows) and takes the matrix's first held-out row.

The matrix shape of each dataset (`classify_dataset`, the only place this is
decided) selects the config array:

- `[[comparisons]]` requires a single-matrix dataset. Its one matrix is in both
  the train and the test fold, so provenance is `SharedSingleMatrix`; the
  pinned split holds out only the RHS rows used by the `dataset` kind.
- `[[comparison_sweeps]]` requires a multi-matrix dataset. Its `selector`
  (`FirstNSelector(n)` or `FractionSelector(p, seed)`; `p = 1.0` is every
  held-out matrix) chooses among the *held-out matrices*: `FirstNSelector`
  takes the first `n` in ascending matrix-id order, `FractionSelector` samples
  `round(p * count)` matrices with `numpy.random.default_rng(seed)`; an empty
  selection is an error. Provenance is `HeldOutMatrix(matrix_id, ...)`.

Every system solves on a matrix of its own `matrix_dataset`, so
`PlannedSystem.provenance` is always `SharedSingleMatrix | HeldOutMatrix`. An
external RHS (`raw_rhs` / `raw_lhs`) is applied to that native matrix and must
match its dimension: the raw handlers' `validate` compares the file's vector
length (and bounds-checks `sample_index`) with
`platform.storage.dataset_shape.system_dimension` and raises a `ValueError`
naming the file, the length found and the size expected. That fails only that
system, as a failed `ComparisonOutcome` logged at error level and counted by the
report levels' unmeasured-system warning; the rest of the batch continues.

A shape mismatch raises a `ValueError` naming the dataset and the rule. Only
same-size systems are compared, so a case whose datasets have different system
dimensions (read from the manifests) is rejected.

`rhs_count` is the number of RHS draws per matrix. Systems get ids `<id>`
(`<id>-<k>` when `rhs_count > 1`; sweeps use `<id_prefix>-<matrix id>` plus the
same suffix). What a kind does with the draw count is declared by class-level
traits on its source model (`RhsSourceModelBase` in
`platform/config/models/comparison.py`), which the planner and the
normalization step read instead of keeping lists of kinds: `generated` (the
vector is synthesized, never matrix-scaled), `seeded` (the source consumes the
per-system seed, so each system gets an independent
`plan.derive_seed(entry.seed, matrix_id, k)`, a `SeedSequence` of the base and keys,
and neighbouring systems never share an RHS vector) and `single_draw`
(`rhs_count` must be 1). `gaussian` and `sinusoidal` are generated and seeded;
`raw_lhs`/`raw_rhs` are one fixed vector (single-draw, not generated); `dataset`
has none of the three. A new kind needs one source model declaring its traits
plus one handler registered by kind. The `dataset` kind uses rows of the
entry's own `matrix_dataset` — the first `rhs_count` held-out rows of the
matrix; fewer is an error. Duplicate planned ids are rejected.

**RHS mask.** Every source model carries `mask`, a sum type `NoMask | RandomMask(density)`
(`platform/config/models/comparison.py`; `density` in (0, 0.5], default 0.1), e.g.
`rhs_source = { kind = "gaussian", mask = { kind = "random", density = 0.1 } }`. The mask is
applied in exactly one place, `source_handlers.resolve_comparison_source`, after any handler
produced the vector, using `domain/masking.py` (`random_support_mask`, `apply_mask`). Its random
stream is `SeedSequence([system seed, MASK_STREAM_TAG])`, separate from the RHS draw, so changing
the density never changes the underlying draw and each system's support is reproducible. A random
mask makes `RhsSourceModelBase.needs_own_seed` true even for an unseeded kind (`dataset`), so the
`rhs_count` systems get different supports. Masking changes `b`, so a masked `raw_lhs`/`dataset`
system drops its known solution (`ResolvedComparisonInput.lhs = None`): the Ax = b check against
`lhs` and the error-vs-time plots, which are skipped when no error history exists, then do not apply.
The mask is part of the dumped source params, so it is part of the comparison identity.

`config_assembler.resolve_comparison_config` is the disk edge of the pure
`bind_comparison_config`: it refuses a case without `[comparison_baseline]`, resolves the
matrix dataset directory, then binds the case's `CompareSettings` and notation.
`bind_comparison_config` consumes a `PlannedSystem`: it
builds `ComparisonData(matrix_index=planned.matrix.row, selection_seed=...)` and,
for the `dataset` kind, injects `sample_index=planned.rhs_row` into the source
params. `comparison_schedule.py::_load_one_matrix_workload` attaches
`planned.provenance` (`domain/solver/models/provenance.py`: `SharedSingleMatrix`,
`HeldOutMatrix`) to the resolved input, which requires it. Directory
resolution for a `matrix_dataset` id is shared between the planner and
`resolve_comparison_config` via `config_assembler.resolve_dataset_dir`.

**Report levels.** Every executed system is tagged once
(`comparison/recipes.py::system_tag` -> `domain.solver.models.benchmark_events.SystemTag`)
with its dataset, `RhsRecipe`, matrix id, RHS ordinal and entry id.
`comparison/recipes.py::rhs_recipe` is the single definition of a recipe: a closed sum
(`shared/rhs_recipe.py`: `GaussianRecipe | SinusoidalRecipe | RawLhsRecipe | RawRhsRecipe | DatasetRecipe`)
of the kind, the parameters that make problems differ and a `RecipeMask`, so two omegas, a masked and an
unmasked run of one kind, or two raw vectors differing in path, row kind, scale or row are different recipes
and entries with identical parameters share one. A raw recipe carries a `RawSourceIdentity` (row and a
fingerprint of the path, row kind and scale). `recipe_key` is its lossless, file-name-safe machine form
(`parse_recipe_key` inverts it): it fills the `recipe` column of the event frames and the recipe segment of
group ids and figure cards. People read `domain/presentation/recipes.py::render_recipe`, which spells
parameters with the case's `NotationPolicy`.
`PlannedSystem.rhs_ordinal` is the draw's position among the matrix's
`rhs_count` draws.

Domain classification consumes canonical setup events and solve attempts,
never `CGComparisonResult` rows. The preconditioner is always part of the key;
the level chooses the other columns:

| Level | Keys besides the preconditioner | Group id (`render_group_id`) |
|---|---|---|
| `MatrixSetRhsTypeLevel` | matrix set (`matrix_dataset`), RHS type | `matrix_set_rhs/<dataset>/<recipe key>` |
| `MatrixSetLevel` | matrix set | `matrix_set/<dataset>` |
| `AllMatrixSetsLevel` | none | `all` |

`level_name(label)` maps each label to the `ReportLevelName` persisted as the
figure card's `level` (`matrix_set_rhs_type`, `matrix_set`,
`all_matrix_sets`; method figures use `method` and per-system convergence
figures `system`).

Classification returns two closed report variants. `RecipeProfileReport` is
matrix-set-and-RHS-type level and names exactly one RHS type; only it is planned the raw-scale
figures (means, sums, distributions, break-even, offline break-even, heatmap, full cost). `WorkloadMixtureReport` is used at the matrix-set and all-matrix-sets levels and
retains the complete ordered recipe membership as explicit mixture metadata.
Both variants carry distinct matrix, planned-RHS, attempted-RHS, and
converged counts for each method, and both carry `observations`, the group's rows of the
observation view.

`classify_level(planned, setup_events, solve_attempts, level, selection, observations=...)`
returns `GroupAggregated` when at least one method has a setup event and
`GroupSkippedAllCacheHit` when the group has no benchmark event. The observation view is built
once per report from the frames the report already holds: `report_inputs.observation_view` joins
each stored method's `planned_systems` (rebuilt from the validated `SystemProvenance`, which holds
the `rtol` and `atol` of the stopping threshold), `setup_events`, `solve_attempts` and
`convergence` (reduced to each system's convergence factor) with `observations_of_methods`, and `report_all_levels` passes that frame to every level. A level is a
filter of it: each group keeps the rows of its own systems, so `planned_rhs` stays the per-matrix
count over all recipes. Aggregated groups carry planned matrix/RHS membership, per-method
planned/attempted/converged counts, converged-iteration statistics, and the failure-aware per-system
observations. A setup failure therefore remains a zero-attempt incomplete method,
not an artificially cheap empty result.

`comparison_schedule.method_major_schedule` groups execution as method, matrix,
then ordered RHS members. `comparison_run.execute_method_workload` emits one
`MatrixSetupEvent` per matrix and one linked `SolveAttempt` per attempted RHS;
`postprocessing/group_reporting.py` reduces only these stored workloads, rebuilt from the compare artifacts. Prepared method
state, including an Identity/no-op setup, is reused across sibling RHS values
but never across matrices. This makes every matrix setup visible instead of
copying it onto RHS rows or treating a cross-matrix static-state reuse as a
missing setup event.

`comparison_run._solve_bundle` computes the reference once per right-hand side and passes it to
`solve_system`, which measures the true residual after the timed solve; both are copied onto the
`SolveAttempt` and stored as extra columns only. The run logs what the solver layer returns: a
failed factorization once per matrix, a failed reference solve once per right-hand side (only when
the factorization succeeded), a clamped reference target once per method, a failed energy-norm
metric (`EnergyErrorFailed`) once per right-hand side, and each failed solve.

Completed method workloads are persisted by
`platform.reporting.benchmark_events.write_method_benchmark_artifacts` as the
versioned, artifact-relative `setup_events.parquet`, `solve_attempts.parquet`,
`convergence.parquet`, `planned_systems.parquet`, `summary.toml`, `method_config.toml` and
`presentation.toml` files (see `platform/README.md`). The Parquet frames are canonical; the TOML summary is
reconciled from the workload reducers (`domain/solver/reporting/aggregation.py`) and records the method name/config digest,
planned/attempted/converged counts and online workload sums. Its `[online]`
`workload_setup_s`, `workload_setup_amortized_s`, `workload_solve_s`, `workload_online_s` and
`workload_online_amortized_s` (names from the cost vocabulary in `domain/solver/README.md`) are sums
of representative matrix setup and attempted RHS solve-only events, the pair names charging every
pair its matrix's setup and the `_amortized` names one setup per matrix; they are not per-system
values or one end-to-end timer. It also records
workload peak memory. The method's path-free data evidence is in `presentation.toml`; the
method-child reuse gate requires it to match the current resolution, so older runs without it
execute again. The method's offline cost is an `OfflineStages` of a `GenerationCost` and a
fit `StageCost`, written as
the `[offline.generation]` and `[offline.fit]` tables (see `platform/README.md`): a stage that does
not apply stores only its status, a recorded one its seconds and provenance, and an unavailable one
its reason and no number. `execute_method_workload` resolves it once per method (not per matrix) with
`composition/comparison/_offline_cost.py::resolve_offline_cost` from the already validated method
origin and the method's measured fit (`_method_fit.fit_cost`): no-fit methods have no generation
cost, and every fit is charged its dataset's generation (the timing its generation kept, read
once per dataset before any session or fit by `input_gate.read_generation_timings` through the
`GenerationTimingStore` the CLI built for the case's checkout and carried as
`PreparedComparisonBatch.generation_timings`; a malformed timing aborts the case there, a missing
one is unavailable with one warning) times the share of the pinned split's rows in
the folds it read (`TrainShare` with its `FitFolds`): a POD or POD-SA fit inside the comparison reads the train
fold, a neural training or search job the train and validation folds (validation drives early
stopping and checkpoint selection). A POD fit takes the split pinned now (`SplitStore`,
`FS_SPLIT_STORE`), which is also the only split it fits on, and its fit stage is a `MeasuredFit`: a
measured fit (`domain/solver/measurement-protocol.md`); a checkpoint takes the split carried by its verified origin,
the one its training run recorded.
The whole duration, the share and the folds are all stored. A dataset with no generation timing, no
pinned split or an empty train fold leaves that generation `Unavailable`, never zero. The origin's resolved refs identify the MLflow
runs the method's checkpoints were trained in (`training_runs`, a client over the case's model
store that `comparison_batch` builds from its tracking services). Preparation caches each training
run record once for both provenance and wall-time attribution, outside the timed build.
checkpoint and data I/O are not serialized as costs or metrics.
The frames remain canonical for realized setup/solve events and their timing,
outcomes, repeats, per-event memory, and attempted/converged counts. The
summary remains canonical for planned membership, missing system IDs, and the
method-lifetime peak, which are not reconstructible from only those event
frames.

The comparison batch opens one `session_comparison` parent and one direct
`comparison_method` child before each method workload executes. Execution and
persistence happen inside that child, so a blocking method exception leaves a
failed child with typed context and a traceback instead of only an unexplained
failed parent. Lazy input-loading failures identify the exact method, dataset,
and matrix in that child; the method boundary does not overwrite the more
specific context. The batch, not the platform sink, owns those runs: it opens the
session through `TrackingServices.comparison_runs` and hands the open `SessionRun`
to `execute_all`, which opens each `MethodRun` from it. Every failure boundary
records into the run it belongs to (`session.failures` for a batch phase,
`method_run.failures` for a method or matrix), never into a process-wide active run.
A method child owns its
required configuration, the two canonical Parquet event files, `summary.toml`,
method histories, and method diagnostic figures; the session parent owns shared
provenance and cross-method figures. No matrix/RHS system runs or method
grandchildren are created. The session
run also logs the runtime environment of its timings once, as the `env.*` params
`env.device`, `env.cpu_model`, `env.cpu_logical_count`, `env.torch_threads`,
`env.torch_version`, `env.torchalg_version` and `env.python_version`
(`comparison_batch.py::_run_session` collects it on the device it then warms and
logs `environment_params`; see `platform/README.md`). They describe the whole
session, so they are never written per row or into a parquet table. Method reuse is accepted only for children
whose identity contains the method config/checkpoint digest and complete
workload membership and whose required raw artifacts pass schema/link and
summary validation. Reuse also compares the canonical method config (checkpoint
inputs are content digests, not lease-local paths), checks
diagnostic membership and event-frame methods, and reconciles summary totals
with the frames; an older no-schema comparison run is not a cache hit.

**Checkpoint loading and device wiring.** Loading a checkpoint is file I/O that a
deployment pays once, not algorithmic setup cost, so no kind's measured setup
includes it (`execute_method_workload` is the contract; the timed regions are in
`domain/solver/measurement-protocol.md`). Before each matrix
setup, `PreconditionerService.preload` ensures every checkpoint the
config depends on into the method's `CheckpointStore`
(`preconditioners/checkpoint_store.py`); the timed build then only borrows the
loaded object. Which checkpoints a config needs comes from the
`CheckpointRefBearing` protocol, and how each kind loads is the mapping in
`preconditioners/preloading.py` (neural and neural-AMG
predictors, neural POD's inference predictor) through the method's
`CheckpointLoaders` (`checkpoint_store.py`: the predictor adapter, the batch-inference factory
and the device both load on). `CheckpointLoaders.dlkit(device)` is the only place composition
builds DLKit loaders; the comparison session resolves the model device once (`comparison_batch.py`),
passes it through `execute_all` to `execute_method_workload`, and every method's loaders, memory
observer and neural POD prediction use it; it decides no classical solve's device. The POD fit runs
on the separate fit device, which `assignments/comparison_execute.py::batch_fit_device` resolves once
per batch. `comparison_batch.py::_run_session` warms the solver device and, when it differs, the
fit device once before the first method. A builder never builds a default loader: a
checkpoint-backed preconditioner built without loaders raises `MissingCheckpointLoadersError`,
and a build that loads no checkpoint needs none. A POD basis does not depend on the
matrix (only the coarse operator `Phi^T (A Phi)` does), so `comparison/_method_fit.py` fits it
once per method, on only the train fold of its dataset's pinned split, before the first timed
setup; every matrix's setup forms only the transfer and coarse LU from it. A POD-SA method's
learned local prolongator is fitted the same way, once per method, on the distinct train-fold
matrices, and every matrix's setup builds its hierarchy from that fit. The store owns the loaded
predictors and builds only borrow them: torchalg's `NeuralPreconditioner` takes an
already-loaded predictor and never releases it, so a discarded timing repeat cannot
unload a model the kept build still uses. A neural preconditioner built without a
preload loads its own predictor and owns it
(`OwningDLKitNeuralPreconditioner`).

Each matrix's setup is timed twice by `repeat_timed_outcome` (warm memos, then fresh memos, the
latter stored as `setup_s`, its first build serving the solves); the order, the warm-up rules,
the per-matrix setup seeds (`setup_config_for_matrix`) and the fingerprints are in
`domain/solver/measurement-protocol.md`.

The method-owned checkpoint store spans its matrices, so loaded weights are
shared without sharing a matrix setup event. Each matrix's tensors and prepared
state are dropped after its last RHS; the checkpoint store is released before
the next method starts. `WorkloadMemoryObserver` combines the operation peaks of a method's
lifetime (`domain/solver/measurement-protocol.md`, "Memory").

One check runs before anything executes:
`spec_consistency.validate_dataset_specs_consistent` rejects a dataset whose
systems define the same preconditioner name with different configs (the derived
name ignores scheduling fields such as `start_iter`, yet a cached,
schedule-wrapped build would be wrongly served to the other system).

Multi-matrix and single-matrix cases answer genuinely different questions;
`[[comparison_sweeps]]` addresses the former and `[[comparisons]]` the latter,
and the planner enforces that split per dataset. Every distinct matrix incurs
one measured setup. Increasing sibling RHS count amortizes that matrix setup;
cross-matrix reuse is limited to method-owned checkpoint objects, never the
prepared hierarchy or factorization.

Comparison input preflight also stays out of composition. Workflow code invokes
platform-owned validation for matrix/RHS inputs rather than inspecting dataset
manifests directly. Preflight validates only the concrete artifacts required by
the chosen comparison mode: matrix-only validation for generated-RHS runs, and
matrix-plus-RHS validation for raw or dataset-backed RHS runs.
Likewise, enriched infrastructure failures from storage and tracking propagate
through composition unchanged; composition does not reformat low-level I/O
errors into user-facing strings.

Resolved comparison inputs are treated as first-class artifacts. Composition
stages the final `(A, b)` pair plus provenance metadata and delegates MLflow
logging of those artifacts to platform tracking helpers so future runs can
reconstruct the exact system that was compared.

Auto-generated comparison stubs for an assignment reference its model through
`TrainedAssignmentRefConfig`, resolved by `_resolve_trained_assignment_ref`
(`assignments/model_resolution.py`) — never a tag search. It asks the single
MLflow `IdentityStore` (`platform/tracking/mlflow_store.py`) for the newest
run in the case's training experiment that is FINISHED, holds a real
checkpoint, and carries exactly the assignment's derived *training identity*
(`identity/training.py::training_identity`: dataset content and effective job
settings; `AssignmentModelContext.training`, a `TrainingLookup`). There is
no fallback to an older or differently-trained
run: no match raises, and the comparison skips only that model (with a logged
warning) while the rest run.

Composition never constructs MLflow objects: every client, identity store and
artifact lease manager comes from one injected `TrackingServices`
(`tracking/services.py`, implemented by `platform/tracking/services.py::MlflowTrackingServices`).
The CLI passes `MLFLOW_TRACKING` explicitly to each batch entry point
(`run_assignment_sweep`, `eval_batch`, `run_comparison_batch`,
`run_comparison_report`, `run_case_pipeline`); tests substitute a services object
built over a fake client factory, and `tests/fakes/comparison_runs.py::RecordingTrackingServices`
records the comparison runs instead of writing them. Every MLflow lookup in
`assignments/model_resolution.py` (registered models, versions, aliases, logged-run
search, the identity store) goes through the `tracking` taken by `resolve_model_ref`
and `resolve_preconditioner_models*`. `identity/gate.py::reuse_lookup` is the one
helper that builds an experiment's identity store and runs the reuse decision on it.
The helper lookups take the resulting client, not a tracking URI.

Comparison model resolution treats one resolved MLflow `run_id` as the hard
boundary for checkpoint discovery — but that scan-and-select contract applies
to run references (`LoggedModelRefConfig` and the strict assignment ref above,
which both end in `_resolve_checkpoint_for_run`). When resolved run artifacts contain multiple
`.ckpt` files, composition canonicalizes byte-identical duplicate copies,
prefers a unique `best.ckpt`, and raises on remaining ambiguity instead of
silently picking the first path.

Registered model versions (`RegisteredModelRefConfig`) do not go through that
scan: `register_logged_model` (`platform/tracking/model_registry.py`) pins one
unambiguous checkpoint file once, at registration time, recording it in the
`checkpoint_artifact_path` version tag alongside the version's `source`.
Resolution then leases that exact artifact directly — an O(1) lookup with
no scanning, deduping, or best-checkpoint fallback. A version registered
before this pinning existed has no `checkpoint_artifact_path` tag and cannot
be resolved; it must be re-registered. Registration itself is a deliberate,
manual action (e.g. called ad hoc or via the MLflow UI for alias management)
— not an automatic side effect of training.

## Benchmark timing and references

Comparison reports name every cost by the cost vocabulary of `domain/solver/README.md`:
**generation** and **fit** are the offline stages, **setup** prepares a method for one
matrix and **solve** is one RHS attempt. What each timer includes and excludes is in
`domain/solver/measurement-protocol.md`.
The run loop sets each matrix up once and shares it with its RHS; the report charges each
(matrix, RHS) pair its matrix's whole setup (**online**), while every `_amortized` quantity
charges a matrix setup once across its planned RHS values. Success rate is converged
attempts over planned systems, so failures stay visible without a synthetic
penalty.

Matrix-set-and-RHS-type profiles use one RHS type. Solve-only, online and amortized-online ECDFs and
Dolan--Moré profiles show their respective absolute budgets and fastest-method
ratios. **Raw-scale aggregates exist only at the matrix-set-and-RHS-type level.** A number that
pools several RHS classes or matrix sets depends on the arbitrary mixing weights (Dolan & Moré
2002; COCO, Hansen et al.), so the workload and cost bars, the means, time per iteration,
distributions, convergence factors, break-even curve, offline break-even, heatmap and full cost are
drawn only for one class on one matrix set. `report_all_levels` reports the levels narrowest first
and skips, without a report, a group whose systems are exactly those of a group already reported:
a matrix set with one recipe is its class-level group again, and all matrix sets over one matrix
set is that set's group again (its run, if any, is only the parent a narrower run nests under).
A reported matrix-set or all-matrix-sets group therefore pools several recipes or several matrix
sets: it emits only the scale-free per-pair views, the ECDFs, performance profiles, paired scatter
and speed-ratio CDF, each one `__mixture` figure pooled over all the group's systems whose card
`cohort` names what it pools (`domain/solver/reporting/cohorts.py::mixture_label`: "equal-weight
mixture of <recipe keys>" for several recipes, "pooled over <k> matrix sets" for one recipe over
several sets, both joined by "; " for several of each): each pair counts once, whatever its class
(`platform/reporting/cohort_variants.py`). Run counts, success rate and iteration statistics are
logged as metrics only on class-level runs, since pooled they depend on the mixture's weights.
The class level also emits a full-cost figure (`full_cost_breakdown`): each method's offline generation and
fit, read from the offline block of its stored `summary.toml` and paid once per artifact, stacked on
the pair setup and solve seconds of that group's workload. A report never recomputes the fit from MLflow, so
a session stored without the offline block cannot be reported; `compare` runs such methods again because
the reuse gate requires the block. A method whose offline stage has no recorded number is drawn without
that segment and labelled as having an unknown full cost.
The class level also emits the offline break-even figure and table (`breakeven_full`): for every method
whose offline cost (generation plus fit, the same `summary.toml` block) is known, against every other
method of the group whose offline cost is known or does not apply, the pair count $N^\star$ at which
the two full costs (offline plus online per pair) are equal, and which side of it each method is cheaper
on (`domain/benchmarking/breakeven_full.py`; the derivation and interval are in
`domain/solver/README.md`). It needs no `reference_preconditioner`, and it is not drawn when no method
has a known offline cost.
Paired time and reference/method speed ratios use only the same matrix/RHS
systems and only a `reference_preconditioner` explicitly configured by the
user. Missing or failed sides remain counted but do not produce a ratio.
Intervals resample matrix clusters to preserve dependence among sibling RHSs.
These deterministic heterogeneous sweeps are not COCO restart experiments,
so ordinary reports do not define ERT; that statistic belongs only to a future
restart protocol with an explicit success distribution.

## Full case pipeline: three stage functions, one orchestrator above them

There are exactly three pipeline-stage functions, each independently
invocable via its own CLI command, and `assignments/case_pipeline.py::run_case_pipeline()`
(the composition entry point behind the CLI's `run` command) does nothing but
sequence them — no stage's logic is duplicated into another or into the
orchestrator itself:

1. **Generate** — `generation/multi_generation.py::generate_batch()`, also
   called directly by `neuralls generate`. It writes every dataset of the case
   through `generation/process_data.py::process_data_from_config`, the function
   `neuralls generate-single` calls, replacing existing datasets; it keeps no
   identity and never skips, because deciding staleness is DVC's job. Each
   generation's timing goes to the `GenerationTimingStore` the pipeline was
   given, which the comparison stage reads back, before its session, for the offline cost.
2. **Train** — `assignments/training_batch.py::run_assignment_sweep()`, also
   called directly by `neuralls train` (renamed from `run_assignment_matrix`
   since it dispatches dlkit's own "multirun"/sweep mechanism, not a 2D
   matrix). This is the *only* training implementation — the older,
   generate-and-train-in-one `multi_training.py::train_batch` was retired in
   favor of this shared function.
3. **Compare** — `assignments/comparison_batch.py::run_loaded_comparison_batch()`,
   also called directly by `neuralls compare`, only when the case config
   declares `[[comparisons]]` or `[[comparison_sweeps]]`.

All three stages, and every child within the training sweep, run
sequentially in one process with no CUDA context reset between them —
`run_case_pipeline` calls `shared.device.release_device_memory()` between
the training and comparison stages, and `run_assignment_sweep` registers it
as a dlkit `LifecycleHooks.on_child_completed`/`on_child_failed` callback so
it fires after every sweep child, success or failure. Without this, a
CUDA-heavy child's OOM (or even just a high memory peak) leaves the caching
allocator holding those blocks for every child and stage that follows,
turning one real failure into a cascade of identical-looking ones.

Training assumes generation already ran and never generates a dataset
itself — it only resolves the already-generated dataset's directory
(`data_cfg.output.data_dir / data_cfg.id`, the same path
`generation/_context_builder.py` computes) and fails cleanly with a
"re-run the generation pipeline" error if nothing is there. This is a real
constraint, not just tidiness: it's what makes stage 1 the single place
dataset generation happens, so `neuralls train`'s original "assumes data
already generated" contract holds whether you call it standalone or through
`run`. Training and comparison each keep their own independent force switch (the
frozen `ForcePolicy` of `train`/`compare`, resolved once at the CLI from the blanket
`--force` and the per-stage flags) and their own MLflow-backed reuse check.

Two reuse checks compose into one cascade, so rerunning `run` after any
change only retrains and recompares the affected work:

1. Training's reuse check (`run_assignment`, inside `run_assignment_sweep`)
   derives the assignment's training identity
   (`identity/training.py::training_identity`) from three inputs: the
   dataset's *content* digest (`platform.storage.dataset_digest
   .dataset_content_digest`, recomputed from the logical arrays) and the job hashed after DLKit loads it (defaults
   filled, data profile inlined, minus the `tracking`/`plots`/`experiment`
   sections). `MlflowIdentityStore` then looks for a FINISHED run with a real
   checkpoint carrying that key. The key is tagged on the new run, so a
   changed hyperparameter or a dataset whose content changed since the last
   training run never reads as "already trained" — retraining happens
   automatically the next time `run_assignment_sweep` is invoked (via `run` or
   standalone `train`). After training, the dataset is re-checked against the
   digest the key was built from; a dataset that changed mid-training marks
   the run FAILED. There is no CLI override for job config content (e.g.
   epochs) — a smoke test points at its own job TOML instead, so the identity
   never needs to reconcile a config value with a flag that silently replaced it.
2. Comparison's identity mirrors this one level up
   (`identity/comparison.py::comparison_identity`): the key covers the
   resolved solver/data/RHS config, every preconditioner's settings, the
   matrix/RHS data and the *content digest of each resolved checkpoint* — so
   a static-only comparison is keyed too, a retrained model with different
   weights invalidates exactly the comparisons that used it, and an identical
   rerun does not. A sweep's entries differ in matrix data, not in which
   checkpoints they use, so `ComparisonResolutionContext.resolved_specs`
   caches `resolve_comparison_specs` per batch, keyed by the entry's
   preconditioner specs and dataset alias (`resolution_key`): the MLflow run
   lookup, the artifact lease and the checkpoint hash happen once per distinct
   preconditioner set, and later entries reuse the resolved specs and digests.
   INFO logs mark only that first resolution (one "Resolved checkpoint
   artifact" line and one "Hashing checkpoint" line per checkpoint), then
   matrix/dataset identity construction and the session-level MLflow reuse
   lookup, so normal log timestamps expose slow preparation phases without a
   separate timing mechanism. `run_comparison_batch` also wraps the batch in
   `shared.digest.digest_memo()`, so a checkpoint file shared by differently
   keyed resolutions and each dataset's input digest are hashed once per
   `(resolved path, size, mtime_ns)` (the memo ends with the batch, so a file
   rewritten between runs is never served stale). All entries
   of a batch also share one `MlflowArtifactLeaseManager`
   (`ComparisonResolutionContext.artifact_leases`): one download per run id,
   kept until the batch ends. Download and hashing happen in the prepare phase,
   outside every measured walltime, and so is checkpoint *loading* for every
   checkpoint-backed kind (see "Checkpoint loading and device wiring" above), so setup
   costs stay comparable across kinds.

   Per-system comparison identity hits are never accepted as cache hits: old runs
   have no method artifact in which to validate training provenance. Completed
   method children do not by themselves complete the user workflow:
   the reuse gate also requires that all current method runs share one
   `FINISHED` comparison-session parent with a readable session figure
   index. If reporting or index upload failed after method persistence,
   the next non-forced invocation runs the bounded workflow again and repairs
   the missing session report instead of returning a bare method cache hit.

Every key is derived by the pipeline from the inputs themselves (never
authored in a config or bumped by hand), and user ids stay pure labels. Both
checks share `shared/digest.py` (canonical digests, `array_digest` over
logical array content, `Cosmetic`/`InputData`/`InputConfig` field markers) and
one lookup, `platform/tracking/mlflow_store.py::MlflowIdentityStore`; tags are
written through `StageIdentity.tags()` (`domain/identity.py`).

This is deliberately pure Python composing existing MLflow-tag lookups — no
new orchestration dependency. Each function stays a plain, side-effect-free-
until-called composable (no CLI coupling), so wrapping them as tasks in an
external orchestrator later, if ever needed, is additive rather than a
rewrite.
