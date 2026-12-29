# Composition Module

The composition package owns wiring and config-driven assembly.

## Package Map

- `assignments/`: registry loading, assignment wiring, training, eval, comparison. Training is four modules: `train_units.py` (`train_units(case, config_dir, settings)`: one `TrainUnit` per assignment dlkit trains, the case narrowed to that assignment; a POD recipe assignment has none), `train_inputs.py` (`train_inputs(unit, config_dir, settings)`: the dataset files a train stage reads besides its unit, which the renderer declares and the stage checks), `training_batch.py` (`train_unit(unit, config_path, settings, models)` runs one unit as a dlkit multirun sweep of one child and returns `Trained` or `TrainingFailed`) and `training.py` (settings preparation from the assignment's `ResolvedAssignmentBinding`, then finalization: the assignment's old fit record removed, the job's checkpoint copied to the assignment's `model.ckpt`, a write-once copy kept as `<md5>.ckpt` in the checkpoint archive (`CheckpointArchive`, which `train_unit` resolves before anything runs, `ArchiveRootUnsetError` when the archive root is unset), and the fit record carrying that md5 written last, at the places `platform/storage/trained_model.py::TrainedModels` names, so a finalization stopped halfway leaves no record and a record always names the checkpoint beside it). Evaluation is three modules: `evaluation_prepare.py` (`prepare_eval_run_specs` and the `PreparedEvaluation` family: case and assignments to dlkit run specs), `evaluation.py` (`EvaluationRunResult`, `EvaluationBatchResult`, the sweep, child finalization and `eval_batch`) and `evaluation_metric_report.py` (`write_eval_metric_report`). Comparison runs as per-method compare units, a pipeline of modules: `compare_units.py` (`CompareUnit(name, case)`: the case narrowed to one compare method, named by the method's result identifier; `compare_units(key, case, config_dir, settings)` returns one per method in method order, refusing two methods of one name with `DuplicateMethodNameError(key, name, methods)`), `comparison_resolution.py` (the method specs assignments generate), `case_models.py` (`case_trained_models(case, config_dir, settings, models)`: the `TrainedModelLookup` of a case's assignments, each assignment's model files and dataset directory, `UnknownAssignmentError` for an assignment the case lacks), `comparison_prepared.py` (`PreparedComparisonExecution`, `PreparedComparisonBatch`), `comparison_prepare.py` (per-system validation, data origins and presentation), `comparison_schedule.py` (method -> matrix -> RHS schedule and input loading), `comparison_execute.py` (`execute_unit`, the unit's one method run into its `MethodSinks(results, failures)`, plus the unit's fit device, dataset presentations and solver timing contexts), and `compare_method.py`: `run_compare_unit(unit, unit_path, settings, *, models, result_dir) -> MethodOutcome` runs one unit into its result directory. The report workflow is `comparison_report.py`: `run_report_unit(unit, config_dir, settings, *, checkout, target)` writes one case config's report from its methods' result directories and returns the report directory.
- `assignments/scaling_inputs.py`, `assignments/scaling_points.py`, `assignments/scaling_report.py`: a scaling analysis, the work of a `scaling-<id>` stage. A case declares `[[analyses]]` entries of `kind = "scaling"`, each a list of points naming one experiment per system size, and declares no comparison of its own. `scaling_inputs(analysis, checkout)` is the one resolver of what the stage reads besides its unit, used by the renderer for the deps and by the run: `methods.toml` and `systems.parquet` of each point's report (`PointReport`), never a result directory, since the report has already checked its results and charged each method its offline cost; `ScalingTarget(key, analysis).directory` is the out `reports/<case>/<config>/scaling/<id>`. `run_scaling_unit(unit, checkout=, target=)` reads each point back (`scaling_points.py::read_point` into `PointRead`, a missing file of the report being `MissingPointReportError(experiment, file)`; `completed()` keeps the methods the report lists as completed, so a method that failed or is missing at one size has no row there), then `analyse_scaling(reads)`, pure: `scaling_points.py::one_machine` refuses points timed on different machines (`ExperimentMachineMismatchError(first, other, first_machine, other_machine)`, the two experiments, a `MachineMismatchError`), `sized_point` builds each `SizePoint`, and `domain/benchmarking/scaling.py` gives the series, the slopes and the break-evens (`ScalingResult(machine, points, series, slopes, tables)`), a series being one method on one RHS class. A point must hold held-out systems of exactly one matrix set and one size: `sized_point` raises the `PointDefect` that `size_point` returns by the experiment, which is what a user changes or runs again, as a `ScalingPointError` with `.experiment`: `EmptyPointError(experiment)`, `NotHeldOutError(experiment, systems)`, `MixedMatrixSetsError(experiment, matrix_sets)`, `MixedSizesError(experiment, sizes)` or `AmbiguousSeriesError(experiment, methods)`. `figure_inputs` adds what the figures record, per RHS class (`ScalingClassInputs`): each series of the class with its method's presentation as the first point that has it lists it, each point's experiment, matrix set, size, system count of the class, report path and the digests of the two files read (`cite_files`), the class's slopes and its rows of the series table, and its legend. `class_legend` renders the labels with `figure_text.method_legend`, as a report renders its methods', and raises `IndistinctSeriesError(analysis, recipe, differing)`, `differing` the facts not all of them share, when two series of one class render alike. The directory is emptied first, then written in this order: `series.parquet`, `slopes.parquet`, `breakeven.parquet`, the figures `iterations_vs_n` and `time_vs_n` of each RHS class with their cards under `rhs_types/<recipe key>/`, and `figure_index.toml` last; a failure removes the directory, so it never holds a partial analysis. The analysis keeps no identity of its inputs: DVC hashes the two files of each point, and a point whose report does not exist is a `MissingPointReportError`, a `FileNotFoundError` under which the CLI gives `neuralls run <case>/<config>` (`pipeline/rerun.py::run_command`)
- `comparison/`: single-run comparison assembly around application/domain logic
- `generation/`: config-driven dataset orchestration, dataset persistence wiring, and default services (`default_services.py` holds the final-iterate CG solver and `FS_ARCHIVE_SOURCE`, the production `ArchiveSource` that `domain/generation` reads archive files through; each streamed generation run wraps it in its own `CachingArchiveSource`). `family_generation.py::generate_family(config)` builds and writes every member of a family config, replacing existing files, and returns the written paths in order. A dataset's generation takes every source path from `pipeline/inputs.py::dataset_inputs` (`DataGenerationContext.inputs`): the matrices, parameter files, solution bindings and RHS stream, each archive strategy's files (its own glob, else the generation-level or `[source]` fallback) and each synthetic strategy's own `solutions_glob` and `rhs_glob`, so it reads exactly what its stage declares. A build rewrites its dataset in place: before the store opens it replaces `manifest.json` with `GenerationInProgress`, which every reader refuses, and the final manifest replaces that once the dataset is written
- `work/`: what each pipeline stage does with its unit file, one module per operation (`family`, `dataset`, `train`, `compare`, `report`, `scaling`). `run(unit, settings)` owns everything from reading the unit onwards and returns what it wrote; its module is the root of the operation's code closure, so it imports nothing from `composition.pipeline`
- `pipeline/`: the DVC pipeline. `generation/dataset_inputs.py::dataset_inputs(config)` is what a dataset stage reads besides its unit (`DatasetInputs`: each source a `domain/generation/sample_ids.py::SourcePath`, `GlobPath` or `FilePath`, absolute under sentinel roots at render and the machine's roots at run time, synthetic strategies' own globs included; no `[source] matrix_path` is `MissingMatrixSourceError(dataset_id)`); a family stage reads nothing besides its unit; `rules.py::require_hdf5(config)` raises `NonHdf5DatasetError(dataset_id, dataset_format)` for a dataset not stored as HDF5, since a dataset stage's outs are the fixed files `dataset.h5`, `split.json` and `manifest.json`; `operations/` holds one adapter per operation, which plans its stages (train, compare, report and scaling from `assignments/train_inputs.py`, `compare_inputs.py`, `report_inputs.py` and `scaling_inputs.py`) and names its work; `render.py` turns the plans into `pipeline/data/dvc.yaml` and one `pipeline/experiments/<case>/<config>/dvc.yaml` per experiment, `workspace.py` writes or checks them, and `stage_runner.py` runs one unit (`neuralls stage`) by the operation it names after `stage_start.py` checks its runtime versions and machine; see `pipeline/README.md`
- `publishing/`: `neuralls publish`, the only writer of comparison runs: `verified_report.py` reads and checks the report and its results, `session_runs.py` logs them, `publish.py` opens the store between the two. `publish.py::publish_report(directory, checkout, open_tracking, started, lock_commit, locks, rendered)` does every read and check before it calls `open_tracking()`, which gives the `PublishTracking(store, writer)`: opening a sqlite store creates it, so a refused or skipped publish leaves none. `verified_report` reads the report directory `reports/<case>/<config>` (anything else is `NotAReportDirectoryError(directory, checkout)`; its place names the case config, so no config is read), requires its `figure_index.toml`, which the report writes last (`IncompleteReportError(directory)` otherwise), and requires it to be the out the experiment's lock records before it reads anything more of it: `locked_outs.py::locked_out(out, lock)` is the lock's entry of `StageOut(key, stage, path)` as a `LockedOut(out, md5)`, or `UnlockedOutError(out)` when the lock has no entry of the stage or none of that out; `locked_directory(locked, checkout)` compares DVC's own md5 of the directory (`platform/dvc_hash.py::dvc_md5`) with it, and raises `AbsentOutError(out)` when the out is recorded but not in the checkout and `ChangedOutError(out, locked, actual)` when the md5s differ. It then reads its `content_digest` and its `methods.toml`; a listed method whose `compare-<method>` stage the experiment's `dvc.yaml` no longer declares (`rendered`, `platform/storage/dvc_files.py::read_experiment_stages`) makes the outcome `Superseded(RemovedStage(stage))`, before its lock entry or its result is looked for, since a method taken out of the case leaves neither to fetch; next, a `compare-<method>` stage it declares and the report does not list makes it `Superseded(AddedStage(stage))`; the lock must record the out of every other listed method's `compare-<method>` stage, a method listed as missing too, since DVC runs no report whose dep is missing. From the locks alone it then decides whether the report is current (`ExperimentLocks.first_newer_input`): every dep of those compare stages and of `report` that a stage of the experiment's or the data lock writes must have the md5 that stage's out records. Otherwise the outcome is `Superseded(NewerInput(reader, writer, path))`, the first one: a compare stage was retimed, or a dataset rebuilt, and the report has not run since. That is no error, writes nothing and reads no result. A current report's `run_names.toml` must name every listed method with a result and every named scope's ancestors (`IncompleteRunNamesError`). Every listed result directory must be the out its entry records, by the same check as the report, and still have the digest the report recorded (`ResultDigestMismatchError(method, path, recorded, actual)`) and the outcome it listed (`ListedOutcomeMismatchError(method, listed, stored)`); each is decoded into the run it becomes, a completed method's tags, params and metrics (`platform/tracking/method_run.py::completed_run_record`) or a failed one's failure, with the list of its files. Each file of the report is placed at the run of the nearest scope directory holding it; a file under `matrix_sets/` or `rhs_types/` of no named scope is `UnknownScopeDirectoryError(directory, path)`. `publish_report` then finds or creates the experiment `neuralls/<case>/<config>` through a `PublishStore` (`platform/tracking/publish_store.py::MlflowPublishStore`); a FINISHED session tagged with the report's digest makes it `AlreadyPublished(session_run_id)` and it writes nothing, else it logs and returns `Published(session_run_id)`. A write that fails once the session is open raises `PublishInterruptedError(directory, session_run_id)` from the cause: the session is FAILED, which does not count as published, so the next publish starts a new session. The md5 of the report and of each result is checked again after the last write and before the session is finished, since a pipeline run in the same checkout can replace them during the upload: a change is a `PublishInterruptedError` too, caused by the `ChangedOutError` or `AbsentOutError`. The session run (`compare · <started> · <revision>`, phase `session_comparison`) is named by its methods' `SessionRevision`: the short revision when they ran at one, `mixed revisions` when at several, nothing when unreported. It carries the root tags, the report's title, `neuralls.report_digest`, `neuralls.revision` (the revision, several sorted and comma-joined, or `unknown`), `neuralls.lock_commit` (`lock_commit`, a `domain/pipeline/revision.py::LockCommit`: the `HEAD` commit for `LockAt(commit)`, whose locks, the experiment's and the data stages', record the results; `modified` for `LockModified`, one of them differing from the commit's; `untracked` for `NoTrackedLock`, an experiment's lock git does not track, as on `main`), `mlflow.source.git.commit` (the commit, for `LockAt` only: otherwise MLflow's own tag names the publishing process's checkout), `neuralls.machine` (the host) and `started_at`, the machine as `env.*` params, and `dvc.lock.json` (`LOCK_ARTIFACT_FILE`): the entries `locks`, a `domain/pipeline/lock.py::ExperimentLocks`, records for the experiment's stages, the `compare-<method>` of every method `methods.toml` lists and `report`, and for the data stages whose outs they read, each stage's deps and outs as path and md5 (`platform/storage/dvc_lock.py::locks_document`); the data entries are the ones those stages read, or the report would be `Superseded`. Under it go one run per listed result, each named by `run_names.toml` (a completed method with its tags, params, metrics and `method_workload/` files; a failed method FAILED, with its `failure.*` tags and its `outcome.toml`; a missing method has no run) and the report root (`report · ...`, phase `report`), under which `ScopeRunTree` creates one run per matrix set and RHS type: a scope's `metrics.toml` is its run's metrics and every other file an artifact at its path below the scope's directory, so a system's figures land under `systems/<system key>/` of its RHS-type run. `publish_report_directory(directory, settings)` is the shell: the session's tracking store, its client, the start time, the checkout's lock commit (`platform/tracking/runtime_environment.py::lock_commit`, from `git ls-files` and `git status --porcelain` of `dvc.lock`) and the experiment's locks (`platform/storage/dvc_lock.py::read_experiment_locks`, read before the store is opened; an experiment without a lock is `NoExperimentLockError(key)`, a file that is not DVC's lock document `InvalidDvcLockError(path, detail)`, and nothing is published); a git command that fails raises `GitCommandError(command, detail)` with git's stderr, and nothing is published.
- `preconditioners/`: config-to-`torchalg` preconditioner factory wiring; one `(PreconditionerType, MatrixFormat)` table selects the dense or sparse CSR builder (Identity, Jacobi, ILU, IC0, AMG, ADAPTIVE_SA_AMG, BOOTSTRAP_AMG, NeuralAMG, Neural)
- `solvers/`: config/workflow-to-`torchalg` solver runner adapters; `solve_pcg_block` accepts a dense ndarray or a `csr_array`, converts CSR once per block of right-hand sides into a sparse CSR tensor and solves the block in one torchalg `BatchedPCGSolver().solve` call, in the generating process, keeping only the final iterate
- `tracking/`: tracking tag and run-spec assembly; `tracking/services.py` holds the `TrackingServices` port (the client of a store) and the `MLFLOW_TRACKING` default

## Semantic Difference

Composition is the only layer allowed to know both the abstract workflow shape
and the concrete adapter set needed to run it. If a module mostly wires config
models, ports, and runtime collaborators together, it belongs here. If it
starts doing reusable numerical work, it belongs in `domain`. If it starts
owning concrete IO or MLflow mechanics, that code belongs in `platform`.

Comparison references are explicit configuration that only the report reads. The case
`[comparison_baseline].reference_preconditioner` parses into `CaseConfig.report`
(`ReportSettings`) and is the reference of every entry; no entry overrides it. Compare
never reads it, so a reference that names no compared method never stops a compare. A
reference that names none of the case's methods is a configuration error: the report stage's
inputs (`assignments/report_inputs.py::report_inputs`, which the render reads too, from configs
alone) raise `ReferenceNotAMethodError(reference, methods)` before any stage runs. The report
resolves it on each system from the methods' result directories
(`postprocessing/report_inputs.py::system_references`). On a system planned by a completed result of
the reference it is the `ConfiguredReference` (a setup failure or divergence there only
censors its pairs); otherwise it is `ReferenceUnavailable` with a typed cause,
`ReferenceFailed(exception_type, reason)` when the reference's `outcome.toml` holds `[failed]`
(the exception type and message the outcome records), or `ReferenceNotRun` when it has no result
directory or its completed result never planned the system (a skip while compare resolved it
reads this way, its cause only in the compare log). A report group with one
unavailable system is unavailable as a whole, and no fallback is chosen from observed
outcomes. Paired outputs (`speed_ratio_summary` over a group's observations, on
the online time per pair) use the reference/method speed ratio;
performance profiles still normalize independently by the fastest method on
each problem.

Comparison figures are planned with typed metadata before drawing. Titles name
the timing quantity and unit of analysis (for example `Amortized Online Time per System`
and `Solve-only Workload Total`),
while each figure's card (`<stem>.toml`, written beside the figure's PNG file in the directory of the figure's
scope) carries report scope, counts, actual dataset/recipe membership and weights, solver
tolerances, iteration and normalization settings, repeat policy, reference/failure semantics, the metric, population and statistic drawn, the evidence under the numbers (the bootstrap interval where one is drawn, else why none is (too few matrices, or a statistic that never draws one), the RHS counts that share a matrix's setup on online metrics, per-method outcome counts, and timing spread with a warning when each solve was timed once),
the methods drawn, the machine they were timed on and, under `[source]`, each method's result directory with its content digest, the artifacts the figure came from and the checkout revision each method ran at; group figures also get a same-stem `.parquet` of the frame the figure draws, of the kind its recipe names (a per-method summary, a curve's points, per-system pairs, speed-ratio statistics or workload totals). Method
residual and energy figures use unique method-qualified names; system figures keep short stems
because a stem only needs to be unique within one directory. `FileReportSink.finalize()`
(`platform/reporting/open_report.py`) writes each scope's `metrics.toml` and the root's
`methods.toml`, then its `FigureRecorder` (`platform/reporting/figure_records.py`) checks that
every figure has its PNG file and its card and writes `splits.toml` and `figure_index.toml`,
which cites it, into the report root; reports with no figures still receive an empty index.

`compare` is compute-only: it times solves and writes each method's raw tables
(`platform/reporting/benchmark_events.py::MethodBenchmarkArtifacts`), its `summary.toml` with
the measured `[fit]`, its `environment.toml` and the `datasets.toml` of the data it used into that method's result directory,
`results/<case>/<config>/compare/<method>` of the checkout holding the case config
(`platform/reporting/result_directory.py`); it opens no tracking store and reads no generation
timing. The report stage (`assignments/comparison_report.py::run_report_unit`) never solves,
times or opens a tracking store. It reads the result directory of every method of the case
(`assignments/report_inputs.py::report_inputs`, the resolver the `report-*` stage's deps are
rendered from): a method without one draws no figure and is listed as `missing`, one whose
`outcome.toml` holds `[failed]` draws no figure and is described from its configuration as its
compare unit, which runs it alone, would present it (`presentation_preflight.py::describe_method`
then `domain/presentation/planner.py::prepare_alone`; a fit dataset's manifest and split are
already the stage's deps), so `run_names.toml` names its run too, and a directory without `outcome.toml` is
`IncompleteResultError(directory)`. A result must be of the case's current method: a failed one
records its name, a completed one its name and configuration digest, and any other is
`StaleResultError(directory, method, recorded, expected, stage)`, naming the stage whose
rerun replaces it. Every dataset a result records, completed or failed, must be one of the
report's with the contents it has now, else `StaleResultDataError`. Each completed result is checked against its stored configuration digest
(`ConfigDigestMismatchError`) and charged its generation share
(`postprocessing/generation_share.py`, see Offline cost below);
`platform/reporting/stored_benchmark.py::read_stored_benchmark` then requires every completed
method to have planned the same systems (`PlannedSystemsMismatchError(first, other)`) on the
same machine, host included (`MethodMachineMismatchError(first, other, first_machine, other_machine)`). Methods may
have run at different checkout revisions; each card names every method's revision under
`[source.revisions]`. No method completed is `NoCompletedMethodError`. The report rebuilds
typed events (`comparison/postprocessing/report_inputs.py`), draws every figure and writes
every metric into `reports/<case>/<config>` of the checkout, which it empties first and
removes again when the report fails, so it never holds a partial report. The directory tree
follows the aggregation scope (`domain/solver/models/report_scope.py::ReportScope`): the root
(all matrix sets) holds `matrix_sets/<dataset>/`, each of which holds `rhs_types/<recipe key>/`.
A scope's group figures, cards and tables sit in its `group_reports/` and its metrics in its
`metrics.toml`, every group metric keyed `{metric}/{method}`. A system has no directory of its
own: its per-method metrics and its residual and energy figures (each with its card) go into
its RHS type's directory, the figures under `systems/<system key>/` and the metrics keyed
`system/<system key>/{metric}/{method}`, where the key is the planned system id made
MLflow-safe (`report_layout.py::system_key`; matrix and RHS ordinal alone are not unique, since
two entries on one dataset and recipe may differ only in seed, method or selection, and two
ids that sanitize alike raise `ScopeKeyCollisionError`). Directory names and metric keys are
MLflow-safe, so publishing maps the tree onto runs one to one. The root also holds the method
figures (`method_figures/`), `figure_index.toml`, `splits.toml` (each recorded dataset's pinned
split: the unit's datasets and every fit dataset), `methods.toml` (each method's result
path, content digest and outcome, and a completed method's charged generation, fit and whole offline
cost, a method's configured presentation, and the machine), `systems.parquet` (every planned
system of every method with its observation columns and `held_out`, written by
`comparison_report.py` from the report's observations and split records before the index) and
`run_names.toml` (the names its published runs take, a failed method's too). `ReportSink.report_system(scope, metrics, figures)` takes
the system's `StagedFigure`s (a `FigurePlan` plus the drawn file) so system figures carry the
same cards. Postprocessing writes only through the `ReportSink` Protocol
(`postprocessing/ports.py`: `register_method_figures`, `report`, `report_system`, `finalize`);
`FileReportSink` creates a scope's directory on first write and writes nothing after
`finalize()`.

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

## Streamed dataset write (the only generation path)

`dataset_builder.build_dataset` is the single generation entry point. Every build streams
batches from the generator straight into the dataset directory, created if missing, and
writes the manifest last. Dense and CSR matrices, and zarr and hdf5 storage, all take this
path. Nothing buffers the whole dataset: no accumulator, no whole-payload build, no second
writer. The entry point refuses `npy` with a ValueError that names zarr and hdf5 as the
supported generation formats (`npy` datasets stay readable).

Every checkout of a machine shares the dataset directory, so a build is started first
(`dataset_builder.py::start_build`), and `build_dataset` writes only into a started one
(`DatasetBuild`). Starting takes two locks (`platform/storage/dataset_hold.py`) and fails with
`DatasetInUseError`, no file changed, when either is taken:

- `lock_build` locks the empty file `build.lock` in the dataset directory until the build ends,
  so two builds of one dataset never overlap, not even when `dataset.h5` is missing or damaged.
- `claim_from_readers` opens an existing `dataset.h5` in mode `"r+"`, which a run reading it
  refuses, while the manifest is replaced with the mark of an unfinished build. Mode `"w"`, which
  the build writes with, would empty the file before the lock refuses it. From the mark on, a run
  refuses the dataset by its manifest. A missing or damaged `dataset.h5` is in nobody's use and is
  not claimed; one that cannot be opened for another reason, such as its permissions, ends the
  build with that error, no file changed.

A config whose strategies, options or row counts are wrong is refused before either lock
(`dataset_plan.py::plan_dataset`), so the dataset already there stays usable. An error only the
source files show, such as a missing matrix, fails the started build.

The build then writes the arrays, pins the split and writes the final manifest last, so one that
stops at any point leaves a dataset every reader refuses and the next build replaces, never new
data beside an older split.

Train, compare, eval and the report hold every dataset they read for the whole run
(`dataset_hold.py::hold_datasets`): `dataset.h5` stays open for reading, so a build started
meanwhile is refused and other readers still get in. A file system may ignore the locks, and
zarr and npy datasets have none, so a run also records `manifest.json` (its digest and the time
it was written) and the digest of `split.json` when it starts, and compares them again just
before it writes its output. The manifest is also compared right after it is read, so a run that
starts in a build's last moment is refused at once. The manifest is enough for the data, since a build replaces it
before it touches the data. Its write time is needed too: a build of an unchanged config can end
with the bytes it started from, while a run that read in between read a partial file. A
run whose dataset changed mixed two datasets, so it fails with `DatasetChangedError` and keeps
nothing:

| Run | Holds | Checks before | A changed dataset leaves |
|---|---|---|---|
| Train | the training dataset | the old fit record is removed (`training.py::finalize_prepared_training`) | the previous checkpoint and fit record, the session run and its child `FAILED` |
| Compare | the matrix and fit datasets | either sink writes (`comparison_execute.py::execute_unit`) | a result directory without an outcome, never the method's `[failed]` |
| Eval | each assignment's dataset | that assignment's outputs are saved | the assignment failed, its run and the session run `FAILED`; assignments on other datasets keep theirs |
| Report | every recorded dataset | the figure index | no report directory |

The check cannot undo what dlkit has already sent to the tracking store: the metrics, and the
checkpoint a training uploaded, stay in the failed run. Compare does not hold the dataset a
loaded model was trained on: it reads none of its rows and runs the archived checkpoint.

A model or a result also outlives the run, and its dataset may be generated again afterwards.
DVC does not always see that: it hashes a stage's deps after the command and never compares them
with the hashes from before it, so when another checkout generates the dataset during or after a
run, DVC can record the new hash beside outs made from the old data and call the stage up to
date. A stage run by hand with `neuralls stage` is not in DVC's record at all.
So whatever is made from a dataset names its contents, a
`platform/storage/manifest.py::DatasetVersion(dataset, data_digest, split_digest)` taken from the
hold, so it is what the run started on (`DatasetHold.version`, `versions`; `dataset.h5` is not
hashed again, its digest is the manifest's), and every reader compares it with the dataset as it
is now:

| Kept in | Refused by | Error |
|---|---|---|
| the fit record | compare, eval and the report (`trained_methods.py::recorded_model`) | `StaleFitRecordError`, reason `OTHER_DATA` or `OTHER_SPLIT` |
| `datasets.toml` of a result directory, completed or `[failed]` | the report (`comparison_report.py::_read_one`) | `StaleResultDataError(directory, method, datasets, stage)` |

Both are a `StaleOutputError` (`stale_output.py`), whose `stage` is the `ExperimentStage(key,
operation, subject)` that must write the output again. The CLI prints the command under the message,
`dvc repro -f -s <file>:<name>` (`pipeline/rerun.py::rerun_command`), since a plain `dvc repro` may skip the stage. Generating a dataset
again with unchanged config and inputs refuses nothing as long as it writes the same arrays and
split. Its manifest may still differ, since a dense spectral `matrix_norm` can vary in its last
digits from one process to the next; DVC then reruns the stages that depend on it.

Generation always writes, and it overwrites `dataset.h5` (HDF5 mode `"w"`), the manifest
and `split.json` in place: it never stages a copy and renames it into place, and never
deletes the previous dataset (a zarr group is reopened with mode `"w"`, which clears it;
pipeline datasets are HDF5 only). A data-root share
refuses to delete or rename a file a past run opened while it allows an in-place rewrite,
and DVC keeps a dataset's outs (`persist: true`) for the stage to overwrite. An interrupted
build leaves a partial dataset; DVC reruns a stage whose run did not finish, and outside
DVC the next run overwrites it. The same holds for family members
(`generation/family_generation.py::generate_family`), which in addition refuses to start when
its output directory holds a file no member writes (`StaleFamilyMembersError`, listing them),
since it may not delete it.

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
  and building the manifest facts common to both formats except `layout` (`manifest_facts`).
- `generation/generation_log.py` is the operator log of a run. The domain returns its outcomes
  as data and never logs; this module renders them: the planned `RowsCapped` notices when the
  stream opens (`log_planned_notices`), one progress line per batch plus the batch's solve and
  invalid-pair notices as the batch is written (`logged_batches`), one warning per field the
  bindings disagreed on (`logged_scale_summary`), and each strategy's realized description
  once after the commit (`log_strategy_rows`). `render_row_cap` states the cap in its unit (a
  run total for archive pairs, per binding for a solution file); `render_solve_notice` matches
  every `SolveNotice` variant exhaustively.

Both writers return a `StreamedDataset`: the manifest of the arrays, not yet written, the digest of
each raw matrix the rows bind (`matrix_digests`, from the stream's `ScaleSummary`) and the
per-strategy row counts that `SampleWriter` recorded from the batches it actually wrote; `build_dataset` turns them into the dataset's provenance, so nothing is recomputed
from the spec. `source_provenance` is a required argument, filled from the required
`[source] problem` (generation refuses to start without it, naming the config). Once
the arrays are written, `_finish_dataset` writes the manifest once, with the finished
`DatasetPresentation` and the digest of the data (`DatasetStamp`), and raises
`DatasetProvenanceMismatchError` when the manifest's persisted sample count is missing or differs
from the provenance total.

`build_dataset` measures the build (every strategy and the storage writes, on the CPU) and returns
a `GeneratedDataset`: the directory and a `shared/device.py::ResourceUsage` (wall time, peak
memory). The timing is never written into the dataset directory: the comparison
depends on `manifest.json`, so the manifest holds only what the config and the generated data
determine, and two generations of one config write byte-equal datasets, manifest included.
`generate_dataset` keeps the timing through the `GenerationTimingStore` port
(`generation/ports.py`), keyed by the dataset id (`DataConfigFile.id`): it discards the dataset's
earlier timing before the build and writes the new one after the split is pinned, so a generation
that fails part-way leaves no timing, never the previous generation's. It tries the dataset's lock
first, so a refused generation, which leaves the dataset as it is, keeps its timing. (`dvc repro`
removes the timing file itself before it runs a dataset stage.) The production store,
`FsGenerationTimingStore`, keeps it at `<checkout>/timings/datasets/<dataset id>.toml`, the
layout `platform/storage/generation_timing.py::dataset_timing_path` owns.
`generation/default_services.py::generation_timings_for(config_path)` builds it from the
checkout holding a config (`find_checkout_root`: the nearest ancestor with `.git`, else
`CheckoutNotFoundError`); the CLI calls it once per config and hands the store to generation.
The report reads the same layout through an `FsGenerationTimingStore` of the checkout holding
the case config (see Offline cost below). `timings/` is git-ignored: DVC caches and pushes it from the machine that ran
the stage.

The CSR layout is the configured `[output].sparsity_pattern`, which
`generate_dataset` passes to `build_dataset`. `shared` maps to `SHARED_PATTERN` (one
indptr/indices, data of shape (N, nnz)); the stream raises on the first sample whose pattern
differs from sample 0, before the dataset is committed. `ragged` (the default) maps to
`MANY_MATRICES`. The layout is never inferred from the data. The manifest is assembled by
`csr_stream_manifest`; for zarr the shape and layout come from `describe_csr_matrix_group`.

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
keeps `split.json` in the dataset directory, written in place in the JSON DLKit's reader
takes, never through DLKit's rename-based writer; wired as `default_services.FS_SPLIT_STORE`)
as part of the build (`dataset_builder.py::_finish_dataset`), before the final manifest. Between the
two the build writes `members.json` (`platform/storage/matrix_members.py`): the split record of the
split just pinned (`generation/split_records.py::pinned_split_record`, which the report also builds
its `splits.toml` from) named by matrix digest, `MatrixMembers(fit, held_out)`. `pin_split`
always writes and never reads the stored split, which an interrupted build may have cut short;
an unchanged split gives the same bytes. `[split]` changes no generated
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
`REGENERATE_DATASETS_COMMAND`) when none exists; the job's own `data.splits` ratios are
not consulted. `job_materializer.py::materialize_training_job` runs this stage
right after dataset entries are injected.

**Job kinds.** `platform/config/dlkit_bridge.py::load_job_config` reads a job's
`run.type` first: `"pod"` is a neuralls recipe validated into
`platform/config/models/pod_job.py::PODJobConfig` (`[pod]` `rank`, `inner_product`,
`n_snapshots`; nothing else), every other type goes to dlkit's `load_job`. dlkit never
runs a POD recipe. `assignments/train_units.py::trained_assignments` leaves POD
assignments out of training, so a case of POD assignments only has no train unit, and
`assignments/evaluation.py::eval_batch` leaves them out of evaluation with one log line, since
they have no checkpoint; `assignments/job_loader.py::load_dlkit_job` is the one narrowing
point every dlkit stage loads through. In a comparison,
`assignments/assignment_subjects.py::pod_spec_from_assignment` turns the recipe and the
assignment's dataset into an `AMGPreconditionerConfig` with a `PODCoarseningConfig`
(`dataset_dir`, `rank`, `inner_product`, `n_snapshots`), which the comparison fits once per
method; it references no checkpoint. A `train` or `search` assignment becomes a
`NeuralPreconditionerConfig` whose checkpoint ref names the assignment
(`assignment_subjects.py::neural_spec_from_assignment`), so it loads the model that
assignment's `train-*` stage wrote (see trained models below); an `inference` job trains no
model and is `comparison_resolution.py::InferenceAssignmentError(assignment)`. The recipe's inner
product reaches `PODCoarseningConfig.inner_product`, so an energy fit is labelled `W=Ā` and
has its own slug, and two fits that differ only in inner product are distinct methods.
Euclidean labels and slugs carry nothing. A POD rank is a mode count (the coarse
dimension), never an energy fraction.

**What a compare checks, and when.** Each check runs once, as early as it can. The render refuses
what the configs show: two methods of one name (`compare_units.py::case_method_specs`), several
draws of a source that is one fixed vector (`ComparisonDataBinding`), two methods the report could
not tell apart (`pipeline/distinct_methods.py`). `run_compare_unit`
checks what needs data, before it empties the result directory:

| State of a matrix or fit dataset | Error |
|---|---|
| a file it reads is missing: never generated, or no pinned split | `MissingCompareInputsError(missing, key)`, naming `neuralls run <key>` |
| its last build did not finish | `DatasetGenerationIncompleteError(dataset_dir)` |
| no scientific provenance | `MissingDatasetProvenanceError(dataset_dir)` |
| a split that does not parse | `ValueError` naming the file |
| being generated now | `DatasetInUseError(dataset_dir)` |
| generated again, or split again, while the method runs | `DatasetChangedError(dataset_dir)` |

All but the first come from `hold_datasets`, which the report enters too; there a dataset without a
manifest or a split is `StageInputsStale` (`NOT_GENERATED`, `SPLIT_MISSING`). The errors about one
dataset name `REGENERATE_DATASETS_COMMAND`. Then come the trained models
(`require_current_models`), and in `prepare_comparison_batch` the methods, resolved once for the
unit, the planned systems and their inputs. Whether a dataset and its split are current with its
config and sources is DVC's job: the dataset stage's unit holds its `[split]`, so a split edit
reruns that stage. Comparison never generates, splits or trains. A held-out evaluation dataset
declares its own fold in its dataset TOML (e.g. `test_ratio = 1.0`).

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
does not recreate split policy. For each assignment
`evaluation_prepare.py::evaluation_inputs` names the files its `train-*` stage and its
dataset stage wrote: the checkpoint and fit record at the places `TrainedModels` names and the
dataset's pinned `split.json`, which is patched into `data.splits.filepath` — producing one
fully-resolved, assignment-specific `InferenceJobConfig` per child. Nothing is looked up in a
tracking store. A missing checkpoint, fit record or split is `MissingEvaluationInputsError(assignment,
missing)` before any child runs, since regenerating ratios would evaluate a different test
set; the model is then checked as compare checks it
(`comparison/trained_methods.py::require_current_model`), so a model fit on another dataset,
other data of it or another split, or a checkpoint another training replaced, is `StaleFitRecordError` and never scored on a
test fold it may have trained on. `EvaluationInputs.checkpoint` is the archived copy the fit record
names, as in compare, so a training in another checkout never swaps the model under a running
evaluation. There is no `eval-*` stage: evaluation is a view of trained models. The sweep's session
parent is the run dlkit opens; there is no fallback parent run. A failed child lands in
`EvaluationBatchResult.failed`, the session parent is marked FAILED, and `neuralls eval`
exits 1.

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
key `y_pred`, and then hands the normalized payload to artifact staging.
Downstream reporting code does not keep a fallback list of prediction aliases.
Training logs no metric or figure of its own: its tracking store holds only what dlkit
logs live during the job. Parity, residual and error-histogram figures come only from
DLKit's `[plots]` callbacks (training) and `evaluate()` (eval), never from neuralls
plotting code.

Training, eval, inference, comparison, and generation assembly all follow the same
rule: composition may decide which collaborators participate in a workflow, but
it must not absorb low-level IO mechanics, config normalization policy, or
tensor-level runtime behavior.

For MLflow naming, composition propagates one experiment name per case config:
`CaseConfigPath.key.experiment_name`, `neuralls/<case>/<config>` from the config's path, every
experiment under the project's namespace.

Every entry point takes `NeurallsSettings` as a required argument: only the CLI loads settings, and composition never builds settings of its own. The case config path is a `CaseConfigPath` (`platform/config/case_path.py`, re-exported by `composition/config.py`): its constructor rejects a relative path, and the CLI builds it once with `CaseConfigPath.resolve(config)`. `eval_batch` takes it instead of a `Path`, unwraps `.path` (or `.config_dir`) for the preparation code below it, and never resolves anything itself. The session tag `case_config_path` therefore always carries the absolute spelling; the tag is informational only, since an absolute path differs between machines. A dataset input digest is path-independent.

Training and evaluation of one case config both write to that experiment; the entry points
derive it once from their `CaseConfigPath`, so no case config declares experiment names.
Compare and report write no experiment: their results and reports are files, which
`neuralls publish` logs into it.

That experiment lives in the machine's one MLflow store. Each training and evaluation
session resolves it once through
`platform/tracking/mlflow.py::resolve_session_tracking(settings)`: `MLFLOW_TRACKING_URI`,
else the profile's `tracking_uri`, else `<output_dir>/mlruns/mlflow.db`, a fallback it logs
as a warning. The `TrackingStore` then travels down as a value; training and evaluation
patch it into each dlkit job's `tracking.uri`, the only store dlkit reads. No case config
names a store, and the output root comes only from settings or an explicit override, never
from a store.

A train unit's fit record names the run its job logged to
(`_training_artifacts.py::fit_tracking`: `TrackedRun(uri, run_id)`, else `Untracked`), for
viewing only: no stage reads it back. When dlkit reports a `mlflow_tracking_uri` that names
another store, finalization raises `_training_artifacts.py::TrackingStoreMismatchError` with
both URIs, the assignment is `TrainingFailed` and neither file is written, since that run
lives in a store the session does not write to. Two servers are one store when their URLs are
equal; two sqlite databases are one store when their paths resolve to the same file, because
dlkit reports the resolved path; a server and a sqlite database never are.

Each train unit runs as one dlkit sweep of one child under its own session parent run, which
dlkit opens from the session's name and tags. That parent is named by its stage, launch time
and code revision (see MLflow run naming below) and is marked FINISHED when the assignment
trained, FAILED otherwise. Evaluation opens the same kind of session root, one per case
config.

The report's per-system metrics sanitize each method name into an MLflow-safe metric-key
segment (`platform/reporting/report_metrics.py::method_metric_key`) under namespaced keys
such as `iterations/<method>`. Composition does not implement that key policy itself; it
only decides which metrics are written and when.

**Realized facts through execution.** `comparison_execute.py::execute_unit` passes the method's `PreparedMethodPresentation` (looked up in the first execution's `PreparedComparisonPresentation` by method id) to `execute_method_workload`. Facts only the built object knows are read once per matrix right after its single setup and kept as plain `SystemRealization`s on the returned `CompletedMethodWorkload`, so no preconditioner outlives its matrix for the sake of labeling. Group reporting asks `reduce_realized_facts` for the facts invariant over each group; the `CompletedMethodWorkload` carries an `ExecutedMethod` (prepared method plus its realizations, empty when no setup succeeded) and refuses one that belongs to another method or that realizes a system it did not plan.

**Trained models.** A method that loads a trained model binds it only through its checkpoint ref's required `assignment` (`method_data_origin.py::method_data_source(cfg, lookup)`): the model that assignment's `train-*` stage writes, a `TrainedModel(assignment, files, dataset_dir, train_stage)` from `assignments/case_models.py::case_trained_models`, which reads no file but the dataset config. The method's `MethodDataSource` (`NoFitData | InlineFit | Checkpoints`) is thus known from config alone, so the renderer declares each model's checkpoint and fit record as the compare stage's deps. Compare and the report then pass every method through one function, `comparison/trained_methods.py::resolve_method(config, source) -> RunnableMethod(config, origin)`: it reads each model's fit record (`platform/storage/trained_model.py`), refuses one of another dataset, or of other data or another split than the dataset's `manifest.json` and pinned `split.json` give now (`StaleFitRecordError(reason, assignment, stage)`, reason `OTHER_DATASET`, `OTHER_DATA` or `OTHER_SPLIT`: retrain) and gives a network with extra inputs the names its training recorded. The config never names a checkpoint file: `RunnableMethod.trained_checkpoints(settings)` is the `composition/preconditioners/trained_checkpoints.py::TrainedCheckpoints` (the archived copy, `<archive>/<md5>.ckpt`, of the checkpoint each fit record names; never `model.ckpt`, which every checkout of the machine shares and another training may replace after the check) that `PreconditionerService` hands every preload and build beside the config (`UnresolvedCheckpointError(assignment)` for a ref with none). `RunnableMethod.identity()` is the configuration a result records: the canonical config plus `trained_models = {assignment: md5}` from each fit record, so a retrained model makes the old result stale without the report hashing a checkpoint. Before anything runs, `run_compare_unit` checks every input exists and `require_current_models` checks each checkpoint's md5 against its record (`OTHER_CHECKPOINT`: another training replaced it) and that the archive holds its copy (`NOT_ARCHIVED`). The origin is the closed `MethodDataOrigin` (`NoFitData | InlineFit | CheckpointBased`), so the configuration a result records and the one the report expects of it come from one function. Whether a training dataset was generated again since is answered here, from the fit record's digests, and not left to DVC: DVC hashes a dep after the command and never compares it with the hash from before, so it can call a stage up to date whose model was made from the old data (see the dataset hold above). `comparison/config_assembler.py::dataset_directory(data_source, settings)` is the one definition of a dataset's directory (its config's `[output] data_dir`, else the default data root) that the comparison, training and the pipeline resolvers read.

**Presentation preflight.** `comparison_prepare.py::prepare_comparison_batch` resolves each method once for the unit (`resolve_method`, above); `prepare_comparison_entry` gives every system the resolved configs and carries the origins on `PreparedComparisonExecution`. `assignments/presentation_preflight.py` builds each system's typed scientific presentation inside `prepare_comparison_entry`, before any method executes. `describe_method` describes a config through `composition/preconditioners/descriptions.py`: a `NoFitData` method stays a standalone method, and an `InlineFit` method is qualified by its fit dataset (read through the injected `DatasetPresentationLoader`, `Path -> DatasetPresentation`; the batch runners wire `platform/storage/manifest_io.py::load_dataset_presentation`, tests pass an in-memory mapping) and the rows that fit read: a POD fit's train fold of the split pinned now (`SplitStore` port, `split_pinning.py::pinned_train_rows`), cut to `n_snapshots` by the same `PODCoarseningConfig.inline_fit_rows` the inline fit slices with (the POD label's `N`), and a learned local prolongator's count of distinct train-fold matrices (`reference_matrix.train_matrix_count`). A `CheckpointBased` method whose models were all fit on the same folds of one dataset (`TrainedOn`) is qualified by that dataset and the rows of those folds (`fold_rows`); models fit on several datasets or folds (`TrainedOnSeveral`) qualify none, so that method stands alone. So the dataset appears exactly once and the assignment id never does. `prepare_comparison_presentation` runs the cohort through `domain/presentation/planner.py`. Each `PreparedComparisonExecution` carries the resulting `PreparedComparisonPresentation` and, on construction, proves that the presentation's methods are exactly the specs' names in the same order. `prepare_comparison_batch` returns a `PreparedComparisonBatch` (one item per planned system, in plan order), the only type `execute_unit` accepts. No registry id is ever used as a name.

Prepared executions key each resolved data origin by method name and require the keys to match the resolved methods. The method-major schedule rejects conflicting origins for one method across planned systems before execution.

**CLI, log and summary text.** Results carry typed presentations, never display strings: `EvaluationRunResult.presentation` is a `TrainingPresentation`. A compare stage prints its result directory, which ends in the method's result identifier; the `MethodCompleted | MethodFailed` outcome is in its `outcome.toml`. Training and evaluation batches log `render_training_label(presentation)`; the bar charts they upload label each bar with `training_legend` and the label-map JSON stores `assignment_label` beside the machine `assignment_id`. `training_presentations` rejects two assignments that render alike (`IndistinguishableTrainingError`) before any run opens. Per-method and per-matrix log lines in `execute_method_workload` name the method and dataset by their presentations (`datasets` is an explicit argument), and a skipped report group is named by its scope. The `cli-and-logs` scope of `tests/architecture/test_human_facing_text_contract.py` allows no id-bearing log line.

**MLflow run naming.** `tracking/run_specs.py` builds every run spec from typed presentations and returns a `NamedRun` (never text): every session root run (training and evaluation) is `SessionRunName(stage, started, revision)`, rendered `"{stage} · {YYYY-MM-DD HH:MM} · {revision}"` (e.g. `train · 2026-11-18 07:26 · d5d807fe`): `session_stage` maps the `phase` tag value to the stage word (`train`, `eval`, `compare`, `report`), and the revision is the neuralls checkout's commit, `-dirty` only after a code change (`platform/tracking/runtime_environment.py::neuralls_revision`, the same reader `collect_runtime_environment` uses) as a `SessionRevision` (`session_revision`: `OneRevision`, cut to 8 characters with any `-dirty` suffix kept, or `Unreported`, left out); a published compare session whose methods ran at several is `MixedRevisions`, rendered `mixed revisions`. Sessions of one config share an experiment, so stage, start and revision tell them apart; what a training or evaluation session ran on is its scientific title, `session_title`, which `SessionRunTags` renders into the `title` tag and the run description (`mlflow.note.content`) beside `neuralls.config` (the config key's experiment name), `neuralls.stage`, `neuralls.project`, the unchanged `phase` lookup tag and the ISO `started_at`; only a comparison session labels its dataset title as a comparison matrix set. Training and evaluation runs are `TrainingRunName`/`EvaluationRunName` over a `DatasetQualifiedMethodPresentation`. `assignments/assignment_subjects.py::training_subject` describes what an assignment trains (its neural architecture, qualified by its dataset and the train and validation rows of its pinned split the job reads; a POD recipe has no training subject, since the comparison fits it), and `training_presentations` builds all of them before the first run opens, so a missing provenance or architecture name aborts the batch. Tags keep `*_id` and `*_label` apart (`TrainingRunTags.assignment_id`/`assignment_label`).

Comparison plot legends are a separate concern from that MLflow metric-key
policy. `composition.preconditioners.descriptions` builds each display name as a
`ScientificDescription`: the family abbreviation plus *configured* facts (every
algorithmic parameter with defaults included, seeds for aSA/BAMG, scheduling
controls only when non-default, a neural model's validated `architecture` name, taken only from the job registry entry's `architecture`) and
*realized* facts read from the constructed `torchalg` object (the realized coarse
dimension of aggregation, target-dimension and POD-SA AMG and, for aSA/BAMG, the realized level
count; POD realizes nothing, since its configured rank is its coarse dimension). No fact is dropped for
length. Figures render the structured objects under the case's
`notation_policy` (`[comparison_baseline.presentation]`, parsed into `CaseConfig.presentation`,
which `run_report_unit` passes to the report sink's constructor), at the
final Matplotlib call (`platform/reporting/figure_text.py`). The case's `[comparison_baseline.figure_style]` (`FigureStyleConfig`: x-label rotation, distribution row limits, `show_titles`) is `CaseConfig.report.figure_style`, which `run_report_unit` passes to `FileReportSink` the same way. Composition supplies
only validated workflow provenance: a fit inside the comparison carries its fit dataset. The comparison matrix set remains the scope for every method.
The figure sinks keep solver results and style metadata keyed by
their original preconditioner key and pass a typed `Legend`; they never re-key
results by presentation text. An assignment-generated
preconditioner's key is the derived name of the method its job builds, never the optional
display name. The render refuses two methods of one key
(`compare_units.py::case_method_specs`, `DuplicateMethodNameError`), and execution rejects missing,
duplicate, or unexpected evaluation entries as well as a solver result carrying the wrong
key. Two methods with identical compact structured facts raise
`DuplicateMethodPresentationError` at preflight, before any method executes; no stable key is
ever appended to a label.
Group reporting takes the dataset presentations (`report_all_levels(datasets=...)`)
and states each group's scope as a typed `GroupScope`. This keeps labels
truthful to what was built, distinguishes equal-rank bases fitted on different
datasets, and preserves a one-to-one mapping even when generation or training is
skipped.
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
further separate concern, driven by `domain/solver/models/plot_style.py::PreconditionerPlotStyle.color_key`
alongside `.family`. `comparison_run.py::execute_method_workload` and the report's
`postprocessing/report_inputs.py` populate it via `platform/config/models/preconditioner_family.py::pod_color_key`, which reads the raw (unresolved)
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

**Planning.** Comparison consumes hashes and never changes datasets: while it holds them
(`hold_datasets`), `composition/comparison/plan.py::plan_comparisons`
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

- `[[comparisons]]` requires a single-matrix dataset (else `DatasetShapeError`, `reason`
  `comparison_needs_single_matrix`). Its one matrix is in both
  the train and the test fold, so provenance is `SharedSingleMatrix`; the
  pinned split holds out only the RHS rows used by the `dataset` kind.
- `[[comparison_sweeps]]` requires a multi-matrix dataset (else `DatasetShapeError`,
  `sweep_needs_multi_matrix`). Its `selector`
  (`FirstNSelector(n)` or `FractionSelector(p, seed)`; `p = 1.0` is every
  held-out matrix) chooses among the *held-out matrices*: `FirstNSelector`
  takes the first `n` in ascending matrix-id order and needs at least `n` held-out
  matrices, `FractionSelector` samples `round(p * count)` matrices with
  `numpy.random.default_rng(seed)`; fewer than `n` or an empty selection is a
  `MatrixSelectionError` (`fewer_held_out_than_first_n`, `selects_no_matrix`).
  Provenance is `HeldOutMatrix(matrix_id, ...)`.

Every system solves on a matrix of its own `matrix_dataset`, so
`PlannedSystem.provenance` is always `SharedSingleMatrix | HeldOutMatrix`. An
external RHS (`raw_rhs` / `raw_lhs`) is applied to that native matrix and must
match its dimension: the raw handlers' `validate` compares the file's vector
length (and bounds-checks `sample_index`) with
`platform.storage.dataset_shape.system_dimension` and raises a `ValueError`
naming the file, the length found and the size expected. It raises out of
`prepare_comparison_batch`, so the compare unit executes no method and writes no outcome.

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
(`rhs_count` must be 1; `ComparisonDataBinding` refuses another when the case is parsed). `gaussian` and `sinusoidal` are generated and seeded;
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
The mask is part of the dumped source params and of the system's `RhsRecipe`.

`config_assembler.resolve_comparison_config` is the disk edge of the pure
`bind_comparison_config`: it refuses a case without `[comparison_baseline]`, resolves the
matrix dataset directory, then binds the case's `CompareSettings` to the planned system.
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
workload peak memory. The method's path-free data evidence is in `presentation.toml`. Its
`[fit]` table is the method's fit stage, a `FitStage` (`NotApplicable`, `MeasuredFit`, a
`HISTORICAL` `Known` or `Unavailable`; see `platform/README.md`): a fit that does not apply
stores only its status, a measured one its timed samples and device, a historical one its
seconds, and an unavailable one its reason and no number. `execute_method_workload` records it
once per method (not per matrix; `comparison_run.py::_offline_fit`): a POD or POD-SA fit
inside the comparison reads the train fold of the split pinned now (`SplitStore`,
`FS_SPLIT_STORE`), which is also the only split it fits on, and its fit stage is a
`MeasuredFit` (`_method_fit.fit_cost`, `domain/solver/measurement-protocol.md`); a
`CheckpointBased` method's is the sum of its models' recorded training wall times
(`CheckpointBased.fit_cost()`, `Known(seconds, None, HISTORICAL)`), since compare trains
nothing.
Compare reads no generation timing and stores no generation cost.

**Offline cost.** The report completes each method's offline cost, an `OfflineStages` of a
`GenerationCost` and the stored fit (`StoredMethod.offline`). The generation stage is
`comparison/postprocessing/generation_share.py::generation_share(origin, splits, timings)`:
`NotApplicable` for a method with no fit data, for a `CheckpointBased` one trained on one
dataset (`TrainedOn`) that dataset's generation times the share of the folds its training
read, `Unavailable` when its models were trained on several (`TrainedOnSeveral`), and for an
`InlineFit` its fit dataset's
generation (the timing generation kept, `timings/datasets/<dataset id>.toml` of the checkout,
read through the `GenerationTimingReader` port from the timing files `ReportInputs.fit_timings`
names, the very files the `report-*` stage declares as deps; a malformed one is
`InvalidGenerationTimingError`, a missing one `MissingGenerationTimingError`)
times the share of the pinned split's rows in the train fold it read (`TrainShareOfGeneration`
with its `TrainShare` and `FitFolds`). Because the report charges it, a new generation timing
reruns the report and never a compare. The whole duration, the share and the folds travel with
the cost. A dataset with no generation timing, no pinned split or an empty train fold leaves
that generation `Unavailable`, never zero. Data I/O is
not serialized as a cost or metric.
The frames remain canonical for realized setup/solve events and their timing,
outcomes, repeats, per-event memory, and attempted/converged counts. The
summary remains canonical for planned membership, missing system IDs, and the
method-lifetime peak, which are not reconstructible from only those event
frames.

A compare unit runs in one process and writes one result directory.
`compare_method.py::run_compare_unit` holds the unit's datasets, empties the directory, prepares the unit's systems
(`prepare_comparison_batch`), resolves the solver device and the fit device
(`comparison_execute.py::batch_fit_device`), warms both, and hands
`comparison_execute.py::execute_unit(batch, *, sinks, hold, device, fit_device)` a
`MethodSinks(results, failures)`: `platform/reporting/result_directory.py::FileBenchmarkMethodSink`
for the completed workload and `FileWorkflowFailureSink` for a failure, both bound to that
directory. `execute_unit` requires the unit's systems to solve with exactly one method
(`UnitMethodCountError` otherwise), streams its matrix workloads and runs
`execute_method_workload` with the method's coarse space, fitted first (`fit_method`) outside
any failure handling: a fit's compute failure is already data, so whatever else the fit raises
is an input or a bug. Only an error of `comparison_execute.py::METHOD_FAILURES` while the method
executes is its result, today `RealizedFactCaptureError`, a built preconditioner whose realized
facts could not be read for a compute failure (`shared/device.py::is_compute_failure`: a
`COMPUTE_FAILURES` error or running out of memory; any other error reading them is a bug and
raises as it is): it is recorded as the `[failed]` outcome with its own context (phase,
method, dataset and matrix id) beside its `exception_type` and `reason`, and raised as
`MethodExecutionFailed`, which `run_compare_unit` logs before returning the outcome the
directory records. Every other error (a `MatrixInputError` when a matrix's systems could not be
read, a fit's unreadable train fold, a dataset generated again meanwhile, a persistence failure, a bug) raises and records nothing,
so a rerun reads the inputs again; so does every error before execution (a config that does not
load, a dataset not generated). A completed method writes its artifact set, `environment.toml` (the runtime
environment collected on the solver device, see `platform/README.md`, and `measured_at`, the UTC
time read just before the method executes), `datasets.toml` and, last, the `[completed]` outcome; a
failed one writes `datasets.toml` and its `[failed]` outcome. The clock is
read here, in the shell, and handed to the sink as a `MeasuredAt`. No tracking store is opened.

The DVC pipeline runs each unit as its own `compare-*` stage through `neuralls stage` (see
`pipeline/README.md`), whose work is `run_compare_unit`.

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
builds DLKit loaders; `compare_method.py::run_compare_unit` resolves the model device once and
passes it through `execute_unit` to `execute_method_workload`, and every method's loaders, memory
observer and neural POD prediction use it; it decides no classical solve's device. The POD fit runs
on the separate fit device, which `assignments/comparison_execute.py::batch_fit_device` resolves once
per unit. `run_compare_unit` warms the solver device and, when it differs, the fit device once
before the method runs. A builder never builds a default loader: a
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

One check runs before anything executes: `compare_units` refuses two compare methods with one
result identifier (`DuplicateMethodNameError(key, name, methods)`), since both would write one result
directory, and `method_major_schedule` rejects one method name with differing data origins or
matrix and solver semantics across the unit's systems.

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

Composition never constructs MLflow objects for evaluation: its client comes from one injected
`TrackingServices` (`tracking/services.py`, implemented by
`platform/tracking/services.py::MlflowTrackingServices`). The CLI passes `MLFLOW_TRACKING`
explicitly to `eval_batch`; tests substitute a services object built over a fake client
factory. Training opens no client of its own: dlkit logs its job, and neuralls only sets the
final status of the session parent dlkit opened, and of a child whose output it discards
because its dataset changed (`platform/tracking/mlflow.py::terminate_run`). Nothing in neuralls looks a model up in a tracking
store: a trained model is the files its `train-*` stage wrote.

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
set is that set's group again (its directory, if any, only holds the narrower scopes' directories).
A reported matrix-set or all-matrix-sets group therefore pools several recipes or several matrix
sets: it emits only the scale-free per-pair views, the ECDFs, performance profiles, paired scatter
and speed-ratio CDF, each one `__mixture` figure pooled over all the group's systems whose card
`cohort` names what it pools (`domain/solver/reporting/cohorts.py::mixture_label`: "equal-weight
mixture of <recipe keys>" for several recipes, "pooled over <k> matrix sets" for one recipe over
several sets, both joined by "; " for several of each): each pair counts once, whatever its class
(`platform/reporting/cohort_variants.py`). Run counts, success rate and iteration statistics are
written as metrics only at class-level scopes, since pooled they depend on the mixture's weights.
The class level also emits a full-cost figure (`full_cost_breakdown`): each method's offline generation and
fit (the generation share the report charges and the `[fit]` of its stored `summary.toml`, see
Offline cost above), paid once per artifact, stacked on
the pair setup and solve seconds of that group's workload. A report never recomputes the fit, so
a result stored without the `[fit]` table cannot be reported. A method whose offline stage has no recorded number is drawn without
that segment and labelled as having an unknown full cost.
The class level also emits the offline break-even figure and table (`breakeven_full`): for every method
whose offline cost (generation plus fit, the same stages) is known, against every other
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

## Stage functions: DVC orders them, nothing in neuralls chains them

There are five stage functions, each the work of one kind of stage. No neuralls
function sequences them: the rendered DVC pipeline (`pipeline/README.md`) orders the
`family-*`, `dataset-*`, `train-*`, `compare-*`, `report` and `scaling-*` stages and decides which are stale, and on
the compute machine `dvc repro` runs them, each in its own `neuralls stage` process.

1. **Generate** — `generation/process_data.py::generate_dataset()`, by a `dataset-*` stage. It
   writes the one dataset of its unit, replacing an existing one; it keeps no identity and never
   skips. The generation's timing goes to the `GenerationTimingStore` it is given; the report
   reads the same `timings/datasets/<dataset id>.toml` back for the offline cost.
2. **Train** — `assignments/training_batch.py::train_unit()`, by a `train-*` stage. It
   dispatches dlkit's own "multirun"/sweep mechanism with one child and rewrites the
   assignment's checkpoint and fit record. This is the *only* training implementation.
3. **Compare** — `assignments/compare_method.py::run_compare_unit()`, by a `compare-*` stage. It
   runs the one method of its unit and rewrites that method's result directory.
4. **Report** — `assignments/comparison_report.py::run_report_unit()`, by the `report` stage. It
   rewrites the case config's report directory from the result directories compare wrote.
5. **Scaling** — `assignments/scaling_report.py::run_scaling_unit()`, by a `scaling-*` stage. It
   rewrites one analysis's directory from the reports of the experiments it names.

Each runs in a process of its own, so no CUDA allocator state passes from one to the next.
Within the training sweep, `train_unit` registers a dlkit `LifecycleHooks` callback
(`training_batch.py::_ChildUsage`) that measures the child's wall time, which becomes the fit
record's `wall_time_s`, and calls `shared.device.release_device_memory()` after the child,
success or failure. Without this, a CUDA-heavy child's OOM (or even just a high memory peak)
leaves the caching allocator holding those blocks for whatever runs next in the process,
turning one real failure into a cascade of identical-looking ones. A child the hooks never saw
dispatched is `UnmeasuredChildError`.

Training assumes generation already ran and never generates a dataset itself: a train stage's
inputs (`assignments/train_inputs.py::train_inputs`: the job, the dlkit profile files it
merges, the shared dlkit tracking config, the dataset config and the dataset's `dataset.h5`,
`split.json` and `manifest.json`) must all exist, else
`MissingTrainInputsError`, so generation stays the single place a dataset is written. dlkit
merges every dlkit job patch variable (`DLKIT_<SECTION>__<key>`) into each job it loads, so with one set the job
files would not be the stage's whole input: render and every stage refuse to run
(`platform/config/dlkit_bridge.py::require_no_dlkit_overrides`, `DlkitOverridesError`; every
stage once in `pipeline/stage_start.py::start_stage`). No stage keeps a reuse check or a force
switch: every train, compare and report rewrites its outputs, and deciding whether a model, a
method's result or a report is current is DVC's job, through the `train-*`, `compare-*` and
`report-*` stages. There is no CLI override for job config content (e.g. epochs): a smoke test
points at its own job TOML.
