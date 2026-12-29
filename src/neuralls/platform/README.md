# Platform Module

The platform package isolates external integrations and side-effecting helpers.

## Package Map

- `config/`: settings, config-validation context, registry resolution, TOML loaders and the thin DLKit job loader adapter. `loaders/` holds one module per config kind (`case.py`, `case_file.py`, `dataset.py`, `family.py`), `config_sets.py::expand_config_sets` (the shared right-hand-side and method sets a case names become the entries they hold before the case is validated, so `CaseConfig` and the units know no set; each set is validated where it is read, so `InvalidConfigSetError` names the case and the set), `toml_file.py::load_raw_toml` (`ConfigSyntaxError` names a file that is no TOML) and `symbolic.py`, the loads of a render (`InvalidCaseConfigError` names a case that fails its validation), so a stage's code holds only the kind it reads. Each separates reading from validating: `parse_case_config(raw, ctx, read_config)` and `parse_data_config(raw, ctx)` take already-read mappings and touch no file unless the `read_config` callback does (it supplies the raw TOML of every set, dataset config and sweep spec the case names, so in-memory callers pass a lookup), and `load_case_config` / `load_data_config` are their disk edges. `case_file.py::parse_case_file(raw, ctx, read_config)` reads a whole case file as a `models/case_file.py::CaseFile(case, analyses)`: `[[analyses]]` as the analyses and every other key through `parse_case_config`, whose model forbids unknown keys; `load_case_config` goes through it and returns the case, so a file a render accepts loads there too. `loaders/case.py` and `CaseConfig` know no analysis: they are in the code deps of the train, compare and report stages, which an analysis model there would rerun for every edit to an analysis. A dataset is named by a `models/dataset_source.py::DatasetSource`, `DatasetFile(path)`, `SweepMember(sweep, value)` or `DatasetUnit(path)`, the unit of the stage generating the dataset, read without its header; each is parsed from and written back to `{path = ...}`, `{sweep = ..., value = ...}` or `{unit = ...}` by one codec (`parse_dataset_source`, `dataset_source_to_toml`, the pydantic `DatasetSourceField`); the codec takes only those keys, `dataset_source_to_toml` writes each path through an optional path writer (`str` by default), and without a context (a persisted source) only absolute paths. A source's identity (its `canonical` form, `dataset_source_digest`) is the content digest of the config it names, the file's, the rendered member's or the unit's, so listing another value in a spec leaves every existing member's identity unchanged; where a config holding a source is persisted to be read back (a method's `method_config.toml`), the source keeps its codec form instead. `load_data_config(source, settings)` is the one reader of a dataset config: a sweep member is rendered in memory by `sweep_expansion.py::sweep_member_raw` (the spec with its one list-valued strategy field set to the listed element equal to `value` in type and value, its id from `id_template`, which must hold `{value}`, or `<id>-<value>`) and anchored at the spec. A `[[datasets]]` entry's id is always the id its config declares. Path validators call the pure `context.anchor(value, ctx)` (also `expand_config_path`, `expand_config_glob` which anchors only the prefix, `expand_path_field`): it substitutes `${NEURALLS_*}` (a name that is no `RootVariable` is `context.UnknownPlaceholderError(name)`, an unset optional root `context.RootNotConfiguredError(variable)`), takes the path of a `file:` / `sqlite:` URI (`file://` with a host is rejected), expands a leading `~` from `ConfigContext.home_dir` (`~user` is rejected), rejects a Windows absolute path on a posix host, a posix-absolute path on Windows and a drive-relative path (`C:x`) everywhere, joins a relative path onto `ConfigContext.config_dir` and normalizes lexically with `os.path.normpath` (`..` collapses also in absolute paths, so `link/../x` does not follow `link`). It never reads the filesystem, the working directory or `$HOME`, so symlinks below the config directory are kept. The disk edges (`load_case_config`, `load_data_config`) build their context with `ConfigContext.for_file(path, settings)`, which resolves `config_path` and reads `Path.home()`. `load_symbolic_case_file(path, roots)` is the same case-file load (`parse_case_file` behind both) with `ConfigContext.symbolic(path, roots)`, so every machine loads the same config: `context.SymbolicRoots.for_checkout(repo_root)` (resolved, like the config path `ConfigContext.symbolic` resolves, so a checkout reached through a symlink or a mapped drive still holds its own configs) stands one sentinel in for each data root (`sentinels`, keyed by `settings.RootVariable`) and one for `~` (`home`), all under `<filesystem root>/__neuralls_symbolic__` so none lies under `repo_root` or under another, and its `settings` hold the sentinels and no tracking store; no profile, environment variable, env file, home directory or data file is read, only the case TOML and the dataset configs and sweep specs it names. `load_symbolic_data_config(source, roots)` is the symbolic form of `load_data_config`, the source's file resolved first, and `load_symbolic_family_config(path, roots)` the only disk edge of a family config (`parse_family_config`), a sweep member rendered in memory as in the real load. Configs come from the checkout, so every config a symbolic load reads, the case, dataset config or family config loaded (resolved) and each dataset config and sweep spec a case names (lexical), lies inside `repo_root`, else `loaders.symbolic.ConfigOutsideRepositoryError(path, repo_root)` is raised before that file is opened: a config under a data root, `~` or a machine's own directory is one. `RootVariable` (`NEURALLS_RAW_DIR`, `NEURALLS_PROCESSED_DIR`, `NEURALLS_OUTPUT_DIR`, `NEURALLS_ARCHIVE_DIR`) is the one list of root names; the archive root, like the raw root, is optional in `NeurallsSettings` and the profile (`archive_dir`), and is the write-once checkpoint archive training keeps every model in: its `field` is the `NeurallsSettings` field, its `placeholder` the `${NEURALLS_*}` text a config writes. An in-memory caller passes any `config_path` and `home_dir`, even relative ones that do not exist, and gets relative results. A validator anchors whenever a context is given; a model built without a context is taken as already anchored. `resolution.py` helpers (`resolve_local_path`, `expand_user_path`) serve non-validator callers only. Path-origin rule for everything outside the validators: a path typed on the command line (and `NEURALLS_ENV_FILE`, which stands in for `--env-file`) anchors at the working directory, and only the CLI does that (`resolve_user_path`, `profile.resolve_typed_profile`); a value written in a file anchors at that file's directory (case values at the case directory; `resolution.resolve_local_path(base_dir=...)` and `resolve_registry_path` take the base as a required argument, never a working-directory fallback); a root from an environment variable, an env file or the stored profile must be absolute after `~` expansion (`resolution.require_absolute_user_path`, applied by `settings.load_case_settings` and `profile.load_profile`; the error names the variable or profile field), and so must a sqlite tracking store's database (`config/tracking_store.py`). `NeurallsSettings` and `ProfileConfig` are pure: a model built in memory keeps its paths as given; `resolution.resolve_path_context` only picks roots (an override wins) and keeps them as given, since every input is already absolute where it comes from disk. `units.py` narrows a case config to the unit one stage reads, so an edit to a part a stage never reads leaves its unit unchanged: `compare_methods(case)` lists the compare methods in case order, each declared preconditioner once by `name` (`PreconditionerMethod`), then every assignment no preconditioner's checkpoint ref claims (`AssignmentMethod`, by its `shared.types.AssignmentId`); `narrow_to_method(case, method)` keeps that method's preconditioner entries or assignment, the assignments its checkpoint refs claim with their jobs, the datasets those assignments and the systems name, both system lists and every other compare setting, with `report` and `presentation` at their defaults (a method that is none of the case's raises `UnknownCompareMethodError(method, available)`); `analysis_units.py::narrow_to_analysis(file, analysis)`, apart from `units.py` so no other stage's code holds an analysis model, is an analysis unit, a `CaseFile` of the one `[[analyses]]` entry of that `shared.types.AnalysisId` and the notation, everything else at its default, since an analysis reads other experiments' reports and nothing of its own case (an id the case lacks raises `UnknownAnalysisError(analysis, available)`), written by `unit_writer.py::analysis_unit_document`, the only unit document that writes `[[analyses]]`; `models/analyses.py` holds the entries: `ScalingAnalysis(kind = "scaling", id, points)` with at least two `ScalingPoint(experiment)`, each experiment written `<case>/<config>` and read as its `CaseConfigKey` (`ExperimentRefFormatError(value)` otherwise; one experiment named twice is `RepeatedScalingPointError(analysis, experiment)`), `type Analysis = ScalingAnalysis`, and a case that declares an analysis beside `[[assignments]]`, `[[comparisons]]` or `[[comparison_sweeps]]` is refused (`case_file.py::AnalysisCaseExperimentError(analyses, tables)`, `tables` those at fault; two analyses of one id are `RepeatedAnalysisIdError(analysis)`), because the analysis writes under the report directory a case with systems owns as one out; `narrow_to_assignment(case, assignment)` is a train unit: the assignment, its job and its dataset, and the case's notation (training renders its run names with it and with the assignment's `display_name` and the job's `architecture`), with no systems and the compare and report settings at their defaults, so retuning a solve or restyling a report never retrains (an assignment that is none of the case's raises `UnknownAssignmentError(assignment, available)`); `report_unit(case)` keeps every preconditioner and assignment with its job and dataset (naming an assignment-generated method reads its job config and dataset directory), `report` and `presentation`, and drops the systems and every other compare setting to their defaults, since the report reads planned systems, solver settings and results from what compare stored. A unit is validated by field name from the original's validated parts, which reruns every case-level validator (`model_copy` would skip them). `unit_writer.py` writes a unit back as config TOML without writing a file, through one walk over the config model: `compare_unit_document(case, location)` (without the report settings and the notation), `report_unit_document(case, location)`, `train_unit_document(case, location)` (only its assignments, jobs, datasets and notation, as `[comparison_baseline.presentation]`), `data_unit_document(config, location)` and `family_unit_document(config, location)` are the mappings that `load_symbolic_case_file`, `load_symbolic_data_config` and `load_symbolic_family_config` read back, at `location`, to an equal config, what is left out at its default and a case's datasets and jobs named by their data-level units (`pipeline_files.py::dataset_unit_path`, `job_unit_path`; `cited_units(case)` lists them, and refuses a checkpoint ref with its own `config_path` as `CheckpointJobConfigError`). `job_unit.py::read_merged_job(path, roots)` is the document of a job unit: the raw job over the profiles its `[run]` names, which `load_job` loads to the job it loads from the original; a dlkit job naming any other file is `JobNamesFileError`, since no stage would depend on that file: a path dlkit resolves, an absolute path, a `file:` URL, or any value of `data.root` (also `root_dir`), `model.checkpoint`, `search.storage` or `training.resume_from_checkpoint`. So the written unit is the same file on every machine. A dataset unit of a sweep member is the member's whole rendered dataset config, `[split]` included, so its stage reads one file. A model's allowed extra fields (a generation strategy's own options) are written after its declared ones, their text verbatim, and a text field marked `context.PATH_TEXT` in its metadata (`context.OptionalPathText`, a glob or a path held as text, anchored at validation by its own `BeforeValidator`; `[source]` paths, strategy and generation-level globs, `parameters_paths`) writes every text leaf like a path, so whether a text is a path never depends on how the running OS parses it. Every field of a written part is written, defaults included, so a changed source default shows in the unit's diff; each model's python-mode dump supplies keys (aliases such as an assignment's `dataset` and `job`) and serializers (the report reference), the `[[datasets]]` entries are flat source keys without `id` (the loader reads it from the dataset config), and `compare`, `report` and `presentation` are joined into the one `[comparison_baseline]` table by `models/experiments.py::comparison_baseline_table`, the inverse of its split (a key two parts would share is `ComparisonBaselineKeyClashError(keys)`). A path field whose serializer dumps it as anything but a path is `PathDumpedAsTextError(field, dumped)`, and a field that dumps as None, which TOML cannot write, while not holding its default is `UnwritableNullError(field)`, since leaving it out would load the default. `UnitLocation(path, roots)` is the unit file, inside `roots.repo_root` (`UnitOutsideRepositoryError` otherwise); its `path_text(path, field)` writes every path field, dataset sources included: a path under a sentinel is its root's placeholder (`${NEURALLS_PROCESSED_DIR}/pod-ds`, the root itself bare), a repository path is posix and relative to the unit's directory (`../../configs/jobs/job.toml`), and any other absolute path, a `~` one included, is `StrayAbsolutePathError(path, field)` with the dotted TOML location (`jobs[0].path`), since no other machine could read it. `checkout.py::find_checkout_root(config_path)` returns the `CheckoutRoot` of the nearest ancestor holding `.git` (a directory in a clone, a file in a linked worktree), else `CheckoutNotFoundError(config_path)`; the layout of the stage records kept in its workspace belongs to the storage module that writes them (`storage/generation_timing.py::dataset_timing_path`).
- `config/models/`: Pydantic models for TOML sections. `comparison.py`'s RHS source models share `RhsSourceModelBase`, whose `mask: RhsMask` (`NoMask | RandomMask`, discriminated by `kind`) is available on every kind. The source models only hold configuration; `composition/comparison/recipes.py::rhs_recipe` turns one into its typed `RhsRecipe`. `OutputConfig.matrix_format` (`MatrixFormat`, default `csr`) selects the storage format of the system matrix for a dataset; it is the single declaration of that default. `OutputConfig.sparsity_pattern` (`SparsityPattern`, `shared` or `ragged`, default `ragged`) selects the CSR layout. The preconditioner configs are split by concern: `preconditioner.py` (the preconditioner variants, `PreconditionerType`, and `iter_checkpoint_refs` / `referenced_assignment_ids`, the one walk of the `(label, ref)` pairs a preconditioner list's checkpoint refs expose), `checkpoint_refs.py` (`NeuralCheckpointRef`, whose required `assignment` names the case assignment whose `train-*` stage writes the model, the only binding a ref has, plus an optional `config_path` to the job config dlkit rebuilds the network from; unknown fields are refused, so a ref never names a checkpoint file: that file lies at each machine's own place and compare hands it to the build beside the config, `composition/preconditioners/trained_checkpoints.py`; `CheckpointRefBearing`, the protocol of every config with refs), `coarsening.py` (`PODCoarseningConfig` has no checkpoint fields: its basis is fitted once per method inside the comparison; its `inner_product` is an `InnerProductKind`, the fact `W`, energy weighing the fit by the train-fold mean matrix and adding `_energy` to the slug; its slug ends with `_data_<fit dataset directory name>`, so equal-rank POD methods on two datasets keep distinct keys; `LocalPODSACoarseningConfig` (`method = "local_pod_sa"`, POD-SA) is torchalg's learned local prolongator, fitted in the comparison on the distinct train-fold matrices of its `dataset_dir` from `ritz_per_member` (`r`), `eta` (`η`, the relative singular-value floor), `theta`, `snapshots_per_member`, `cg_steps` and `seed`, every one of them and the dataset directory name in its `localpodsa_…_data_<dir>` slug; an AMG with it refuses `smoother_omega`, since torchalg's preset fixes the spectral Jacobi damping, and `preconditioner_family` gives it its own `PreconditionerFamily.POD_SA`, rendered "POD-SA", while `pod_color_key` still colours it by fit dataset), `pod_job.py` (the `run.type = "pod"` recipe; its `[pod]` table is `GlobalPODSection` (`kind = "global"`, the default when `kind` is absent: `rank`, `inner_product`, `n_snapshots`) or `LocalSAPODSection` (`kind = "local_sa"`: a required `n_levels` of at least 2 plus the `LocalPODSACoarseningConfig` fields), discriminated by `kind`), `slugs.py` (`slug_number`/`slug_text`) and `fact_roles.py`. Every config renders its own identity key through `slug()` (`checkpoint_slug()` for anything with a checkpoint ref); `BasePreconditionerConfig.name` is that slug. `AdaptiveSAPreconditionerConfig`'s `n_pre`/`n_post` (symmetric Gauss-Seidel sweeps of its cycle, V(1,1) by default) enter its slug as `_pre<a>_post<b>` only away from V(1,1), so aSA names stored before the sweeps were configurable are unchanged. `family.py::FamilyConfigFile` is a family config (`[family]` discriminated by `kind`, `[members]` with non-empty, unique, disjoint `construction_seeds` and `held_out_seeds`, `[output] dir` anchored like any config path); its `matrix_family()` converts `[family]` to the domain `MatrixFamily`, whose constructor checks the bounds, and validation calls it once so a bad value fails at load.
- `config/models/analyses.py`: a case's `[[analyses]]`, work over the reports of other experiments. `type Analysis = ScalingAnalysis`, the closed union a second kind joins as a variant discriminated by `kind`. `ScalingAnalysis(kind = "scaling", id, points)` has at least `MIN_SCALING_POINTS` points, each a `ScalingPoint(experiment)` whose `ExperimentRef` is written `<case>/<config>` and read as a `CaseConfigKey` (`ExperimentRefFormatError(value)` otherwise), so an analysis holds no path into another experiment's outputs; one experiment named twice is `RepeatedScalingPointError(analysis, experiment)`. A case with analyses declares no assignment and no comparison (`case_file.py::AnalysisCaseExperimentError`, raised when the whole file is validated as a `CaseFile`), so its `reports/<case>/<config>` holds only `scaling/<id>` directories and no report of its own. `analysis_units.py::narrow_to_analysis(file, analysis)` is the unit of one analysis, the entry and the notation its figures render method labels with (`UnknownAnalysisError`), written by `unit_writer.py::analysis_unit_document`
- `storage/`: filesystem, workspaces, dataset I/O, and storage validation helpers
- `storage/array_store.py`: `ZarrArrayStore` and `Hdf5ArrayStore`, the dense backends of the `ArrayStore` protocol (defined in `domain/generation/ports.py`, so the domain depends on it without importing platform). Arrays are created at full shape; `close()` raises `ValueError` naming any array with unwritten rows. A one-dimensional array is a single chunk, so row kinds and matrix indices do not create one file per row.
- `storage/errors.py`: `_raise_storage_error`, the OSError translation every storage module shares.
- `storage/dense_stream.py`: streamed dense persistence for `zarr` and `hdf5`. `open_dense_array_store()` opens the store that the streamed writer fills, and `dense_stream_manifest()` assembles the manifest from the shapes the writer reports; the build writes it.
- `storage/family_members.py`: `member_path`, `write_member` (in place) and `files_under`, the `<role>/member-<seed:03d>.npz` layout of parametric family members (see `storage/README.md`).
- `config/machine_vars.py`: reads and writes the git-ignored `pipeline/machine.yaml` (`read_machine_vars`, `write_machine_vars`), validating it through a Pydantic boundary model into `domain/pipeline/machine.py::MachineVars`; a missing file is `MachineVarsMissingError`, a malformed one `InvalidMachineVarsError`, each naming `neuralls pipeline machine`.
- `process_threads.py`: `apply_threads(threads)` caps torch's intra-op pool and every BLAS/OpenMP pool (`threadpoolctl.threadpool_limits`) at `threads` and, on Linux and Windows, pins the process (psutil `cpu_affinity`) to the first `threads` CPUs it may already run on, returning `Pinned(cpus)`; fewer allowed CPUs than `threads` is `InsufficientCpusError(threads, available)`, raised before anything is applied. On another OS (macOS) it returns `Unpinned()`. `neuralls stage` calls it once at startup.
- `installed_packages.py`: `installed_version(distribution)` and `installed_commit(distribution)` (the VCS commit in its `direct_url.json`), each None when there is none; the stage's runtime-version check and a compare method's runtime environment read installs only through them.
- `storage/dvc_lock.py`: `read_dvc_lock(path)` reads a checkout's `dvc.lock` (`domain/pipeline/revision.py::DVC_LOCK_FILENAME`) through a Pydantic boundary model into `domain/pipeline/lock.py::DvcLock`, keeping each stage's deps and outs with their md5 and ignoring the rest of an entry (command, params, sizes); no file is `NoLockFile`, and a file that is no YAML, a stage name outside `[a-z0-9-]+` or an entry without its path or md5 is `InvalidDvcLockError(path, detail)`. `read_experiment_locks(checkout, key)` reads the lock beside an experiment's `dvc.yaml` and the data stages' into `ExperimentLocks`, or raises `NoExperimentLockError(key)` when the experiment has none, and `locks_document(locks)` is the `{"experiment": {name: {"deps": [...], "outs": [...]}}, "data": {...}}` mapping a publish logs as `dvc.lock.json`.
- `storage/dvc_files.py`: `read_dvc_files(checkout)` is the stage names of every rendered `dvc.yaml`, by file, and `read_experiment_stages(checkout, key)` those of one experiment, none when its file is gone (`InvalidDvcFileError(path, detail)`).
- `dvc_command.py`: `run_dvc(arguments, checkout)` runs the DVC installed beside this interpreter as a child process, with this environment's scripts first on its `PATH`, so each stage's `neuralls` is the one that started it, and returns its exit code, a Ctrl-C included: it waits until DVC has stopped, never kills it; `DvcNotInstalledError` names the dependency group to install.
- `dvc_hash.py`: `dvc_md5(path)` is the md5 `dvc.lock` records for the file or directory at `path` (a directory's ends in `.dir`), computed by `dvc_data`, the library DVC hashes outs with; it needs no DVC repository and writes nothing. The only module that imports DVC's Python packages, inside the function because only the `pipeline` dependency group installs them (`DvcNotInstalledError` otherwise). It applies no `.dvcignore`, so an out holding an ignored file never has the recorded md5.
- `config/pipeline_files.py`: where each `dvc.yaml` and `dvc.lock` of the checkout lies, and the `StageAddress` of an experiment's stages.
- `config/unit_file.py`: a stage unit's header (`operation`, `experiment`, `subject`) and its reader; `config/unit_writer.py` writes the config that follows it.
- `storage/matrix_readers.py`: suffix-keyed registry `MATRIX_READERS` (`.npy`, `.txt`, `.npz`, `.mtx`, `.mtx.gz`) returning `SystemMatrix` via `read_matrix`; `to_dense` is the explicit densify helper. Unknown suffixes raise; `.npz` must hold a sparse matrix.
- `tracking/`: MLflow run helpers, naming/query policy, client adapters and the runtime environment reader. Every tracking write goes through `run_writer.py`: `MlflowRunWriter` (the `RunWriter` Protocol's MLflow adapter) writes on a client bound to one store into a run named by id, and `open_run` creates a run and finishes it with the status it is given (`FINISHED` unless the run records a failure), as `FAILED` when its block raises. Every run it makes carries `neuralls.project = neuralls` (`shared/constants.py::PROJECT_TAG`). The package never imports the top-level `mlflow` module, whose fluent API reads the process-wide active run and tracking URI and, with neither set, starts a run on `./mlflow.db`; `tests/architecture/test_io_boundary.py` enforces it. `runtime_environment.py` (`collect_runtime_environment`, `collect_machine_facts`) reads the execution environment every timing depends on. Compare and report open no tracking store; `neuralls publish` (`composition/publishing/`) is the only writer of comparison runs. It reads what it logs through `publish_store.py` (`MlflowPublishStore`: `experiment(name)` through `ensure_experiment_on` on its own client, and `published_session(experiment_id, digest)`, the newest FINISHED run tagged `neuralls.report_digest` with that digest; a failed publish's session does not count) and `method_run.py` (a method run's tags `phase = comparison_method`, `method_id`, `neuralls.result_digest`, `neuralls.result_path` and `workload_outcome`, a `WorkloadOutcome`: `completed`, `completed_with_failures` when a setup or a solve failed, or `failed`; a failed method's `failure.*` tags (`scope`, `phase`, `method`, `dataset`, `matrix_id`, `exception_type`); `completed_run_record(result, listed)` decodes a completed method's `CompletedRunRecord` before any write: the outcome, the params `method_id`, `method_config_digest`, every configured fact through `facts_codec.encode_method_parameters` and the `env.*` environment, and the metrics: the summary's counts and workload sums from `WorkloadTotals`, `success_rate` only when a system was planned, peak memory only when measured, setup and solve failure counts and `iterations_total` from the event tables, `fit_s` only for a measured fit and `generation_s` and `offline_s` only when the report's `methods.toml` lists them known; every file of the result directory goes under the `method_workload/` artifact directory). `runtime_environment.py::lock_commit(directory)` is the `LockCommit` of the checkout holding `directory` (`domain/pipeline/revision.py::lock_commit_of` over `git rev-parse HEAD`, `git ls-files -- dvc.lock` and `git status --porcelain -- dvc.lock`), which the publish tags as `neuralls.lock_commit`; `checkout_revision(directory)` is its `CheckoutRevision` by `checkout_revision_of` over `git status --porcelain --untracked-files=normal` (untracked files listed whatever `status.showUntrackedFiles` says). Both raise `GitCommandError(command, detail)`, git's stderr in `detail`, when git cannot run or exits non-zero. `scope_run_tree.py` (`ScopeRunTree` over `MlflowRunTree`) creates a report's nested scope runs, parents first, with `scope_params.py`'s identity params; `REPORT_LEVEL_KEY` is both the param and the tag naming a run's report level.
- `reporting/`: plotting, figure planning, the report's files, versioned benchmark-event Parquet
- `reporting/scaling_tables.py`, `scaling_panels.py`, `scaling_plots.py`, `scaling_figures.py`: the files of a scaling analysis, written into `reports/<case>/<config>/scaling/<id>` (`report_layout.py::scaling_location`): the tables and `figure_index.toml` at its root, the figures of each RHS class with their cards under `rhs_types/<recipe key>/` (`report_layout.py::rhs_type_directory`), as a report keeps the figures of one class apart. `write_scaling_tables(directory, ScalingTables(series, slopes, breakeven), facts, experiments)` appends the `experiment` of each row's point, where a row lies at one, and the fact columns of each series' method (`series_fact_columns` of the series of each class, keyed by `series`; two series of one class with equal facts are `IndistinctMethodFactsError`; the break-evens also those of `reference_series`, prefixed `reference_`), returns the tables' index entries (`table_index.py::TableIndexEntry`, kinds `scaling_series`, `scaling_slopes`, `scaling_breakeven`) for the analysis's `figure_index.toml`, and writes `series.parquet`, `slopes.parquet` and `breakeven.parquet` (`SERIES_SCHEMA`, `SLOPES_SCHEMA`, `BREAKEVEN_SCHEMA` of `domain/benchmarking/scaling.py`; another schema is `InvalidFigureTableError`). The figures are the kinds `iterations_vs_n` and `time_vs_n`, each a `figure_recipes.py::ScalingFigureRecipe(kind, stem, title, metric_definition, metrics, statistic, reference)`: one log-log panel per metric (iterations; setup and solve-only seconds), the mean over each point's held-out systems of one RHS class, one line per series, and on the time panels a `PowerLawReference(LINEAR_EXPONENT)`, work proportional to the size. `scaling_panels(recipe, series)` decides from one class's rows of the series table what is drawn as values, with no drawing: per metric a `ScalingPanel(metric, ylabel, lines, reference)`, a `ScalingLine(series, marks)` per series with a `LineMark(n_dofs, value, population)` at each size where it has a value, `population` a `MarkPopulation` (`complete`, or `incomplete` where the value is over only part of the point's planned systems, `incomplete_point()`; a series at one size is a line of one mark, drawn as its marker alone) and a `ReferenceLine(exponent, sizes, values)` through the smallest positive value at the smallest size, or `NoReferenceLine` when the recipe has none or fewer than two sizes have a value. `scaling_plots.py::draw_scaling_figure(target, panels, legend, title=)` only draws them: one colour, marker and linestyle per series across the panels (`resolve_styles`), a line with an incomplete mark as markers alone, hollow at the incomplete marks, since its values are over another subset of systems at each size, a tick at each measured size, one legend, no title. `scaling_figures.py::record_scaling_figures(recorder, inputs)` draws the scaling figures of every RHS class in `paper_style()` with the class's legend and records them in the class's directory through `FigureRecorder`; `ScalingFigureInputs(analysis, classes)` is what all of them are drawn and recorded from, one `ScalingClassInputs(recipe, series, legend, points, slopes, frame)` per class, its `legend` a `figure_text.Legend` keyed by `scaling_plots.py::series_key` with no two labels alike, and `SCALING_FIGURE_FILES` names every figure file and card. The card (`figure_metadata.py::ScalingFigureMetadata`, the third `FigureMetadata` variant, report level `analysis`) holds `analysis`, `recipe`, `metrics`, `statistic`, `reference_line` (`kind = "none"` or `"power_law"` with its `exponent`), `scope.display` (`scaling analysis '<id>' over n = ..., RHS ...`), one `[[series]]` per method with its `presentation` and the `slopes` of the figure's metrics (`metric`, `slope_status`, `slope` when fitted, `incomplete_points` when the status is `incomplete_points`, `n_sizes`), one `[[points]]` entry per size (`point`, `experiment`, `matrix_set`, `n_dofs`, `n_systems` of the figure's class), `table = "series.parquet"` (`SharedTable`: one table several figures draw from, written once by the stage, so the card names no `table_kind` and the recorder writes no table), and `[source]`: the `environment` every point was timed on and `reports.<experiment>.{path, files}`, the report directory and the digest of `methods.toml` and `systems.parquet` as read. `FigureRecorder.write_analysis_index()` writes `figure_index.toml` with `figures` and `tables` and no `splits` (`figure_index.py::analysis_index_payload`): an analysis has no split of its own, each point's report holds the split its systems were held out by
  and summary artifacts, compare result directories, and inference output adapters. The report
  is written by concern: `report_sink.py` (`FileReportSink`, the `ReportSink` adapter over an
  `open_report.py::OpenReport` that `finalize()` turns into a `FinalizedReport`; it writes every scope's figures
  and `metrics.toml` into the scope's directory under `reports/<case>/<config>`, a system's into
  its RHS type's directory under `systems/<system_key>/` and `system/<system_key>/` metric keys,
  `report_layout.py::system_key` being its planned system id made MLflow-safe, since a system has no directory,
  and `methods.toml` and `run_names.toml` into the root), `methods_file.py` (`read_methods_file` reads `methods.toml`
  back as `MethodsFile(machine, methods)`, each method a `ListedCompleted(method, path, digest,
  generation, fit, offline, presentation)`, `ListedFailed(method, path, digest, presentation)` or
  `ListedMissing`), `systems_table.py` (`systems.parquet` at the report root:
  `write_systems_table` stores the systems view, `domain/solver/reporting/systems.py::SYSTEMS_SCHEMA`, with the fact
  columns of each row's method after it, and `read_systems_table` returns the view alone; either refuses another view with
  `BenchmarkSchemaMismatchError`), `table_identity.py` (the identity columns of every stored table, see "Identity columns" below), `metrics_file.py` (a scope's `metrics.toml`, numbers only,
  never booleans), `report_layout.py` (each scope's directory and the keys of its systems), `run_names_file.py` (`RunNames`: the session's rendered title, each completed
  or failed method's rendered name and the name of every scope below the root with its dataset and recipe;
  the report renders them because only it holds the case notation, and publishing reads them
  back instead of the case config with `read_run_names(path, methods)`, which requires a name
  for each of `methods` and for every named scope's ancestors (`IncompleteRunNamesError(path,
  methods, scopes)`) and text for every value (`MalformedRunNamesError(path, field)`)),
  `figure_records.py` (`FigureRecorder`: places each figure's
  files in its directory, copying a figure drawn elsewhere, with its card and plotted table;
  per-directory stem collision rule (`DuplicateFigureNameError`); `write_index` checks every
  figure has its card and writes `splits.toml` and `figure_index.toml` into the root),
  `split_records.py` (the `splits.toml` codec), `report_metrics.py` (the MLflow-safe metric keys
  `method_metric_key`, `metric_key` and `count_key`; the pure `convergence_metrics` and
  `comparison_metrics`), `result_envelope.py` (what every result directory holds beside its payload: environment, outcome and `result_location`), `result_directory.py` (the compare payload) and
  `stored_benchmark.py` (reading result directories back). The matplotlib drawing and figure
  planning they call live beside them (`figure_recipes.py`, `figure_summaries.py`,
  `figure_planning.py`, `group_plots.py`, `method_figures.py`).
- `dlkit/`: DLKit-backed adapters for solver preconditioners and batch inference

## Semantic Difference

Platform code owns concrete integrations and side effects. A module belongs
here when it speaks a third-party API, reads or writes files, configures
runtime services, or serializes artifacts. It should not decide workflow order
or contain domain algorithms.

Platform also owns translation between repository-facing configuration data and
external runtimes. That includes path and tracking resolution, the thin DLKit
job loader adapter, and MLflow client operations. DLKit itself owns job
composition and schema validation; platform does not reconstruct DLKit sections
locally.

Preconditioner configuration uses the `PreconditionerType` discriminator
strictly. Removed spellings such as `none` and `null` are invalid at Pydantic
validation time; there is no alias normalization or deprecation path. Config
`name` values remain opaque result identifiers and never determine
preconditioner behavior.

AMG-family preconditioner config keeps coarsening controls explicit at the TOML
boundary. Classical smoothed aggregation exposes both the strength-of-connection
threshold `theta`, which controls aggregate and coarse-grid size, and the
prolongation smoothing damping `omega`; composition passes those values through
unchanged to the concrete `torchalg` coarsening strategy.

The current DLKit bridge is intentionally thin. It rejects removed uppercase
neuralls job manifests and forwards lower-case job TOMLs to DLKit's native
`load_job()` entrypoint. DLKit resolves `run.model`, `run.data`,
`run.training`, and `run.tracking` profile references itself; platform does not
re-implement that merge policy.

Lower-case job identity lookup is also centralized here. Platform config
helpers read job/model metadata from one job plus its referenced model
profile, and storage/tracking code reuse that single reader instead of
duplicating TOML traversal logic in multiple modules.

Case-config auto naming also lives at this boundary, for ids only: auto-generated
assignment ids are job-first (`{job_id}-{dataset_id}`) and comparison ids derive from
the matrix dataset's id and the RHS kind (`{dataset_id}-{kind}`, with `-masked` for a masked
source). A title is never rebuilt from registry ids: composition composes it from the
dataset's recorded presentation.
Preconditioner descriptions are structured values built in
`composition/preconditioners/descriptions.py` (see the composition README):
every algorithmic parameter is shown, including defaults, and neural variants
are distinguished by a validated `architecture` name (set on the `[[jobs]]` entry,
`JobEntry.architecture`),
never by assignment identity, job title or class name. A POD method carries
its fit dataset's recorded presentation (never an id or path), which the renderer
appends once after ``|``. The plotting API takes the typed presentation, not
text: `platform/reporting/figure_text.py` renders legend entries, bar labels,
titles and subtitles at the moment a figure is drawn. Training and evaluation bar charts label each bar with `training_legend` (the rendered `TrainingPresentation`) through `plot_method_bars`; `plot_metric_comparison` only draws labels its caller rendered. `scope_label` renders a figure scope as one plain line for logs. `method_legend` renders
every method's compact presentation under the case's `NotationPolicy`; methods
whose texts would collide only because decimals were rounded are re-rendered
with more digits, and a method with no entry raises
`MissingMethodPresentationError` instead of falling back to its key. The length
limit (`LEGEND_PROFILE.max_length`) controls layout only: lines break at the
renderer's safe boundaries (`wrap_at_boundaries`). Every legend sits inside its
axes at matplotlib's `best` location (`figure_text.LEGEND_LOCATION`), in as many
columns as its lines need (`Legend.columns`); no fact is dropped. Result keys and plot styles stay
keyed by the stable result key. Horizontal metric plots place the first result
at the top, matching convergence-legend and configuration order while keeping
each value paired with the same result key. The non-method-major projection uses
the `PreparedComparisonPresentation` built at preflight, never the configs again.
Every comparison run writes two convergence figures with identical styling:
relative residual `||r||/||b||` (`plot_convergence_comparison`) and relative
energy-norm error `||e_k||_A/||e_0||_A` (`plot_error_convergence_comparison`,
reading `CGComparisonResult.error_history_a_rel`). A per-method history figure draws every
attempted system of the method's stored workload at the root report level. Its legend has one
entry per plotted dataset and RHS recipe pair, with only the varying dataset or recipe context
shown; matrix and RHS positions stay in the per-system records rather than repeating across an
oversized legend. The method residual figure draws a dashed
stopping-threshold line (`method_figures.residual_threshold`, from the stored `rhs_norm` and the
planned `rtol`/`atol`) only when every plotted system shares one threshold.
Condition-number figures and MLflow metrics are deliberately absent from the
comparison workflow because iterative spectral estimation can dominate or
stall otherwise healthy solver runs.
Plotting defaults keep markers compact so convergence and diagnostic figures
stay readable when several methods or dense prediction samples are shown.
Comparison-plot styling (`reporting/series_style.py`) resolves its
visual axes instead of deriving everything from one attribute: linestyle
and marker follow preconditioner family (lowest-cardinality attribute, matching
matplotlib's own default solid/dashed/dashdot/dotted order), while color
follows an explicit per-entry key when the composition layer supplies one
— e.g. POD comparisons key color on fit dataset
(`preconditioner_family.py::pod_color_key`) — falling back to
family when a caller doesn't supply one. Colors come from the Okabe-Ito
colorblind-safe palette for up to 8 distinct keys, extended with
procedurally generated evenly-spaced hues beyond that so the color axis
never depletes into repeats. Markers are two-tiered (solid shapes first,
line-drawn ones as overflow) with a per-shape size multiplier so the pool
renders at a visually balanced weight. Any residual group of entries sharing
an identical (linestyle, marker, color) triple — the case when no override
keys are given at all — still gets spread across a lightness ramp so it
stays distinguishable.

The group figures use that same resolution through two modules: `series_style.method_palette` (the one
way to get a method's legend label, row order, colour, marker and linestyle from the recorded families and
colour keys; callers that want a method to look the same whatever subset a figure shows pass the names
sorted) and `figure_writer.finish_group_figure` (title, subtitle, save, close). A preconditioner thus
looks the same in every plot. The history curves (`convergence_plots.py`) call `series_style.resolve_styles`
directly, and batch training and evaluation metric bars live in `metric_bars.py`. Their legends are rendered from the group's method presentations
(`GroupStyle.legend`) and append explicit success counts; a `GroupStyle` (`group_style.py`) is the fixed
title, the typed `scope` (rendered as the subtitle), the figure's `setup_sharing` record, the legend and the series
style maps. `GroupStyler.style` copies `setup_sharing` from the plan's metadata, the record the card stores as `r_m`,
and the subtitle adds `figure_text.setup_sharing_note` of it under the scope: for every `online_s` figure (bars, ECDF,
performance profile, paired scatter, speed ratio, means, distribution) "each matrix's setup is shared by its r_m
planned RHS, r_m = 4", with the distinct values ("r_m = 2 or 4 (varies by matrix)") or, past four values, their range
when matrices differ, and nothing for a metric that shares no setup, so the subtitle (drawn when `show_titles` is on) and the card's `setup_sharing` record cannot disagree. The per-method convergence plots also come in solve-only variants
(`solve_only=True`) whose curves all start at t=0. `FileReportSink.report`
takes the aggregated group plus a `GroupPresentation` and writes it into the directory of the
group's report scope; figure file names are slugs of the rendered scope (see the figure-card
paragraph below), never group ids.

Report figures are drawn inside `figure_style.paper_style()`, one `rc_context` (seaborn `paper` context and `ticks` style, serif font, top and right spines removed). Every font size and line width is a fixed ratio of `BASE_FONT_SIZE` (9 pt): ticks, legend and subtitle at the base, axis labels one point above, the title two; strokes are multiples of a 0.5 pt unit, `THIN_LINE_WIDTH` (grid, edges) 0.5, `AXES_LINE_WIDTH` (spines, ticks) 0.8, `REFERENCE_LINE_WIDTH` (thresholds, diagonals, whiskers, outlines) 1.0, `DATA_LINE_WIDTH` (series) 1.5 and `EMPHASIS_LINE_WIDTH` (median ticks) 2.0, so drawers name a weight and never a number. It is entered only by the code that calls a drawer: `group_plots.write_outcome_plots` around `recipe.draw`, `method_figures.draw_method_figure`, and `composition/comparison/postprocessing/system_figures.write_system_figures`; drawers never enter it, and an architecture test allows `rc_context`, `set_theme` and `style.use` only in `figure_style.py`. `figure_style.rotate_x_labels(ax, degrees)` rotates x labels anchored at their right end. The settings are `FigureStyleConfig.label_rotation_deg` (`platform/config/models/figure_style.py`; `[comparison_baseline.figure_style]`, default `DEFAULT_LABEL_ROTATION_DEG` = 30, validated 0 to 90), `min_box_samples` (default `DEFAULT_MIN_BOX_SAMPLES` = 5) and `min_violin_samples` (default `DEFAULT_MIN_VIOLIN_SAMPLES` = 30), validated `1 <= min_box_samples <= min_violin_samples`; the section is optional like `[comparison_baseline.presentation]`: `CaseConfig.report.figure_style` holds it, `composition/assignments/comparison_report.py::run_report_unit` passes it to `FileReportSink`, the sink carries it to `GroupStyler`, and `GroupStyler.style` copies it into `GroupStyle.label_rotation_deg` and the two limits into `GroupStyle.row_limits` (`distribution_mode.RowLimits`), the only way a drawer sees them (the matrix heatmap's method labels and the x axis of every vertical figure use the rotation; distribution figures use the limits). `show_titles` (default `false`) is the fourth setting: `GroupStyler.style` copies it into `GroupStyle.show_titles`, every drawer passes it to `finish_group_figure`, `write_system_figures` takes it as an argument, and `draw_method_figure` takes it from the sink's `figure_style`, so the default draws every report figure (group, per-system and per-method) without suptitle or scope subtitle (a paper's caption carries them) and `true` restores both. The figure card keeps its `title` because it is the index record, not the drawing; the training and evaluation bar charts are outside the report and keep their titles. Sizes are the named constants of `figure_style.py` and `figure_text.py`: tick and legend entries 9 pt (`TICK_FONT_SIZE`, `LEGEND_FONT_SIZE`), axis labels 11 pt (`AXIS_LABEL_FONT_SIZE`), subtitle 9 pt, title 13 pt; drawers take their text sizes from these constants rather than literals.

Bar figures (means, time per iteration, workload sums, full-cost breakdown) are vertical: one column per method, method labels on the x axis rotated by `label_rotation_deg` through `rotate_x_labels`, the metric on the y axis, stacked segments stacked upward. The text above a bar ("k/n solved", workload counts, the cost total or "total unknown: ...") is a `figure_annotations.ColumnAnnotation` standing on the top of the column's highest mark (whisker end or point) and placed by `annotate_columns`, which wraps it to `COLUMN_TEXT_WIDTH_IN` (0.58 in, 8 characters at the 9 pt legend size, derived through `LABEL_CHAR_WIDTH_IN`) per line (the alternatives around " / " stay on one line) and extends the value axis from 0 through `value_axis_top`, whose headroom is the largest `base / (1 - lines needed)` over the annotations, so a long note over a short bar does not stretch the axis for the others; annotations never widen the figure. Distribution figures and the convergence-factor figure are vertical the same way, sized by `bar_columns_figure_size` and annotated by `annotate_columns`. `annotate_rows` serves only the remaining horizontal figures.

Every figure that draws summary marks explains them with one legend built by `mark_legend.py`: a drawer returns the set of `Mark`s it drew (`MEAN_BAR`, `RATIO_BAR`, `MATRIX_CLUSTER_INTERVAL`, `TWO_LEVEL_INTERVAL`, `VIOLIN`, `IQR`, `MEDIAN`, `MEDIAN_POINT`, `QUANTILE_WHISKER`, `MEAN_POINT`, `SYSTEM_POINTS`, `MATRIX_MEAN_POINTS`) and `draw_mark_legend` places one proxy artist per mark, in the order of `Mark`. A mark that was not drawn has no entry: a mean bar has an interval entry only when some method has an interval (`MIN_INTERVAL_MATRICES` matrices). An interval whisker is the mark of the bootstrap its metric is resampled by (`interval_mark(timed_values.bootstrap_kind_of(metric))`), so its text comes from that `BootstrapKind`. Legend text is plain language ("mean", "95% two-level interval" for a time or "95% matrix-cluster interval" otherwise, "density of systems" (only when a violin was drawn), "IQR (q25-q75)", "median", "whiskers within q05-q95", "systems", "matrix means") and never a count; counts are the "k/n" annotations above the columns. Per-system points are white with a dark edge (`mark_legend.SYSTEM_POINT_STYLE`), so they stay visible on any method colour; the convergence-factor figure keeps method-coloured points with a white edge, draws the mean as a white-filled ring and the median as a black diamond (`MEDIAN_POINT`), distinct from the interval caps.

Every report figure is written by `figure_writer.finish_group_figure` (an architecture test forbids `savefig`
elsewhere). `figure_writer.use_headless_backend` selects matplotlib's off-screen Agg backend; it is called where
figures are created (`write_outcome_plots`, `plot_convergence_curves`, `plot_metric_comparison`), never when a
plotting module is imported, and does nothing in a process that is already headless, once per `FigureFormat` (`reporting/figure_formats.py`: `png`, the raster a browser shows). `FigureFormat` is the one place that lists the written formats:
`figure_files(stem)` derives a figure's file names from it, `split_figure_file` reads a stem and format back from a
name, and a `FigureTarget(directory, stem)` is what every plot function and `GroupDrawer` receives and returns, so
no caller spells a suffix. Adding a format is one enum member and a report schema bump; batch training and evaluation
metric bars written through the same function write their files the same way. Seaborn figures take their data through
`seaborn_figures.plot_frame`, the one polars-to-pandas conversion, because seaborn raises on a polars frame.

The group outcome plots are drawn from one frame each by `profile_plots.py` (performance profile, ECDF),
`workload_bars.py` (workload sums), `paired_plots.py` (paired scatter, speed-ratio CDF); `figure_sizing.py` holds the sizes they share (`bar_columns_figure_size`: width follows the number of methods plus `rotated_label_overhang_in`, the reach of the leftmost rotated label past the first column, height adds `rotated_labels_height_in`; labels with no fact boundary are wrapped by `wrap_axis_label`, applied by `rotate_x_labels` and by the sizes, so both agree; `heatmap_figure_size` shares them; `paired_scatter_figure_size` keeps the paired scatter's axes square) and `stacked_segments.py` the segment key
shared with the cost breakdown. Planning (`figure_summaries.figure_summaries`)
computes, once per report, the frame every planned variant draws and stores (`summarize`, `ecdf_series`,
`performance_series`, `paired_systems`, `speed_ratio_summary`, `break_even_curves` or the workload sums, by the variant's `Statistic`;
at a mixture level only the profile, ECDF, pairing and speed-ratio frames are computed, once on the pooled `observations` of all the group's systems (the ECDF and profile denominators stay every planned system, so failures keep the plateau below 1), every raw-scale frame being class-level only, and
the three reference figures only when the group's configured reference is among its methods). The sink wraps each
frame as a `FigureData` (the group's `observations`, the `summary` frame, the `GroupStyle`, the variant's `metric`
and the group's `ReferenceSelection`) and the kind's drawer in `group_drawers.py`, `(FigureData, Path) -> Path | None`,
hands it to a plot function; the drawn frame is written beside the figure unchanged. A profile drawer draws the
curves from `summary` and reads the observations only for what the curve rows cannot carry (the planned count of a
method that solved nothing, the systems a performance profile excluded). Every plot function takes a required
`save_path` and returns it, or `None` when nothing was drawn, and a `GroupStyle` (fixed title, typed scope,
notation, legend and the family/colour/marker mappings). A failed run is never given a time:

- `plot_workload_bars` (`workload_solve_bars_*`, `workload_online_bars_*`, `workload_online_amortized_bars_*`):
  one stacked workload sum per method from the workload table (names from the cost vocabulary of
  `domain/solver/README.md`), the `WorkloadTotal` (`workload_solve_s`, `workload_online_s` or
  `workload_online_amortized_s`) read from the variant's metric by `workload_bars.workload_total`, and the y label
  from `workload_ylabel`. `workload_segments` names the columns stacked: `workload_converged_solve_s` then
  `workload_failed_solve_s` (hatched) for solve time, preceded by `workload_setup_s` (every pair charged its
  matrix's setup) or `workload_setup_amortized_s` (one setup per matrix) for online time. Setup is its own segment
  because one setup event serves every RHS of a matrix, converged or not. The label beside each bar
  (`workload_bar_label`) reads "k/n converged" of the planned RHS, followed by "a/n attempted" when fewer were
  attempted, so a method that fails fast is not read as cheap. These are sums, not per-pair shares.
  Numeric bar positions pair each bar with its method; the legend guarantees distinct texts.
- `plot_paired_time_scatter` (`paired_online_scatter_*`, `paired_online_amortized_scatter_*`): draws a
  `paired_systems` frame of the variant's metric (online time per pair, or its amortized variant) of each method against the reference on equal log-log axes, labelled with the catalog label of the
  metric, with the diagonal; `paired_log_axes` spans the positive times with a factor `FAILED_AXIS_MARGIN` either
  side, and hollow markers (not clipped, as they sit on the axis limit) sit on the upper edge of the axis of the run that failed (`method_only` and
  `reference_only` rows). A system neither side solved is not in the frame, and a time of 0, which a log axis
  cannot place, is not drawn.
- `plot_performance_profile` (`performance_profile_solve_*`, `performance_profile_online_*`,
  `performance_profile_online_amortized_*`): Dolan-Moré profiles for solve-only, online and amortized online time per pair
  (Math. Program. 91, 2002), drawn from `performance_series`. When systems were left out because the
  best value on them is 0, the subtitle, when `show_titles` is on, ends with "N systems excluded: best value is 0"
  (`excluded_zero_best_note`), and the card always records the count as `excluded_zero_best`; the legend sits outside right and each curve's legend is the method name alone, the solved and planned counts being in the card and table.
- `plot_ecdf_profile` (`ecdf_iterations_*`, `ecdf_solve_*`, `ecdf_online_*`, `ecdf_online_amortized_*`): unnormalised
  iteration, solve-only, online and amortized online ECDFs
  from `ecdf_series` over an absolute budget (Hansen et al. 2016, COCO), not the n_p+1-normalised
  Moré-Wild data profile. Step curves share one right edge so each plateau is
  its success rate.
- `plot_speed_ratio_cdf` (`speed_ratio_online_cdf_*`, `speed_ratio_online_amortized_cdf_*`): ECDF of per-system reference/method
  ratios (`speed_ratios`) with a line at 1; the legend (`speed_ratio_legend`, from the
  `speed_ratio_summary` row) gives the median and its two-level bootstrap interval (matrices, then timing repeats), for example "median 1.23 [0.98, 1.50]"; the x label names the metric and the reference once ("Speed ratio of <metric label>, <reference> (reference) / method"); the legend sits outside right; the system and matrix counts the interval rests on are on the card. Reference-only and method-only counts are logged separately; no Wilcoxon
  p-value is reported.
- `seaborn_cost_curves.plot_break_even_curves` (`breakeven_online_amortized_*`, `RecipeProfileReport` only, skipped
  without a configured reference among the group's methods; multi-RHS online cost only, so it excludes the
  offline stages the `full_cost_breakdown` figure adds): the cumulative cost of solving $n$
  RHS of one matrix, one solid line per compared method and a dashed line of the same colour for the
  reference on that pair, drawn by seaborn from the `break_even_curves` table (`COST_CURVE_SCHEMA`),
  with a star at the break-even count $n^*$ read from the same table. Observation unit: the
  matrix for setup, the system for solve. Population: per pair, the matrices both set up and the
  systems both solved (`break_even`'s common population, so the reference's line can differ between
  pairs). Statistic: the means $\bar{t}^{\mathrm{setup}}$ and $\bar{t}^{\mathrm{solve},\mathrm{sys}}$,
  no interval. Time scenario: $C(n) = \bar{t}^{\mathrm{setup}} + n\,\bar{t}^{\mathrm{solve},\mathrm{sys}}$
  for $n = 1..N$, $N$ the largest planned RHS count of a matrix extended to $\lceil n^* \rceil$ (at
  most `BREAK_EVEN_HORIZON_LIMIT`). Failure treatment: omitted (a system either side failed is
  outside the common population). Every compared method keeps a legend entry
  (`break_even_legend`): "breaks even at n* = ... RHS", "never breaks even (not faster per RHS)" or
  "no systems in common with the reference", the `BreakEvenState` stored with its rows.
- `breakeven_full_plot.plot_breakeven_full` (`breakeven_full_*`, matrix set and RHS type level only,
  no configured reference needed, not drawn when no method has a known offline cost): one row per
  method $m$ with a known offline cost against every other method $h$ whose offline cost is known
  or does not apply, a dot at $N^\star$ in pairs and a whisker over the finite part of its
  interval, with the state beside it ("cheaper from N* = ... pairs", "cheaper until N* = ...
  pairs", "always cheaper (...)", "never cheaper (...)" or "no pair both converged") and then
  "cheaper from: 95% CI [low, high]" when $C_m \ge C_h$ ("inf": never) or "cheaper until: 95% CI
  [low, high]" otherwise ("inf": always), drawn from the `breakeven_full` table
  (`BREAKEVEN_FULL_SCHEMA`, `domain/solver/README.md`). Observation unit: the pair, charged its
  matrix's whole setup. Population: the pairs both converged. Failure treatment: omitted. The card's
  `[interval]` is `kind = "per_method_pair"` with one `[[interval.pairs]]` entry per row (a method
  entry's fields plus `reference_method`), each the two-level bootstrap over that pair's matrices
  or `too_few_matrices`.
- `seaborn_cost_curves.plot_convergence_factors` (`convergence_factor_*`, matrix set and RHS type level only): the
  residual reduction factor per iteration $\gamma_{p,s}$ of the metric catalog
  (`CONVERGENCE_FACTOR`, read from each system's stored `convergence.parquet` history into the
  observation view), one vertical column per method (labels rotated like the bars), read from its
  `COHORT_SUMMARY` table (`by_cohort` of `summarize`, the group's one recipe). Observation unit:
  the system. Population: own (every system of the method with a factor). Statistic: each row gives
  the drawn mean over systems with its 95% matrix-cluster bootstrap whisker, the factor being no time (the card's
  `[interval]` is `intervals_of_means`) and the median diamond ($q_{0.5}$); seaborn strips the
  per-system points, which are the observation rows the summary was taken over and are not
  stored again. Time scenario: none, it is not a time, so the card records no timing evidence.
  Failure treatment: omitted; only `converged` systems with at least one stored iteration and a
  nonzero initial residual have a factor, and the card's outcome counts state how many of each method's
  planned systems do, and the axis label is the method name alone. The legend is the mark legend
  (see below) of the marks drawn. The card cites
  `convergence.parquet` among the sources.

`seaborn_means.py` draws the bar figures of means and of time per iteration with
`sns.barplot(..., errorbar=None)` through `seaborn_figures.plot_frame`: seaborn's own error bars
resample rows independently, wrong when the RHS of one matrix share it, so every bar, whisker and
"k/n" annotation is read from the figure's cohort table (`bar_panel` turns the one recipe block it
holds into a `BarPanel`, each method a `MethodBar` whose `height` is a `Bar(value, Whisker |
NoWhisker)` or `NoBar` when nothing is defined, never a zero bar). A figure has one axes; there are
no side-by-side panels. The count words (`count_label`: "solved", "set up", "returned an iterate") and the row annotations
(`annotate_columns` for bars, `annotate_rows` for distribution rows) are in `figure_annotations.py`, and the observation rows behind a panel
(`cohort_systems`, `panel_points`) in `cohort_points.py`. The five points of each kind, with the formulas in
`domain/solver/README.md`:

| Kind (stems) | Observation unit | Population | Statistic (bar; whisker) | Time scenario | Failure treatment |
|---|---|---|---|---|---|
| `iteration_means` (`iteration_means_*`) | system | own | $\bar{x}^{\mathrm{sys}}_p$ (`mean_over_systems`); matrix-cluster interval `mean_over_systems_ci_*` | none (iteration count) | omitted: only `converged` systems enter, "k/n solved" from `n_defined`/`n_planned` |
| `time_means` (`time_means_{solve,online,online_amortized}_{own,common}_*`) | system | own, and common to every method of the group | $\bar{x}^{\mathrm{sys}}_p$; `mean_over_systems_ci_*` | $t^{\mathrm{solve}}$, $t^{\mathrm{online}} = t^{\mathrm{setup}} + t^{\mathrm{solve}}$, $t^{\mathrm{online,amortized}} = t^{\mathrm{setup}}/r_m + t^{\mathrm{solve}}$ | omitted: only `converged` systems, "k/n solved" |
| `setup_means` (`setup_means_*`) | matrix | own | $\bar{x}^{\mathrm{mat}}_p$ (`mean_over_matrices`); `mean_over_matrices_ci_*` | $t^{\mathrm{setup}}_{p,m}$ once per matrix | omitted: only matrices whose setup completed (`converged`, `unconverged`, `solver_error`), "k/n set up" over planned matrices |
| `time_per_iteration` (`time_per_iteration_*`) | system | own | $\Theta_p = \sum t^{\mathrm{solve}} / \sum k$ (`ratio_of_sums`); no whisker, per-system $\theta_{p,s}$ drawn as points from the observations | solve only | omitted: `converged` and `unconverged` systems with at least one iteration enter, "k/n returned an iterate" |

All four are drawn at the matrix set and RHS type level only (see "Report levels" below). Their cards state `[interval]` per method
(`figure_evidence.intervals_of_means`): each method's `matrices` is the number of distinct matrices
that give that method a defined value, the clusters `summarize` resamples for its whisker, so it
equals `n_matrices` of the method's row in the figure's table; below `MIN_INTERVAL_MATRICES`, where
that method has no whisker, its entry is `too_few_matrices`. `time_per_iteration` records
`not_drawn_by_kind`.

**Report levels: raw-scale aggregates at one class, scale-free views pooled.** A number that
pools several RHS classes or matrix sets depends on the arbitrary mixing weights (Dolan & Moré
2002; COCO, Hansen et al.), so `cohort_variants.py` (pure) gives every `TableKind` one of two
closed `CohortSplit`s, matched exhaustively, and `cohort_level` reads the group's label:
`CohortLevel.RECIPE` for a matrix-set-and-RHS-type label, `MATRIX_SET` or `ALL_MATRIX_SETS`
otherwise. A reported mixture group pools several recipes or several matrix sets: one whose systems
are exactly a narrower group's is never reported (`report_all_levels`).

| `CohortSplit` | Tables | Matrix set and RHS type | Matrix set, all matrix sets |
|---|---|---|---|
| `CLASS_LEVEL_ONLY` (raw scale) | `summary`, `workload`, `cost_curves`, `cohort_summary`, `cohort_ratio_of_sums`, `matrix_breakdown`, `full_cost_breakdown`, `breakeven_full` | one figure, `<stem>_<slug>`, `WholeGroup` | none |
| `POOLED_AT_MIXTURE` (scale-free, per pair) | `series`, `paired`, `speed_ratio` | one figure, `<stem>_<slug>`, `WholeGroup` | one figure pooled over every system of the group, `<stem>_<slug>__mixture`, `MixtureCohort` |

`drawn_variants` skips a kind its level does not draw, so its frame is neither summarized, planned
nor carded, and a mixture level's run holds only its pooled figures (at least the ECDFs and
profiles, so no reported mixture run is empty). A pooled figure's card `cohort` names what it pools
(`cohorts.mixture_label`: "equal-weight mixture of <recipe keys>" for several recipes, "pooled over
<k> matrix sets" for one recipe over the card's several `dataset_ids`, both joined by "; " for
several of each; each pair counts once, whatever its class), and the decoder rebuilds that exact
string from the card's recipes and dataset ids; its subtitle line (drawn when `show_titles` is on,
`figure_text.cohort_note`) names the rendered recipes the same way, and its table is its own series, pairs or ratio frame of the pooled systems. A recipe's
pairs and curves are unaffected by the other recipes' systems because system ids are unique per
comparison and every frame is keyed by `(dataset, system_id)`; the speed-ratio interval clusters by
`(dataset, matrix_id)`, so recipes sharing a matrix share one cluster. The cohort tables
(`TableKind.COHORT_SUMMARY`, `TableKind.COHORT_RATIO_OF_SUMS`) keep the statistic's schema behind
a leading `cohort` column naming the group's one recipe
(`domain/solver/reporting/cohorts.py::by_cohort`). Every figure has its own card and sibling table
`<its stem>.parquet`; `table_of(stem, kind)` and the recorder's stem-collision check work on the
full stem, and a stem is mapped back to its variant through the card's kind, metric and
population, never by parsing the stem. `group_plots.write_outcome_plots` hands each drawer the
group's observations and its whole frame.

`seaborn_distributions.py` draws the distribution figures and the matrix heatmap. A
distribution figure has one column per method (methods on the x axis, the metric on y). The pure
`distribution_mode.row_mode(n_defined, RowLimits)` picks each column's mode from the method's number
of defined systems: below `min_box_samples`, `PointsOnly` (`sns.swarmplot` of the systems and a short
median tick read from the summary row); from `min_box_samples`, `BoxAndSwarm` (`sns.boxplot(whis=(5, 95),
showfliers=False, fill=False)` over the swarm: box = IQR q25 to q75, line = median); from
`min_violin_samples`, `Violin` (`sns.violinplot(inner=None, cut=0)` with the same box and the per-matrix
means as strip points). Seaborn recomputes the box from the systems; linear interpolation is also the
interpolation of the stored `q25`/`q50`/`q75` (`summarize`), and a test pins that the two agree. A
whisker is drawn to the most extreme system inside q05 to q95 (matplotlib clips it to a data point),
hence its legend text "whiskers within q05-q95". The swarm, the violin density and the matrix points
have no table counterpart and are not persisted. The median tick of a points-only column and the "k/n
solved" annotation are read from the method's row of the figure's cohort summary table
(`distribution_panel` gives the `DistributionPanel` of the one cohort the table holds, each method a
`MethodDistribution` whose `quantiles` is `Quantiles` or `NoQuantiles` when nothing is defined).
The whiskers are a distribution summary of the systems, not a confidence interval: the card records
`[interval]` `kind = "not_drawn_by_kind"` and its `metric_definition` says so. Mixture levels draw
no distribution, like the mean bars. The heatmap's rows are the matrices of a
recipe level (labelled `matrix <index>`; the dataset is the figure's scope) and its columns the
methods; `sns.heatmap` colours the cells from the pivoted `MATRIX_BREAKDOWN_SCHEMA` table, and every
cell's annotation is read from its row (`heatmap_cells`, `cell_label`): the mean, "k/r" under it
when only some RHS converged, or a hatched cell labelled "0/r solved" when none did. The figure grows
in height with the number of matrices.

| Kind (stems) | Observation unit | Population | Statistic (marks) | Time scenario | Failure treatment |
|---|---|---|---|---|---|
| `iteration_distribution` (`iteration_distribution_*`) | system; points are per-matrix means | own | quantiles $q_{0.05}, q_{0.25}, q_{0.5}, q_{0.75}, q_{0.95}$ of `SUMMARY_SCHEMA` (`Statistic.QUANTILES`); violin density of $k_{p,s}$ | none (iteration count) | omitted: only `converged` systems enter, "k/n solved" |
| `time_distribution` (`time_distribution_{solve,online,online_amortized}_*`) | system; points are per-matrix means | own | the same quantiles of $t^{\mathrm{solve}}$, $t^{\mathrm{online}}$ or $t^{\mathrm{online,amortized}}$ | $t^{\mathrm{solve}}$, $t^{\mathrm{setup}} + t^{\mathrm{solve}}$, $t^{\mathrm{setup}}/r_m + t^{\mathrm{solve}}$ (the amortized card lists `r_m`) | omitted: only `converged` systems, "k/n solved" |
| `full_cost_breakdown` | full cost: offline generation, fit, setup charged to each pair, solve | own | pair workload sum per method, offline stages stacked on setup and solve (`Statistic.FULL_COST`, `build_full_cost_breakdown_table`) | none: failed attempts keep their time; an unavailable offline stage draws no segment and the bar states that the full cost is unknown |
| `matrix_heatmap` (`matrix_heatmap_iterations_*`) | matrix (one cell per method and matrix) | own, per cell | $\bar{x}_{p,m}$, the mean of $k_{p,s}$ over the matrix's converged RHS (`Statistic.MEAN_PER_MATRIX`, `matrix_breakdown`) | none (iteration count) | omitted from the cell mean, "k/r" when some RHS failed; a cell with none converged is hatched and labelled "0/r solved" |

The distributions write `TableKind.COHORT_SUMMARY` and the heatmap `TableKind.MATRIX_BREAKDOWN`;
both are drawn only at the matrix set and RHS type level.
Iterations are the heatmap's only metric: they are what differs between matrices for a
preconditioner, while per-matrix times are shown by the time distributions' points.

`FileReportSink` writes planned, attempted, and converged counts, the iteration statistics and the
failure-aware paired fields, each into the `metrics.toml` of the group's report scope. The paired fields
come from `speed_ratio_summary` of the recipe report's `observations` against the configured
reference on `REFERENCE_METRIC`, the online time per pair (nothing is written without a configured reference among the
group's methods), under `<metric>/<method>` keys. The iteration statistics are `iterations_converged_mean`, `iterations_converged_median` and `iterations_converged_std` (`report_metrics.metric_key`, which names a statistic after the outcomes the metric catalog defines the metric on, so the key says only converged systems entered it) next to `iterations_n_defined` and `iterations_n_planned` (`count_key`). The paired fields are: `n_both_solved`, `n_reference_only`,
`n_method_only`, `n_ratio` (both-solved systems with a positive ratio), `n_matrices` (distinct
matrices among them, the cluster count the interval rests on), `speed_ratio_median`,
`speed_ratio_ci_low` and `speed_ratio_ci_high`; a null statistic is not written. The `ReportSink` port (`composition/comparison/postprocessing/ports.py`) declares `register_method_figures` beside `report`, `report_system` and `finalize`. Its typed plans (`FigurePlan`: editorial title plus the figure's metadata) are also the single source of
figure scope, stable filenames, metric and statistic, and card
metadata. `figure_recipes.py` owns the recipes and their variants and lookups, and `drawn_variants` is the one decision of which group figures a report gets: a kind its report level does not draw (`cohort_variants`) is left out, and a variant whose statistic `compares_to_reference` is left out when the group has no configured reference among its methods, so it is neither planned, carded nor summarized; `figure_summaries.py` computes the frame of each variant `drawn_variants` gives (one exhaustive `match` over `Statistic`); `figure_planning.py` builds the plans, card metadata and `table_of`; `cohort_variants.py` gives each kind the figure its report level gets, or none. `figure_recipes.FIGURE_RECIPES` holds one recipe per `FigureKind`, the single registry a new figure is added to: a `GroupFigureRecipe` (the kind's `FigureVariant`s, failure treatment, its `draw` function, a public function of `group_drawers.py` named after the figure (`group_drawers.speed_ratio_cdf`; a kind with a pair and an `_amortized` variant has one drawer that reads the metric from the variant) and the `TableKind` it writes, which also decides the report levels it is drawn at) or a `HistoryFigureRecipe` (one `HistoryVariant`; drawn from a stored method by `method_figures.METHOD_PLOTS`). A `FigureVariant` is one figure of a kind: file stem, title, metric definition and the `metric` (`MetricId`), `population` (`Population`) and `statistic` (`Statistic`: workload sum, ECDF, performance profile, paired values, speed-ratio CDF, mean over systems, mean over matrices, ratio of sums, cumulative cost, mean and median, quantiles, mean per matrix, full cost, offline break-even; the values of the bar statistics are the table columns their bars are read from) it draws; the variants of a kind differ in metric or population (`time_means` has both populations of each time; the online kinds have a pair and an `_amortized` variant), which is how `GroupFigureRecipe.variant(metric, population)` selects one and how `write_outcome_plots` hands the right metric to the kind's drawer (it draws each planned figure, whose summary planning guarantees, and stages it with that summary as its table). `TableKind` (`summary`, `series`, `paired`, `speed_ratio`, `workload`, `cohort_summary`, `cohort_ratio_of_sums`, `cost_curves`, `matrix_breakdown`, `full_cost_breakdown`, `breakeven_full`) names the table a recipe writes and `figure_metadata.TABLE_SCHEMAS` maps each kind to its columns and dtypes, taken from the domain schema of the frame it stores. Metadata is `GroupFigureMetadata` (cohort, metric, population, statistic, failure treatment, `GroupAggregationRule`, and the evidence records of `figure_evidence.py`: `interval`, `setup_sharing`, `outcome_counts`, `timing`) or `MethodFigureMetadata` (`MethodAggregationRule`; no metric or failure treatment), sharing `TimingPolicy`, `DatasetId` dataset ids and `FigureSource` sources (the method, its `ResultSource`: result path, content digest and revision, and the artifact paths read). The evidence fields are closed variants (`figure_evidence.py`), present on a card only when they apply, except `[interval]`, which every group card has: `kind = "not_drawn_by_kind"` when the statistic never draws one, `kind = "per_method_pair"` for the offline break-even (one `[[interval.pairs]]` entry per ordered method pair, a method entry's fields plus `reference_method`), else `kind = "per_method"` with one `[[interval.methods]]` entry per method in name order, because each method's interval resamples only that method's matrices (the speed-ratio CDF's compared methods, `intervals_of_speed_ratios`; the whiskers of a mean figure and of the convergence factors, `intervals_of_means`, above). An entry has `method`, `kind` and `matrices`, equal to `n_matrices` of that method's row in the figure's table: a drawn interval's `kind` is its `BootstrapKind`, `two_level_bootstrap` for a metric in seconds (matrices, then each event's timing repeats) and `matrix_cluster_bootstrap` otherwise (`timed_values.bootstrap_kind_of`), and adds `resampled` (the levels in words, "two-level bootstrap (matrices, timing repeats)" or "matrix-cluster bootstrap (matrices)"), `level` and `resamples`; `too_few_matrices` adds `minimum` (fewer than `MIN_INTERVAL_MATRICES` matrices, so that method has no interval; `domain/benchmarking/uncertainty.py::cluster_bootstrap` is the one decision, and the list is empty only for a cohort with no systems; the decoder rejects a value out of range or an entry whose kind its count contradicts; it checks the card's own shape and does not re-read the sibling table, whose `n_matrices` the writer took the counts from); `r_m` lists the distinct planned RHS counts per matrix and exists only for a metric that divides a matrix's setup over them (`online_amortized_s`, the `SetupSharedOverRhs` variant); `[outcome_counts]` is `summary.outcome_counts` per method; `[timing_spread]` holds, per method, `median_spread` (the median relative spread of its timing repeats) and `n_diverged` (its events whose repeats gave different fingerprints, kept in every statistic) from `summary.timing_noise`, and exists only on a figure of a metric measured in seconds, with `timing_warning` added when the presentation's solver contexts show a single timing repeat, so the figure's times carry noise it cannot show. A group figure is recorded as a `StagedTabledFigure` (figure plus its table frame), a history figure as a `StagedFigure` (its plan and the `FigureTarget` its files were written to; `FigurePlan.stem` and the target's stem must agree). Every figure (group, method and system) is written with its **figure card**
(`reporting/figure_card.py`: `<stem>.toml` beside `<stem>.png`, same directory, same stem) into the
directory of its own scope; stems only need to be unique inside one directory, so system figures keep the
short stems `residual_history` and `energy_history`. A card is the single record of a figure's parameters: `stem`
(the file stem its files share) and `files` (those files, one per `FigureFormat`; a card whose `files` are not the ones its stem implies is rejected), `kind`, `title`, `metric_definition`, `level`, `aggregation_rule`, `timing_policy`, and for group figures `metric`, `population`, `statistic`, `failure_treatment`, `[outcome_counts]` (per method, the number of its planned systems in each `Outcome`), `table` and `table_kind`, and, only where meaningful, `[interval]`, `r_m` and `[timing_spread]` with `timing_warning`, `[scope]` (encoded plus `display`), `[[methods]]` (method id, encoded
presentation, config digest, and for a method with a seed fact `setup_seed`, stating that each matrix's setup seed is derived from that seed), `[counts]`, `[reference]`, `[[parameters]]` (one table per solver context:
tolerances, iteration limits, timing `timing_repeats`, `timing_warmup` and `timing_statistic`, `system_scaling` as a table (the scaling's `model_dump`) and `rhs_scaling`) and `[source]` (`[source.environment]`, the device, CPU model, logical CPUs, torch threads,
torch and torchalg versions, Python version and torchalg git revision of the one machine every method was timed on,
each `unknown` when not recorded; `[source.methods]`, per method, its result directory relative to the checkout,
the content digest of that directory as the report read it and the artifact paths its numbers came from; and
`[source.revisions]`, per method, the neuralls checkout revision its compare ran at, which may differ between
methods). `FigureCard` is the validated immutable value;
`write_figure_card` writes it. Group figures (`figure_metadata.GROUP_FIGURE_KINDS`, every kind but the two histories and the two scaling kinds) also carry a **table** `<stem>.parquet` in the same directory: the frame the figure draws (`SUMMARY_SCHEMA` rows for the bars of converged counts, `PROFILE_SERIES_SCHEMA` rows for ECDFs and performance profiles, `PAIRED_SCHEMA` rows for the paired scatter, `SPEED_RATIO_SCHEMA` rows for the speed-ratio CDF, `COST_CURVE_SCHEMA` rows for the break-even curves, `BREAKEVEN_FULL_SCHEMA` rows for the offline break-even, `COHORT_SUMMARY_SCHEMA` rows for the mean bars, the convergence factors and the distributions and `COHORT_RATIO_OF_SUMS_SCHEMA` rows for time per iteration (both behind a `cohort` column naming the group's one recipe), `MATRIX_BREAKDOWN_SCHEMA` rows, exactly the cells drawn, for the matrix heatmap, and for the sum bars `reporting/figure_table.py::build_group_table` rows of workload sums (`WORKLOAD_SCHEMA`, names from the cost vocabulary of `domain/solver/README.md`) with `method_id`, `n_planned_rhs`, `n_attempted_rhs`, `n_converged`, `workload_setup_s`, `workload_setup_amortized_s`, `workload_converged_solve_s`, `workload_failed_solve_s`, `workload_solve_s`, `workload_online_s`, `workload_online_amortized_s`; converged plus failed is the solve sum, and adding either setup gives the matching online sum, and for the full-cost breakdown `build_full_cost_breakdown_table` rows with `method_id`, `generation_s` and `fit_s` (null unless the stage's status is `known`, with `generation_status` and `fit_status` of `not_applicable`, `known` or `unavailable`), `dataset_generation_s`, `generation_share` and `generation_folds` (the whole generation, the share of it charged as `generation_s`, and the folds of the pinned split that share covers: `train` for a POD fit inside the comparison, `train_and_validation` for neural training; null with `generation_s`), `fit_origin`, `workload_setup_s`, `workload_solve_s` and `full_s` (`full_cost_seconds`, null with `full_status = offline_unavailable` when an applicable stage is unavailable, never a full cost that reads it as zero)), so a paper table and the figure cannot disagree. The card names it in its `table` and `table_kind` entries; the recipe alone decides whether one exists and of which kind (`figure_planning.table_of` returns `SiblingTable(name, kind)`, `NoTable`, or for a scaling figure `SharedTable(name)`, so the card cannot disagree), the recorder refuses a table whose schema is not its kind's (`figure_table.check_table_kind`) with `InvalidFigureTableError`, and `verify_figure_records` additionally requires a parquet for exactly the figures whose card names one. A scope's identity is its directory (`matrix_sets/<dataset>/rhs_types/<recipe key>`); solver settings and anything else varying between figures of one directory stay in the cards. `figure_index.toml`
(`reporting/figure_index.py`, written once into the report root in `finalize`) lists only
`paths` (every file of the figure, relative to the report root), `card`, `kind`, `level` and `scope` per figure, derived from the cards, lists under `tables` every stored table with its identity columns ("Identity columns" below), and cites in a top-level `splits` key the `splits.toml` written beside it (`FigureRecorder.write_index` writes both, so train/test separation is checkable from the report's own data); before it is
written `verify_figure_records` raises unless every written figure file belongs to a figure that has all its format files and a same-stem card naming that stem, and the index
lists exactly the written figure files, each entry's files being the ones its card names. The card stores each scope as keys and typed values (`facts_codec.encode_figure_scope`, whose recipe is `encode_recipe`: kind, parameters and mask) beside its plain rendered `display` text; file names are slugs of rendered text, never ids: a group figure `{kind}_{slug}` (written as `.png`) takes `slug` from the plain rendered scope (`scope_label`, which prefixes dataset, recipe, and system scopes with "Comparison matrix set") and a method figure `residual_history_{slug}` from the rendered method label (`POD-CG (c=10, k=20, N=4500)` becomes `POD-CG_c_10_k_20_N_4500`); `figure_metadata.FigureSlugs` allocates one stem per subject (<= 80 characters) and suffixes `_2`, `_3` in encounter order when two subjects render alike. Machine ids live only in metric keys (`{metric}/{method}`, one `metrics.toml` per report scope; a system's in its RHS type's as `system/<system id>/{metric}/{method}`, its figures under `systems/<system id>/`, the planned system id made MLflow-safe), in directory names and in `*_id` fields (`dataset_ids`, encoded `recipes`, `method_id`; `[reference]` holds the selection kind plus the method id when it has one; an unavailable reference adds its `cause`, `failed` or `not_run`, and its `reason`: the failure's exception type and message, or the sentence rendered for `not_run`). Card counts retain every dataset, recipe population/weight, and
the actual solver, scaling, and timing-repeat settings; method
history figures are registered with unique method-qualified ownership. Raw
benchmark events and method summaries become
the persistence source of truth; the removed scaling-law TOML is not emitted.

**Figure kinds.** Every group figure answers five questions, which its card records and which `FIGURE_RECIPES` fixes per kind; formulas and the per-metric failure rule are in `domain/solver/README.md`, "Observation view and metric catalog". Observation unit is a system unless stated; "own" population keeps the systems on which each method's metric is defined, "common" those defined for every method. Online time charges a pair its matrix's whole setup, $t^{\mathrm{setup}} + t^{\mathrm{solve}}$; online amortized shares it, $t^{\mathrm{setup}}/r_m + t^{\mathrm{solve}}$; solve ignores it (names from the cost vocabulary of `domain/solver/README.md`).

| Kind | Metric (time scenario) | Population | Statistic drawn | Failure treatment |
|---|---|---|---|---|
| `solve_time`, `online_time` | solve; online, online amortized | own | workload sum over planned pairs, stacked setup, converged and failed solve time with k/n | none: failed attempts keep their time; a failed setup is charged to each planned pair of its matrix |
| `paired_time` | online, online amortized; method against reference | own | per-system pairs, log-log | censored on the axis for an asymmetric failure; both-failed pairs omitted |
| `speed_ratio` | online, online amortized; reference/method | own | CDF of the ratio with a two-level interval | omitted |
| `performance_profile` | solve, online, online amortized | own | profile series | censored |
| `ecdf_iterations`, `ecdf_time` | iterations, solve, online, online amortized | own | ECDF with failures at infinity, so the plateau stays below 1 | censored |
| `breakeven` | online amortized (setup and solve means) | common | cumulative cost against the RHS count | omitted |
| `iteration_means`, `time_means` | iterations; solve, online, online amortized | own and common | mean over systems with a matrix-cluster interval (iterations) or a two-level one (times) | omitted; the card states k/n |
| `setup_means` | setup (one value per matrix) | own | mean over matrices | omitted |
| `time_per_iteration` | solve time / iterations | own | ratio of sums | omitted; unconverged runs with a real iteration count enter |
| `iteration_distribution`, `time_distribution` | iterations; solve, online, online amortized | own | points, box (quartiles, whiskers inside q05-q95) or violin by sample size, a distribution summary and not a confidence interval | omitted |
| `matrix_heatmap` | iterations | own | mean per matrix | omitted: a cell with no converged RHS is hatched "0/r solved" |
| `convergence_factor` | residual reduction per iteration | own | mean and median | omitted |
| `full_cost_breakdown` | online plus offline generation and fit | own | pair workload sum per method, offline stages stacked on setup and solve | none: failed attempts keep their time |
| `breakeven_full` | offline difference over the online saving per pair, every ordered method pair | common to the pair | $N^\star$ with a two-level bootstrap interval | omitted |

**Full-cost breakdown.** Offline cost is a property of the method artifact, so the figure reads it from each method's `StoredMethod.offline` (the fit from its stored `summary.toml`, the generation share charged by the report from the dataset timings, `composition/comparison/postprocessing/generation_share.py`), passed to `figure_summaries`, which the offline break-even reads too, and the online segments from the report group's workload summaries; at a sub-workload level the full offline cost stands beside only that level's online seconds, which is the cost of serving that workload from a fresh artifact. The figure is stacked vertical bars where colour encodes the stage, not the method: one fixed Okabe-Ito colour per stage (`cost_breakdown_plot.segment_color`; dataset generation, offline fit, matrix setup charged to each pair, solves), no hatches, and the method is the rotated x tick label; one legend of stages (`stacked_segments.segment_key` with the stage colour) sits inside the axes. The text above each bar is the full cost (or "full cost unknown: ...") and, on a second line, the fit origin from `OfflineStages.fit_origin()`: "fit job" (a `Known` fit stage: a trained model whose fit is the wall time its fit record holds from the `train-*` stage), "fit in comparison, measured" (a POD basis or learned local prolongator fitted once inside the comparison before the timed setups; its measured seconds are the offline fit segment, and an inline fit that failed is an `Unavailable` stage with the same origin) or nothing (no fit at all). The table states the same in its `fit_origin` column (`none`, `inline`, `job`). Fit seconds are the measured inline fit or the trained model's recorded training time (see `domain/solver/README.md`, "Cost vocabulary").

**Memory scope.** Peak memory is an operation- or method-lifetime reading, never a comparison across platforms; what each reading means on CUDA and on the CPU is in `domain/solver/measurement-protocol.md`, "Memory". `shared/device.py` holds both readings.

**Run names.** `tracking/run_names.py::render_run_name` is the only place a typed
`RunName` (`domain/presentation/run_names.py`) becomes text: plain Unicode under the case's
notation, one line, no wrapping. `MlflowRunConfig` carries a `NamedRun`; the
text is produced where MLflow (or dlkit, which opens the training and evaluation runs) is
handed a name (`run_name_text`), so a run cannot be named from an id, a slug, a path or a
class name. A session root run renders as
`"{stage} · {YYYY-MM-DD HH:MM} · {revision}"`, the revision's commit cut to 8 characters, a
`DirtyRevision` keeping its `-dirty` suffix, and omitted when unreported, by `render_session_run_name`, which needs no
notation, so publishing names its session and report roots without the case config; `render_session_title(title, notation)` renders
its scientific title for the `title` tag and run description. Assignment training/evaluation subjects keep their own typed labels. Tags keep
machine ids in `*_id` fields (`assignment_id`, `dataset_id`, `job_id`) and rendered text in
`*_label` fields (`assignment_label`); metric keys stay machine-safe and are never labels.
The report reads a method's name from the `name` key of its result's `method_config.toml`.

**Fact storage.** A method's configured facts and the facts known only after setup are stored
in its `presentation.toml` through `facts_codec`, as keys and typed values with no rendered
text. Realized facts are one entry per system, because a realized fact can differ between
matrices and must never become a method-wide value.

**Artifact format rule.** Parquet holds tabular, row-per-entity numerical or categorical data
that polars aggregates; TOML holds nested per-run documents (identity, configuration,
presentation); JSON is not used for new artifacts; nothing rendering-specific (colours,
markers, labels, rendered text) is persisted. Strings in Parquet are identifiers or closed
categories only.

A completed method workload is persisted as one artifact set, defined once by
`benchmark_events.MethodBenchmarkArtifacts`; the writer
(`benchmark_events.write_method_benchmark_artifacts`) and the report's reader
(`reporting/stored_benchmark.py::read_result_directory`) both derive from it:

- `setup_events.parquet` (`setup_s` and `samples_s` are the fresh-memo timing; `memo_warm_setup_s`
  and `memo_warm_samples_s` the warm-memo timing of the same build, both null exactly for failed
  setups, and a completed setup has at least one warm sample; `n_dofs` is the matrix's row count,
  set for a failed setup too; `setup_device` is the `cpu`/`cuda`
  device the build ran on, and `solve_attempts.parquet` carries `solve_device` likewise; see
  `domain/solver/measurement-protocol.md`), `solve_attempts.parquet`, and `convergence.parquet` (one row per
  method, system and iteration with the relative residual and the nullable relative energy
  error). `solve_attempts.parquet` also carries the extra residual measurements as flat
  `residual_status` (`measured`/`unmeasured`), `rhs_norm`, `true_residual_rel` and
  `reference_status` (`solved`/`unavailable`), `reference_true_residual_rel`, `reference_reason`
  columns, and the timing-repeat agreement as `repeat_status`
  (`single`/`unchecked`/`agreed`/`diverged`) with `repeat_first_iterations` and
  `repeat_other_iterations`; a payload is null exactly when its status says so (the iteration
  counts are set only for `diverged`). `setup_events.parquet` carries the same agreement of
  each setup's timed repeats as `repeat_status` with `repeat_first_fingerprint` and
  `repeat_other_fingerprint` (the built preconditioner's fingerprint, set only for
  `diverged`). A table without them is rejected.
- `planned_systems.parquet`: one row per planned system, including systems whose setup
  failed, with its dataset, recipe key, matrix and RHS ordinal, the solver and timing
  settings it ran under. These are compute provenance: a case config edited later would
  describe different numerics than the ones timed. It holds no reference: the report
  resolves the configured reference from the stored methods.
- `summary.toml` (counts, the `[online]` workload sums `workload_setup_s`,
  `workload_setup_amortized_s`, `workload_solve_s`, `workload_online_s` and
  `workload_online_amortized_s` of the cost vocabulary in `domain/solver/README.md`, memory, and the
  method's `[fit]` table, a `status` of `not_applicable`, `known` (with `seconds`,
  `provenance` and, when recorded, `peak_bytes`) or `unavailable` (with a `reason` and no
  number); a `measured` fit ran inside the comparison and also stores `samples_seconds`
  (every timed repeat) and `device`, both required to read it back, while a `historical` one is
  the recorded training time of the method's trained models and stores neither;
  `offline_cost_codec.py` (`encode_fit_stage`, `decode_fit_stage`) is the one reader and writer,
  so a missing table, a measured fit without its samples or a bare measured cost on encode is an
  error and an unavailable fit is never a zero. No generation cost is stored: the report charges
  it from the dataset timings, so a new generation timing reruns no compare), `method_config.toml` (the canonical method config), and
  `presentation.toml` (the
  method's configured presentation, compact fact selection, per-system realized facts, and
  the presentation of each comparison matrix set it ran on, all through `facts_codec`: keys and typed values
  only). Its `[data_origin]` table records one closed status: `no_fit_data`, `inline_fit`,
  `checkpoint_verified` with the attested training-dataset digest, or
  `checkpoint_unavailable` with a reason; compare writes only the first two. The strict
  reader rejects old or malformed evidence.

The writer refuses a summary that does not reconcile with the workload's events and system
provenance that is not the planned systems in plan order. The persisted configuration is
`composition/comparison/models.py::canonical_method_config`: cosmetic and runtime fields are
omitted and a dataset source keeps its TOML form, so the report can parse it back into a
config.

**Runtime environment.** `shared/runtime_environment.py` holds the frozen `RuntimeEnvironment` and its string codec (`encode_environment`, `decode_environment`), shared by the result directories and the figure cards. `tracking/runtime_environment.py::collect_runtime_environment(device)` is the one impure reader (platform, the host's network name from `platform.node()` among them, os, torch, `importlib.metadata`, the neuralls checkout's revision (`neuralls_revision`: `checkout_revision`, a `DirtyRevision` only when `git status --porcelain` names a path under `src`, `configs`, `pipeline`, `dvc.yaml`, `pyproject.toml` or `uv.lock`, so the run branch's `dvc.lock` and stage outs never mark a result dirty; a git failure is `Unreported` with one warning carrying git's error) and the commit in torchalg's `direct_url.json`; the CPU model comes from `/proc/cpuinfo`, then `platform.processor()`, and any fact the platform cannot report is the explicit `Unreported.UNKNOWN`, never a raise); `encode_environment` flattens it to the stable string fields `host`, `device` (CUDA device name or `cpu`), `cpu_model`, `cpu_logical_count`, `torch_threads`, `torch_version`, `torchalg_version`, `python_version`, `revision` and `torchalg_revision`, which a compare method's result directory stores as `environment.toml`. `decode_environment` reads them back from `environment.toml` strictly: exactly those keys, only the text `unknown` as `Unreported` (see `shared/README.md`); the report requires every completed method's machine (all but `revision`, so the host too) to agree and every figure card cites that machine in `[source.environment]` and each method's revision in `[source.revisions]`. `collect_machine_facts(device, threads)` reads the same host, CPU and device facts, without revision and versions, for `pipeline/machine.yaml`; unlike the runtime environment it raises `UnreportedMachineFactError(fact)` for a fact it cannot read, since every timing is keyed on it. They are constant for one method's process, so its result directory stores them once and no parquet table or per-row record repeats them. No dtype is recorded: the stored datasets are pinned to float64 by the readers and no comparison-level dtype setting exists.

A report root carries `splits.toml` (`reporting/split_records.py`) beside `figure_index.toml`: one table per recorded dataset id (the report unit's datasets and every fit dataset) with the pinned split's content digest, train/validation/test row counts, the matrix ids of the fit (train and validation) and test folds, and the separation (`single_matrix_shared`, whose one matrix is in every fold by design, or `matrix_disjoint`). The report builds each record from the dataset's `split.json` and `dataset.h5` (`domain/solver/models/split_record.py::build_split_record`), so a dataset without a pinned split stops the report, and a split whose fit and test folds share a row, or a matrix of a multi-matrix dataset, is a `ValueError`.

**Result directory.** A compare method run as its own process writes its result directory
(`results/<case>/<config>/compare/<method>/`) with no tracking store, through
`reporting/result_directory.py`. `FileBenchmarkMethodSink` (a `BenchmarkMethodSink`) writes the
`MethodBenchmarkArtifacts` set above, `environment.toml` (`encode_result_environment`: the
`RuntimeEnvironment` string codec plus `measured_at`, a `MeasuredAt` UTC instant in ISO 8601 with
its `+00:00` offset, which the caller reads from the clock; DVC's run cache can restore a result
from an earlier run of the same deps, so the file says when each method was measured), `datasets.toml` and, last, `outcome.toml` holding an empty `[completed]` table, so a `[completed]` outcome
implies every other file. `FileWorkflowFailureSink` (a `WorkflowFailureSink`) writes `datasets.toml` and
`outcome.toml` holding `[failed]`: the `exception_type`, the `reason` and, in `[failed.context]`,
the failure's `phase`, `method`, `dataset` and `matrix_id`. The environment and the outcome are the
envelope every operation shares, written and read by `reporting/result_envelope.py`;
`reporting/method_outcome.py` reads a compare method's outcome from it. `datasets.toml` holds the
`DatasetVersion(dataset, data_digest, split_digest)` of every dataset the method was solved or
fitted on (`read_result_datasets`), so the report refuses a result whose datasets were generated
again. It is a file of its own, written by the one function that writes the outcome, because a
failed result stores no `presentation.toml` and an outdated failure must be refused too. The TOML files are written atomically
(`storage/text_files.py::write_checkout_text`), so an interrupted compare never leaves a torn
`outcome.toml`. The workload's config digest must be
`benchmark_events.method_config_digest` of its method config, the canonical digest of the
mapping `method_config.toml` stores, so the reader recomputes it from the directory alone.
New TOML files sort their keys. `stored_benchmark.read_result_directory` reads a path-only
`ResultDirectory` back as the `MethodFailed` outcome or a `CompletedResult` (a `MethodResult`,
its `WorkloadTotals`, the summary's counts, `[online]` sums and peak memory decoded once, its
dataset presentations, its environment and its `measured_at`, both from `environment.toml`
through `decode_result_environment`: a missing `measured_at` is `EnvironmentFieldsError`, one
that is no ISO 8601 time `InvalidMeasuredAtError(text)`, one not at offset zero
`NonUtcMomentError(moment)`), raising `IncompleteResultError(directory)` when
it has no `outcome.toml` (its run never finished) and `ConfigDigestMismatchError` when
`summary.toml`'s digest is not the recomputed one.

A report reads every method's result directory back through
`reporting/stored_benchmark.py`: `read_result_directory` gives each `MethodFailed` outcome or
`CompletedResult`. The report holds every method as one `ReadOutcome`: `ReadCompleted` (the
result, its path relative to the checkout, its `shared/digest.py::content_digest` and the
generation share the report charges it), `ReadFailed` (the `MethodFailed` outcome, path,
digest and the `PreparedMethodPresentation` the report described it with, since a failed result
stores none) or `ResultMissing` (no result directory, only where it would lie).
`read_stored_benchmark` joins the completed ones into a `StoredBenchmark` of `StoredMethod`s (a
`MethodResult` plus its `ResultSource`, the path, digest and revision, and its generation cost;
`StoredMethod.offline` is its `OfflineStages`), their dataset presentations and their one
machine. It rejects anything inconsistent: a presentation of another method, events for systems
that were not planned, a method stored twice, datasets presented differently by two methods,
two methods that planned different systems (`PlannedSystemsMismatchError(first, other)`) or ran
on different machines (`MethodMachineMismatchError(first, other, first_machine, other_machine)`, a
`MachineMismatchError(compared, first_machine, other_machine)`, the base it shares with an
analysis's `ExperimentMachineMismatchError`), and
no completed method at all (`NoCompletedMethodError`). The report root's `methods.toml`
(`methods_file.py::methods_payload`) lists, per method, the `path` and `digest` of the result it
read and its `outcome` (`completed` or `failed`, `reporting/result_envelope.py::OutcomeTable`),
or for a method without one its path and the outcome `missing`, so a report names the exact
results it was drawn from and the methods it lacks. A completed method also lists its charged
`generation` and its whole `offline` cost (`OfflineStages.charged_generation()` and
`combined()`), each a stage table of `offline_cost_codec.py` (`encode_stage`, `decode_stage`)
whose `status` says whether it is known, unavailable (with a `reason` and no number) or not
applicable, so publishing logs `generation_s` and `offline_s` without the dataset timings and
an unknown cost is never a zero. It lists the `fit` alone the same way, every method that has a
result with its configured `presentation` (`facts_codec.py::encode_method_presentation`), and a
root `machine` table (`encode_machine`, read back by `decode_machine`), so an analysis over several reports matches methods by
their facts, reads each cost and checks the machines agree from this one file per report.
`systems.parquet` beside it is the observation view of every method plus `held_out`, so the same
analysis reads every system's `n_dofs`, outcome, iterations and times without opening a result
directory.
The stored config keeps each dataset source in its TOML form, so a report-time
`pod_color_key` colour key groups methods by their fit dataset.

The DLKit dataset bridge stays generic. Platform helpers construct and patch
DLKit-native dataset entries with the names supplied by composition, but
platform does not own the canonical runtime naming policy itself. Storage-layer
artifact families such as `rhs.zarr`/`rhs.npy`, `solutions.zarr`/`solutions.npy`,
and `matrix.zarr`/`matrix.npy` stay in platform storage, while the composition
dataset contract decides which runtime entry names those artifacts map to.
Training artifact resolution preserves those on-disk sources as path-backed
dataset inputs, and platform adapters translate resolved entry specs into
concrete `NpyEntry` / `ZarrEntry` objects instead of eagerly converting whole
datasets into `ValueEntry` payloads.

That change improves separation of concerns and keeps format-specific loading
policy inside DLKit, including `NpyEntry` support for `mmap_mode`. It does not
by itself guarantee fully lazy `.npy` training because DLKit's current
`FlexibleDataset` still materializes non-lazy path entries during dataset
construction.

The `dlkit/` package is the runtime adapter boundary. It hides predictor and
inference integration details behind local abstractions so solver and
application code depend on structural contracts rather than DLKit return-shape
quirks or registry helpers.
Solver-side DLKit predictors must preserve fitted checkpoint transforms during
load so transform-aware models such as PCA-preprocessed preconditioners receive
inputs in the feature space they were trained on.
The adapter layer also owns compatibility shims for checkpoint inference when
DLKit metadata serializes constructor hyperparameters under a nested `params`
object; that flattening stays local to platform code rather than leaking into
solver or comparison orchestration.
Both DLKit entry points take the device from their caller: `DLKitAdapter(device)` and
`create_inference_predictor(checkpoint_path, device)` pass it to `load_model` and record it on
the predictor. DLKit never chooses a device (no `device="auto"`) and the adapters do not read
it back from the loaded parameters, so there is one decider, in composition. That decider is
`resolve_device` (CUDA when available, else CPU), so an Apple MPS host runs the models on CPU,
where DLKit's own choice would have picked MPS; the predictors run in float64
(`PrecisionStrategy.FULL_64`), which MPS does not support, and the matrices, residuals and memory
observer were already on the composition device.

The same adapter boundary owns lifecycle translation: solver-facing predictors
implement torchalg's idempotent `cleanup()` port by delegating to DLKit's
`CheckpointPredictor.unload()`/context-manager release path exactly once. This
keeps comparison orchestration free of DLKit-specific cleanup calls while still
making one-model-at-a-time evaluation deterministic for GPU memory.

Neural model input is prepared by `predictor_adapter.py`'s `_prepare_model_input`,
which takes a `torch.Tensor` and converts it to float64 with a leading batch
axis, which DLKit's predictor expects. It never sees a `csr_array`: a sparse
system matrix is densified before it reaches this layer, in `composition`'s
builder dispatch (`_DENSIFY_FOR_CSR`, one `O(n^2)`-cost INFO log line per
call), not here. Keeping the densify out of the adapter means this layer
stays a plain tensor-shape step with no format branching of its own.

`DLKitPredictor` exposes a `required_inputs: tuple[str, ...]` property so that
the solver layer can derive which extra arrays a neural model needs without
consulting the comparison TOML. A compared network's `extra_input_names` is replaced
by `composition/comparison/trained_methods.py::resolve_method` with the names the model's
training recorded in its fit record, so the case's value never reaches the build.

When extra inputs are bound, `DLKitPredictor.apply()` resolves the primary
(residual) tensor's `forward()` kwarg name from the checkpoint's own
`CheckpointPredictor.feature_names` (training-order truth persisted at save
time) instead of assuming it is always named `x`. This lets multi-input
architectures like DeepONet (`forward(branch, trunk)`) resolve correctly: the
primary name is whichever declared feature isn't already bound as an extra
input. It falls back to `x` only for legacy checkpoints with no persisted
`feature_names`, and raises a clear error if the checkpoint's declared inputs
and the bound extra inputs don't leave exactly one candidate.
DLKit itself also validates the resolved name against the checkpoint's
persisted `forward_arg_map` before calling the model, raising
`dlkit.common.errors.ForwardContractError` on a mismatch; the adapter's error
boundary translates that into `RuntimeError` alongside every other DLKit
framework failure.

## Boundary

Platform code may depend on domain protocols and domain data structures, but it
should not own business rules or assignment orchestration.

DLKit is the only logger of a training job's artifacts: neuralls uploads nothing for training,
and its outputs are files (`storage/trained_model.py`). `TrainedModels(key, output_dir,
checkout)` names where one case config's trained models lie: each assignment's checkpoint
`<output>/models/<case>/<config>/<assignment>/model.ckpt`, heavy and never leaving the machine
that trained it, and its fit record `fits/<case>/<config>/<assignment>.toml` in the checkout,
small enough for DVC to cache and push. `write_checkpoint` copies the job's checkpoint there by
overwriting the file in place, since a DVC out on a shared drive may refuse a delete or rename.
`checkpoint_md5(path)` is the `CheckpointMd5` of a checkpoint's bytes, md5 because DVC's lock
records the same hash of the `model.ckpt` out. `CheckpointArchive(root)` is the machine's
write-once archive under the archive root (`NEURALLS_ARCHIVE_DIR`, `checkpoint_archive(settings)`,
`ArchiveRootUnsetError` when unset): `keep(source, md5)` copies a checkpoint to `<root>/<md5>.ckpt`
unless that file exists, writing a staging file of the call's own (`<md5>.ckpt.<uuid>.partial`)
and renaming it onto the final name, so the final name only ever names a complete file and a later training of the same assignment never
overwrites the model an older result was computed from; `holds(md5)` says whether a copy with
those bytes is there. Training archives the job's own checkpoint, not `model.ckpt`, which every
checkout of the machine shares. `encode_fit_record`/`write_fit_record` and
`read_fit_record`/`decode_fit_record` are the fit record's one TOML codec, its keys one `_Key` enum
shared by both; the record's `[checkpoint]` table holds the `md5` and the `archive` name derived
from it (`<md5>.ckpt`, relative to the archive root), and a malformed file is
`InvalidFitRecordError(path, reason, detail)`, `reason` an `InvalidFitRecordReason` (not TOML, a
missing or mistyped field, a negative wall time, unknown folds, a malformed data digest, split digest or md5,
an archive name its md5 does not give, not exactly one tracking table). `remove_fit_record` deletes
an assignment's record before training overwrites its checkpoint. Which
local checkpoint a finished job left (dlkit's reported path, its best or last checkpoint
artifact, else the newest `*.ckpt` of the workspace's checkpoint directories,
`storage/checkpoints.py::get_latest_checkpoint`) is composition's choice
(`assignments/_training_artifacts.py`). Nothing reads a model back from a tracking store.

MLflow-specific policy also belongs here: safe metric-key sanitization, search
filter escaping, workflow tracking-environment resolution and report metric keys all
stay under `platform.tracking` so orchestration code does not reimplement
third-party rules. Clients come from an injectable
`mlflow_client.py::MlflowClientFactory` (default: the real `MlflowClient`), through
`services.py::MlflowTrackingServices`.
A session tracks to one `TrackingStore` (`config/tracking_store.py`): `SqliteStore(db)` or
`ServerStore(url)`, parsed once from a URI by `parse_tracking_store`. Only `http://`,
`https://` and `sqlite:///` with an absolute database path parse; anything else, a `file:`
store included, raises `TrackingUriError` with a typed `reason`. `resolve_tracking` is the
pure precedence: `MLFLOW_TRACKING_URI`, else the active profile's `tracking_uri` (carried on
`NeurallsSettings.tracking_store`, which only the profile sets), else
`<output root>/mlruns/mlflow.db`; its `ResolvedTracking(store, source)` names which. A case
config has no tracking table (`CaseConfig` forbids unknown keys), and every training logs to
dlkit's MLflow backend. Each train and eval session resolves once
through `mlflow.resolve_session_tracking`, which logs the store and its source, as a warning
for the sqlite fallback, and hands the store down as a value. dlkit reads only its job
settings' `tracking.uri`, which training and evaluation patch from that store;
`mlflow_environment` exports `MLFLOW_TRACKING_URI` for library code that opens MLflow without
a URI. Every experiment is `neuralls/<case>/<config>` (`config/case_path.py::CaseConfigKey.experiment_name`; each key part is one named path segment: not empty, `.` or `..`, and without a separator or whitespace).
`ensure_experiment_on(client, name, store)`, through a client already bound to the store, gives a
new experiment `experiment_artifact_location(store, name)`:
a sqlite store's `artifact_root`, `artifacts` beside the database (`<output root>/mlruns/artifacts`
for the fallback), the root dlkit's sqlite backend derives too, so an experiment keeps one
artifact root whichever of the two creates it; every `http(s)` server is treated as
artifact-proxied, so its experiment's artifacts go to `mlflow-artifacts:/<experiment name>`. A
training experiment dlkit creates first keeps the server's default root.

Storage validation owns concrete dataset-layout checks. Comparison matrix/RHS
preflight belongs under `platform.storage` because it depends on manifest and
artifact-layout knowledge rather than workflow sequencing.
Generated-RHS workflows therefore validate only the matrix artifact they
actually consume, while dataset-backed RHS workflows validate both matrix and
RHS artifacts.
The same boundary owns filesystem replacement, stale artifact cleanup, and
write-failure enrichment for dataset artifacts so CLI callers receive
operation- and path-specific diagnostics without importing storage policy into
composition. Same-format generation rewrites replace the previous artifact set;
cross-format rewrites remain blocked by the manifest guard before persistence.

Dataset storage is split by responsibility:
- `storage/manifest.py`: typed dataset manifest dataclasses and JSON serialization. The manifest holds no generation timing, so its bytes depend only on the config and the data
- `storage/generation_timing.py`: a dataset's generation timing, a `shared/device.py::ResourceUsage`, and its one TOML codec (`write_dataset_timing`, written to a `.partial` file and renamed into place: `duration_seconds` and `peak_memory_bytes`; `read_dataset_timing`, where a missing file is `MissingGenerationTimingError(path)` and a file that is not UTF-8 TOML or holds anything but exactly a finite, non-negative `duration_seconds` and a non-negative integer `peak_memory_bytes` is `InvalidGenerationTimingError(path)`); `dataset_timing_path(checkout, dataset)` is `<checkout>/timings/datasets/<dataset id>.toml`, and `FsGenerationTimingStore(checkout)` reads (`read_dataset_timing`), writes and discards it by `DatasetId`.
- `storage/generation_formats.py`: the manifest vocabulary the streamed writers share. Manifest
  assembly is `build_dense_manifest(...)`, which takes array shapes and the run's `DatasetScaling` (scaling, matrix norm, one `alpha` per matrix sample id). `dataset_readers.try_read_matrix_scaling(path, row)` maps the dataset row to its `MatrixSampleId` through `matrix_sample_index` and returns that matrix's `PersistedMatrixScaling`; a dataset without `matrix_sample_index` raises `MissingMatrixSampleIndexError` (the canonical triplet reader likewise), so a row is never read as an id. `dataset_readers.matrix_row` finds a row's stored matrix copy from the copy count and `matrix_sample_index`, never from a layout flag: one copy per row is read at the row, one copy per distinct matrix id at the id's rank in the order the rows first reference the ids (a single-matrix dataset at 0), and any other count raises `InconsistentMatrixStorageError` (stored copies, rows, distinct ids) instead of reading a wrong matrix. `dataset_readers.load_row_matrix(dataset_dir, row)` reads a row's matrix through it. `read_dataset_manifest` reports an undecodable `scaling` or `provenance` block (a manifest from before system scaling) as `InvalidDatasetManifestError(dataset_dir, field)`, a `ValueError`, so the dataset cannot be read until its dataset stage rewrites it.
  The per-format differences are carried by a `ManifestLocations` DTO (one `ArtifactLocation(path,
  key)` per artifact), and `zarr`/`hdf5` read the physical matrix shape back from the written
  container. No generation writer buffers samples here. `npy` is not a generation format; the
  build entry point refuses it (see `composition/README.md`), and npy datasets stay readable
  through the reader modules.
- `sparse_io/`: storage-agnostic CSR conversions, member layouts, the sparse reader and stream writer
  protocols, and the zarr and hdf5 backends selected by format name through `registry.reader_for` and
  `registry.open_stream_writer`. See
  `sparse_io/README.md`.
- `storage/csr_storage.py`: `open_csr_matrix_stream`, the streamed CSR matrix writer used by generation
  (zarr or hdf5, one sample at a time) and
  `describe_csr_matrix_group`, which reads the manifest descriptor back from a zarr group.
- `storage/dataset_readers.py`: manifest-driven read helpers and explicit resolved dataset contracts;
  `load_row_matrix` reads a row's CSR matrix through the reader registered for the artifact's
  format (dense datasets are converted to CSR).

`storage/manifest_io.py::load_dataset_manifest` reads from disk on every call: no process-wide cache, so a read after a write or a regeneration in the same process always sees the file as it is now (a manifest is small JSON).

Safe comparison selection relies on manifest-declared metadata artifacts stored
in the dataset's native format. Mature datasets may expose:

- `row_kind`
- `matrix_sample_index`

Readers derive safe RHS candidates from `row_kind`; they do not trust ad hoc
filenames or stored allowlists. Storage owns persistence and artifact
resolution, while the compact integer encoding/decoding boundary lives in
shared pure codecs so domain and composition code do not depend on platform.
When datasets expose `matrix_sample_index`, the canonical triplet resolver uses
that binding to load the matching matrix for a selected `(rhs, solution)` row.

Case-driven comparison sample selection stays explicit and deterministic, and
is decided once by the composition planner (`composition/comparison/plan.py`)
from `dataset_shape.py` — `classify_dataset` (single vs multi matrix, from the
unique ids in `matrix_sample_index`), `load_held_out_fold` (the pinned
`split.json` test rows grouped by the matrix id each is bound to) and
`system_dimension` (the system order, from the manifest's RHS shape). A matrix
id is the sample id the generator bound rows to, a different number from the
dataset row; the planner hands `load_system_arrays` the dataset row, and the
readers find its stored matrix copy through `matrix_row`. Platform itself performs no leakage inference
and has no notion of a test position. Dataset-backed `rhs_source` entries
resolve a canonical manifest-backed triplet for the one planned row;
`raw_rhs` sources point at concrete RHS vector files; `raw_lhs` sources point
at concrete solution-side vector files that comparison transforms into an RHS
with `A @ vector` and the configured scale. Every system solves on a matrix of
its own dataset, so an external vector is accepted only when its length equals
that dataset's `system_dimension` (`storage/comparison.py::external_vector_length`
reads it, memory-mapping `.npy` files, with the same row-selection and
`sample_index` bounds rules as `load_system_arrays`).

Training artifact persistence also stays generic: platform storage writes the
already-normalized numpy payload it receives from composition without
reintroducing DLKit prediction-key fallback logic.

## Identity columns

A reader outside neuralls redraws figures and builds tables from a report's parquet files and must never parse a method id
or a directory name: result directories are shortened with a hash, and an id pattern breaks with every new method family.
So every stored table states its identity as typed columns after its own (`reporting/table_identity.py`):

- `matrix_set` and `rhs_class` (the lossless recipe key), both `String`: the matrix set and right-hand-side class of the
  row, null where a group figure's table pools several. One name per concept in every stored table: `systems.parquet`
  states both per system under these names (`systems_table.py` renames the view's `dataset` and `recipe` on the way out
  and back), and the scaling tables state `rhs_class` and, where a row lies at one point, `matrix_set` and `experiment`
  (the point's `<case>/<config>`); `slopes.parquet`, whose rows span the points, has no `matrix_set`.
- The fact columns of the row's method, from `domain/presentation/fact_columns.py::method_facts`, the one derivation every
  table shares: `family` (the method's name as its label writes it), then one column per fact of its label **named by the
  fact's catalog key** (`rank`, `coarse_dimension`, `threshold`, `iteration_count`, `sample_count`, ...), ASCII and one
  key per column, so two keys of one symbol (`rank` and `coarse_dimension`, both `c`) never share a column. The dtype
  follows from the kinds the catalog allows the key: `Int64`, `Float64` or `String`. A key that takes a number or a
  named rule (`smoother_damping`, `damping`: `0.6` or `auto`) has two columns, `<key>` (`Float64`) and `<key>_rule`
  (`String`), exactly one non-null where the method has the fact. `fit_data` names what generated the method's fit data
  (a strategy, or `Mixture`) and that data's facts lie in `fit_data_<key>`, also where the label writes them inside the
  method's parenthesis (POD-CG: `rank` is the method's, `fit_data_iteration_count` and `fit_data_sample_count` the
  data's); each further strategy of a mixture lies in `fit_data__<strategy>__<key>`. A bare key is therefore always a
  fact the method declared itself, and the generation keys that have the name of a table column (`metric`, `mean`) only
  occur behind the prefix. A fact a method does not have is null. They are the facts `method_identity` is made of, and
  `method_fact_table` refuses two methods of one report (or two series of one right-hand-side class) whose rows are
  equal (`IndistinctMethodFactsError`, naming both). Known limit: a stored result holds no fit dataset id, so two methods
  that differ only in the dataset they were fitted on are refused there instead of being merged silently.
  `with_method_facts` refuses a table that already has a column named like a fact column (`FactColumnClashError`), which
  a join would otherwise rename silently. **Which fact columns a table has depends on its report's methods**: tables of
  several reports are concatenated diagonally (`pl.concat(..., how="diagonal")`), a missing column being a null.
- `reference_<column>` for the method a row compares against, on the offline break-even tables.
- `n_planned_systems` and `n_converged_systems` (`Int64`): the method's planned and converged systems of the group, only
  on a table whose rows stand for one method, aggregate over the group and state no planned count of their own
  (`figure_table.py::KINDS_WITHOUT_GROUP_COUNTS` lists the others: a summary or profile row keeps its own `n_planned`,
  whose unit is a matrix for a setup time, and a break-even row compares two methods and has neither's). So a row never
  holds two planned counts.

`figure_table.py::identified_table` appends them when `FigureRecorder.record` stores a table, from the `GroupIdentity` the
figure was staged with (`TABLE_METHOD_KEYS` says which columns of each kind name methods). `figure_index.toml` lists each
table once under `tables`: its `path`, `kind`, the names of its `method`, `matrix_set` and `rhs_class` columns, its
`counts` columns and its `facts` and `reference_facts`, each a table per column with its `type` (`integer`, `decimal`,
`text`) and, for a fact, its catalog key `fact` and plain `symbol` (`rank = { type = "integer", fact = "rank", symbol =
"c" }`), so a reader labels an axis without a second table. `kind` is a `TableKind` or a `table_index.py::RootTableKind`
(`systems`, `scaling_series`, `scaling_slopes`, `scaling_breakeven`). The index of a scaling analysis lists its three
tables in the same shape, `method` being the `series` column (`scaling_tables.py::write_scaling_tables`). So the
columns are found without opening the parquet. The per-iteration `convergence` and `solve_attempts` tables stay compare
artifacts under `results/`; a method's facts for them are its `presentation` in `methods.toml`.
