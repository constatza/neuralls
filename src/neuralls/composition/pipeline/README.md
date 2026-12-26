# composition/pipeline

Assembly of the DVC pipeline: what each stage reads, the code and package versions it depends
on, the rendered stage graph and its files, and the command every stage runs. Each module is a
pure core over in-memory values plus one thin shell.

## Workspace layout (`layout.py`)

`neuralls pipeline render` owns `dvc.yaml`, `pipeline/runtime-versions.toml` and every file under
`pipeline/units` and `pipeline/code`; `dvc.yaml` reads each machine's data roots from the
git-ignored `pipeline/machine.yaml` (`vars`). `UnitKind` (`family`, `dataset`, `train`,
`compare`, `report`) is the closed set of stage kinds: a unit is `pipeline/units/<kind>/<name>.toml` (`unit_path`) and a kind's
code dep `pipeline/code/<kind>.toml` (`code_path`). `unit_kind_of(path)` reads the kind from the
directory below `pipeline/units`; any other path is `UnitPathError(path, reason:
UnitPathRejection)` (`NOT_UNDER_UNITS`, `UNKNOWN_KIND`). A train unit is
`pipeline/units/train/<case>/<config>/<assignment>.toml`, the place `train_stage.py::TrainTarget`
names; `TrainTarget.of_unit` reads case, config and assignment back from it (else
`NOT_A_TRAIN_UNIT`), so the stage finds its two outs from where its unit lies: the checkpoint
`${roots.output}/models/<case>/<config>/<assignment>/model.ckpt` (`TrainTarget.checkpoint`) and
the fit record `fits/<case>/<config>/<assignment>.toml` (`TrainTarget.fit_record`), the places
`platform/storage/trained_model.py` names for every reader. A compare unit is
`pipeline/units/compare/<case>/<config>/<method>.toml`, the place `compare_stage.py::CompareTarget`
names; `CompareTarget.of_unit` reads case, config and method back from it (else
`NOT_A_COMPARE_UNIT`), so the stage finds its result directory, `results/<case>/<config>/<method>`
(`CompareTarget.result`), from where its unit lies. A report unit is
`pipeline/units/report/<case>/<config>.toml` (`report_stage.py::report_unit_path`) of the
`assignments/report_inputs.py::ReportTarget` it reports; `report_target_of_unit` reads case and
config back from it (else `NOT_A_REPORT_UNIT`), so the
stage finds every method's result directory, `results/<case>/<config>/<method>`
(`ReportTarget.result`), and its report directory, `reports/<case>/<config>`
(`ReportTarget.report`). `ReportTarget.compare_stage(method)` and `ReportTarget.report_stage()`
own the stage names. Both targets hold the case config as a
`platform/config/case_path.py::CaseConfigKey` (case, config), which `CaseConfigPath.key` gives
for a config file. Every family writes its members to `family_out(name)`,
`${roots.raw}/families/<name>` under `FAMILIES_DIR`, so the render can tell a source whose family
config is missing from a hand-placed raw file.

## Render (`render.py`)

`render_pipeline(cases, families, sources, runtime, launcher, roots) -> RenderedPipeline` is pure.
Its inputs are configs the shell loaded with sentinel roots (`SymbolicRoots`): `LoadedFamily(path,
config)`, named by its file's stem, and `LoadedCase(path, datasets, comparison, train, configs)`: the dataset
config of each `[[datasets]]` entry, sweep members included, either `NoComparison()` for a
case that plans no system or `LoadedComparison(compare, report)`, `configs`, the repository
configs the case names (`assignments/compare_inputs.py::unit_configs`: dataset configs, sweep
specs, jobs and the dlkit profiles each job merges), and `train`, one
`LoadedTrainUnit(unit, inputs)` per assignment dlkit trains (`assignments/train_units.py::train_units`:
the case narrowed to the assignment, its job and its dataset, `platform/config/units.py::narrow_to_assignment`)
with what its stage reads (`assignments/train_inputs.py::train_inputs`). `LoadedComparison` holds one `LoadedCompareUnit(unit,
inputs)` per compare method, the case narrowed to the method
(`assignments/compare_units.py::compare_units`) and what its stage reads (`compare_inputs`,
below), and one `LoadedReport(unit, inputs)`, the case narrowed to what the report reads
(`platform/config/units.py::report_unit`) and what its stage reads (`report_inputs`, below). The result holds the `PipelineGraph`, each unit
document by its `RepoPath` (`platform/config/unit_writer.py`), one code document per `UnitKind`
and the runtime-versions document.

- Paths: `pipeline_path(path, roots, stage)` is the one mapping. A path under a sentinel is a
  `RootedPath`, a path in the checkout a `RepoPath`; anything else is `StrayPathError(stage,
  path)`, since another machine could not read it. An out must be a `RootedPath`
  (`OutOutsideDataRootsError(stage, path)`).
- `family-<f>`: deps its unit, `pipeline/code/family.toml` and `pipeline/runtime-versions.toml`;
  out the family's `[output] dir`, uncached, which must be `family_out(f)`
  (`FamilyOutLayoutError(stage, out, expected)`).
- `dataset-<id>`: one stage per dataset id over every case. The same id with two different
  configs is `ConflictingDatasetConfigError(dataset_id, first_case, second_case)`; a non-HDF5
  dataset is `NonHdf5DatasetError` (`rules.py`). Deps: its unit (`[split]` included), each source
  from `dataset_inputs` (below), then `pipeline/code/dataset.toml` and
  `pipeline/runtime-versions.toml`. A source under a family's out depends on that out exactly, so
  DVC orders the family stage first; a source under `FAMILIES_DIR` but under no family out is
  `FamilyNotRenderedError(stage, path)`, since no stage builds it; a glob whose literal root is
  under no family out and not under the raw root is `UnlinkedGlobRootError(stage, root)`, since
  it could read another stage's files with no link DVC knows of. A held-out family slice (a
  `matrix_path` glob matching a held-out member) must declare `samples` adding up to the members
  it reads, counted from the family's planned files with generation's own id rules
  (`domain/generation/sample_ids.py::index_matched_files`), and a `first_n`
  sweep of a compare unit over it must select at most that many: else
  `FamilySliceError(reason, dataset, held_out=, declared=)`, `reason`
  `samples_not_held_out_count` or `first_n_above_held_out_count`. Outs: `dataset.h5`, `split.json` and
  `manifest.json` in `<[output] data_dir, else ${roots.processed}>/<id>/`, uncached, and the
  cached `timings/datasets/<id>.toml`.
- `train-<case>-<config>-<assignment>`: one stage per train unit. Deps: its unit, then every
  input from `train_inputs`: the job, the dlkit profile files it merges, `configs/tracking.toml`,
  the dataset config, and `dataset.h5`, `split.json` and `manifest.json` of the assignment's
  dataset (a dataset stage's outs, so DVC trains after generating); then
  `pipeline/code/train.toml`, `pipeline/runtime-versions.toml` and the params dep
  `pipeline/machine.yaml: machine`, since the fit record keeps the training's wall time. Outs: the
  checkpoint, uncached and persisted (heavy, it never leaves the machine that trained it), and
  the cached fit record, which DVC pushes. Training also keeps a write-once copy of the
  checkpoint, `<md5>.ckpt` in the archive root, which is no out: the record names it by the md5
  it carries, so compare loads that copy, and a result computed from an older model still finds that model after a retrain. The unit document is `train_unit_document` of the
  narrowed case: only the assignment (its `display_name` titles the runs), its job (path and
  `architecture`), its dataset source and the case's notation, which the run names render; the
  systems and the compare and report settings are not written, so retuning a solve or restyling a report never retrains. Render and every
  stage refuse to run with a dlkit job patch variable (`DLKIT_<SECTION>__<key>`) set (`DlkitOverridesError`), since dlkit
  would merge it into every job: render in `checkout_render.py`, every stage once in
  `stage_start.py::start_stage`.
- `compare-<case>-<config>-<method>`: one stage per compare unit, `<case>` the case config's
  directory and `<config>` its stem. Deps: its unit, then every input from `compare_inputs`: the
  dataset configs, sweep specs and job configs the unit names, each job's dlkit profile files
  (`job_profile_files`: dlkit's `load_job` merges them when compare names or builds the method),
  `dataset.h5`, `split.json` and
  `manifest.json` of each matrix dataset and each fit dataset, `split.json` and `manifest.json`
  of each dataset a loaded model was trained on (its fit record must match that split and
  the data digest of that manifest, which also presents the method), each such model's checkpoint and fit record (a train stage's outs,
  so DVC compares after training), and the vector files of `raw_lhs` and `raw_rhs` RHS sources; then `pipeline/code/compare.toml`,
  `pipeline/runtime-versions.toml` and the params dep `pipeline/machine.yaml: machine`, so a unit
  timed on another machine or with another thread count reruns. Out: the cached
  `results/<case>/<config>/<method>`. The unit document is `case_unit_document` of the narrowed
  case, notation and report settings at their defaults, so restyling a report reruns no compare.
  The shell refuses two methods of one name (`DuplicateMethodNameError`); a case that plans no
  system has no compare stage.
- `report-<case>-<config>`: one stage per case config with a comparison. Deps: its unit, then
  every input from `report_inputs`: the configs the unit names (each job with its dlkit profile
  files), every method's result directory
  (each a compare stage's out, so DVC runs the report after them), `dataset.h5` and `split.json`
  of each of the unit's datasets and each fit dataset, whose pinned splits `splits.toml` records,
  the fit record of each trained model a method loads, `manifest.json` of each training dataset,
  and `timings/datasets/<id>.toml` of each fit and training dataset, whose generation time the
  method's offline cost charges a share of (a fit dataset in no case's datasets has no stage writing its timing:
  `FitDatasetNotRenderedError(stage, path)`); then `pipeline/code/report.toml` and
  `pipeline/runtime-versions.toml`. It times nothing, so it reads no machine params: a result,
  dataset, timing, unit or code change reruns it, a new generation timing reruns it and no
  compare. Out: the cached `reports/<case>/<config>`. The unit document is `case_unit_document`
  of `report_unit(case)`: every method entry and assignment with its job and dataset, the
  datasets the systems are drawn from, the report settings and the notation, with the systems
  and the other compare settings at their defaults.
- Runtime versions are a dep of every stage: a numerics library upgrade can change the bytes a
  stage generates, and a rerun that writes the same bytes changes no out hash, so nothing
  downstream reruns.
- Order: families, then datasets, then train stages, then compare stages, then report stages, each sorted by name, so the case order
  changes no file. Two
  stages sanitized to one name are `DuplicateStageNameError`.
- Commands: `launcher + ("stage", <unit path>)`. Production uses `PRODUCTION_LAUNCHER`
  (`("neuralls",)`), the console script, which is the same on every machine; a path to the
  interpreter would differ per machine and need quoting.
- Code deps: each kind's closure starts from the module its runner lives in
  (`family_stage.py`, `dataset_stage.py`, `train_stage.py`, `compare_stage.py`, `report_stage.py`) and from `stage_start.py`, which every stage runs
  first, each read off the imported module, so renaming one cannot leave a stale entry. The
  dispatch over kinds (`stage_runner.py`) is in neither, so one kind's runner never enters the
  other kind's closure.

## Workspace (`workspace.py`, `checkout_render.py`)

- `pipeline_files(rendered)` is the text of every file: `dvc.yaml` through PyYAML
  (`safe_dump`, keys in render order, block style, no line folding), the rest through `tomli_w`,
  each headed by a "rendered" comment.
- `PipelineWorkspace` is the port (`read`, `write`, `delete`, `files_under`); the filesystem
  adapter is `platform/storage/pipeline_workspace.py::FsPipelineWorkspace`.
  `check_workspace(rendered, workspace)` returns a `WorkspaceDiff(changed, added, stale)` and
  writes nothing; `write_workspace` writes the changed and added files and deletes the stale
  ones, any file under `pipeline/units` or `pipeline/code` the render no longer produces.
- `checkout_render.py` is the shell: it finds the checkout holding the working directory
  (`find_checkout_root`), loads `configs/cases/**/*.toml` (`load_case`, which also builds each
  compare unit and the report unit and resolves their inputs with the sentinel settings) and
  `configs/families/**/*.toml` with sentinel roots, reads `src/neuralls` and `uv.lock`, and writes (`write_rendered_checkout`) or
  checks (`check_rendered_checkout`). Before rendering it refuses every `*.toml` under
  `configs/datasets`, `configs/jobs` and `configs/profiles` that no case's `configs` names
  (`render.py::require_no_orphan_configs`, `OrphanConfigError(paths)`): no stage reads such a
  file, so an edit to it would change nothing that runs.

## Inputs (`inputs.py`)

`dataset_inputs(config) -> DatasetInputs` is the one resolver of what a dataset stage reads
besides its unit; the render declares its `sources` as deps and generation takes every path from
it (`DataGenerationContext.inputs`), so the two cannot drift. Each source is a
`domain/generation/sample_ids.py::SourcePath` (`GlobPath`, declared as its literal root, or
`FilePath`): the matrices, parameter files, solution bindings and RHS stream of `[source]`, each
archive strategy's files (its own glob, else the generation-level or `[source]` fallback), and
`strategy_files`, the files each synthetic strategy's own `solutions_glob` and `rhs_glob`
(`StrategyFileOption`) name. `strategy_options(name, options)` is what a synthetic strategy runs
with: its file options replaced by these. No `[source] matrix_path` is
`MissingMatrixSourceError(dataset_id)`. A family stage reads nothing besides its unit.

`assignments/compare_inputs.py::compare_inputs(unit, config_dir, settings, models) -> CompareInputs(configs,
dataset_dirs, training_dataset_dirs, trained_models, raw_vectors)` is the one resolver of what a compare stage reads besides its
unit, each path once: the render declares it and `run_compare_unit` checks it before running
(`require_compare_inputs`, `MissingCompareInputsError(missing)`), then checks every trained model
the method loads with `comparison/trained_methods.py::require_current_models`: its fit record of
the dataset, its data and its split as they are now, its checkpoint's md5 the one the record names
(`StaleFitRecordError`: `OTHER_DATA` when the dataset was generated again with other data,
`OTHER_CHECKPOINT` when another training replaced the file). Both checks
come before the result directory is emptied, so neither `neuralls compare` nor the stage ever
runs a model its record does not describe. `dataset_dirs` are the matrix and fit datasets, each
read whole (`DATASET_FILES_READ`) and held while the method runs (`hold_datasets`). A fit dataset is the
`InlineFit.fit_dataset` of each method the unit solves with, declared or generated from a POD
recipe assignment (`fit_dataset_dirs`, from `compare_units.py::case_method_specs`). A method that
loads trained models adds each model's checkpoint and fit record (`trained_models`, from the
`TrainedModels` of the case config: `assignments/case_models.py::case_trained_models`) and the
`TRAINING_DATASET_FILES_READ` (`split.json`, `manifest.json`) of each dataset a model was trained
on.

`assignments/report_inputs.py::report_inputs(unit, config_dir, settings, *, checkout, target) ->
ReportInputs(configs, methods, dataset_dirs, fit_timings, fit_records)` is the one resolver of what a report
stage reads besides its unit: the render declares `ReportInputs.files` and
`assignments/comparison_report.py::run_report_unit` reads exactly what it lists. `methods` holds
one `ReportedMethodInput(config, source, result)` per method of the case, in case order: the
configuration the case declares, its `MethodDataSource` and its result directory.
`ReportedMethodInput.resolved()` passes them through `comparison/trained_methods.py::resolve_method`,
as compare does, so the stored result must have run the resolved configuration
(`StaleResultError` otherwise) on the datasets as they are now (`StaleResultDataError` otherwise), and its origin decides the generation share it is charged.
`dataset_dirs` are the unit's datasets, then each fit or training dataset not among them; `fit_timings` maps
each fit or training dataset directory to its generation timing file, and `fit_records` lists the
fit record of every trained model a method loads. Every dataset is read whole (`dataset.h5`,
`split.json`, `manifest.json`) and held while the report is written (`hold_datasets`), which
needs its manifest to see that it is finished and unchanged.

## Stage runners (`stage_runner.py`, `stage_start.py`, `family_stage.py`, `dataset_stage.py`, `train_stage.py`, `compare_stage.py`, `report_stage.py`)

`run_unit(unit, settings) -> StageRun(machine, written)` runs one unit in this process: it reads
the unit's kind from its path relative to its checkout, runs `start_stage` and dispatches
exhaustively on `UnitKind`. `start_stage(checkout, settings)` holds no dispatch: it checks the
installed runtime packages against `pipeline/runtime-versions.toml` (`require_installed` with
`installed_pin`, which reads `platform/installed_packages.py`: a release pin's installed version,
a git pin's commit from `direct_url.json`), then enters the machine (below). `run_family_unit` loads the unit as a family config and writes its members
(`generate-family`'s core); `run_dataset_unit` builds the dataset through
`process_data_from_config` (`generate-single`'s core), keeping its timing in the checkout
holding the unit. `run_train_unit_file` loads the unit as a case and trains its assignment through
`assignments/training_batch.py::train_unit` (`neuralls train`'s core) into the checkpoint and fit
record `TrainTarget` names; a failed training raises `TrainingFailedError(assignment, error)`, so
the stage exits non-zero and DVC records nothing. `run_compare_unit_file` loads the unit as a case and runs its
one method through `assignments/comparison_batch.py::run_compare_unit` (`neuralls compare`'s core)
into `results/<case>/<config>/<method>` of the checkout holding the unit; the method's own failure
is its `[failed]` outcome and the stage exits 0. `run_report_unit_file` loads the unit as a case
and writes its report through `assignments/comparison_report.py::run_report_unit`
(`neuralls report`'s core) from `results/<case>/<config>/*` into `reports/<case>/<config>` of the
checkout holding the unit.

The family, dataset and train runners overwrite their outs on a data root in place and never delete or rename a previous run's file:
outs on a data root are `persist: true`, and a share refuses to delete or rename a file a past
run opened (`platform/storage/text_files.py::write_share_text`). A text out in the checkout
(`results/`, `fits/`, `timings/`) is written to a `.partial` file and renamed into place
(`write_checkout_text`), so an interrupted stage leaves the old file or the new one. A family whose output directory holds a file no member writes fails with
`StaleFamilyMembersError(output_dir, stale)` (`composition/generation/family_generation.py`).

## Machine (`machine.py`)

`dvc.yaml` resolves every data path through `pipeline/machine.yaml`, while a stage writes
through the profile's roots; if they differed, DVC would hash one directory while the stage
wrote another.

- `profile_roots(settings)` spells the four roots (raw, processed, output and the checkpoint
  archive, `roots.archive`, which every stage needs as it needs the raw root) as the file does, each a
  `domain/pipeline/machine.py::RootSpelling` (`Path.as_posix()`: forward slashes, a UNC share
  `//host/share/...`); an unset one is `UnsetRootError(variable)`.
- `write_machine(checkout, settings, threads)` (`neuralls pipeline machine`) writes the roots
  and `platform/tracking/runtime_environment.py::collect_machine_facts` on `resolve_device()`;
  `threads` None takes `torch.get_num_threads()`. A fact the platform cannot read is
  `UnreportedMachineFactError(fact)`, never an "unknown" value: every timing is keyed on it.
- `require_matching_roots(settings, machine_vars)` raises `MachineRootsMismatchError(mismatches)`
  listing each `RootMismatch(root, profile, machine)`.
- `require_matching_facts(recorded, live)` raises `MachineDriftError(mismatches)` listing each
  `domain/pipeline/machine.py::FactMismatch(fact, recorded, live)` of the detected facts
  (`MachineFact`: host, CPU model, CPU count, device; the thread count is applied, not detected):
  a timed stage declares the file's facts as params, so a timing taken on another machine would
  be keyed on the wrong one. `live_machine_facts(threads)` reads them on `resolve_device()`.
- `checked_machine_vars(checkout, settings)` reads the file (`platform/config/machine_vars.py`)
  and checks the roots and the running machine against it. The device fact is checked against
  `resolve_device()`, the device compare solves on and fits a `fit_device = "auto"` coarse space
  on (`assignments/comparison_batch.py::run_compare_unit`), so once it matches both resolve to
  the device the file names.
- `enter_stage_machine(checkout, settings) -> StageMachine(facts, placement)` takes the checked
  vars, then applies `machine.threads` through
  `platform/process_threads.py::apply_threads`: torch's pool and every BLAS/OpenMP pool
  (`threadpoolctl`) are capped at the count and the process pinned to that many CPUs; fewer
  allowed CPUs than threads is `InsufficientCpusError(threads, available)`.
  `StageMachine.describe()` is the stage's log line.

## Code deps (`code_closure.py`)

A stage reruns when code it imports changes, and only then. Source directories as deps would
collapse every closure to `src/neuralls`, so a stage's code dep is its file-level import closure.

- `read_source_tree(package_dir)` reads every `.py` file (UTF-8) into a `SourceTree`
  (`package`, `modules: ModuleName -> SourceModule(kind, text)`); `<dir>/__init__.py` is package
  `<dir>` (`ModuleKind.PACKAGE`), anything else a `ModuleKind.MODULE`.
- `code_closure(tree, entries)` walks each module's syntax tree with `ast`, importing nothing.
  A module's dependencies are the modules of the package its runtime imports name and the
  packages above it, whose `__init__` runs on its import:
  - absolute and relative imports, resolved from the importer's package (a package's own name,
    a plain module's parent);
  - `from x import y` names `x`, and `x.y` when the tree has that module;
  - function-local imports count; the body of `if TYPE_CHECKING:` (or `typing.TYPE_CHECKING`)
    does not, since it never runs; its `else` does.
- Each module is identified by the `sha256` of its `ast.dump` with module, class and function
  docstrings removed, so a comment, formatting or docstring edit changes no digest. The dump
  format follows the Python version, so a Python upgrade changes every digest.
- Result: `CodeClosure(modules: tuple[ModuleDigest(module, digest), ...])`, sorted by module.
  `code_closure_document(closure)` is the `pipeline/code/<kind>.toml` mapping
  `{modules: {module: digest}}`.
- Errors: `UnknownEntryModuleError(module)`; `UnresolvedImportError(importer, target)` for an
  import of a package module the tree lacks (raised, not skipped: a misread import would drop a
  dependency); `RelativeImportBeyondPackageError(importer, level)`.

## Runtime versions (`runtime_versions.py`)

- `runtime_versions(lock_text)` reads `uv.lock` with `tomllib` and pins each `RuntimePackage`
  (torch, torchalg, dlkit, lightning, optuna, numpy, scipy, h5py, polars, pyarrow: lightning
  runs dlkit's training loop and optuna its search trials, so both shape a trained model); other packages (dev tools) are
  not recorded, so their bumps rerun nothing. A registry package is a `ReleasePin(version)`; a
  git package is a `GitPin(commit)`, the commit after `#` in its locked source, since its version
  string is the same on every commit (dlkit, sourced from its git `develop` branch in
  `pyproject.toml`).
- Result: `RuntimeVersions(packages: tuple[PackagePin(package, pin), ...])` in enum order;
  `runtime_versions_document(versions)` is the `pipeline/runtime-versions.toml` mapping, one
  table per package, `{version = ...}` or `{commit = ...}`.
- Errors: `MissingLockedPackageError(package)`; `AmbiguousLockedPackageError(package,
  versions)` when a resolution fork locks it more than once; `UnsupportedPackageSourceError(
  package, source)` for a path, editable or commit-less git source, which does not identify the
  code.
- `read_runtime_versions(lock_path)` reads the lock (UTF-8).
- `parse_runtime_versions_document(text)` reads the rendered file back
  (`InvalidRuntimeVersionsError(detail)`); `require_installed(versions, installed)` raises
  `RuntimeVersionDriftError(package, locked, installed)` for the first pin the interpreter does
  not match, `installed` an `InstalledPin` (a pin, or `NotInstalled`). A stage run by an
  environment not synced to the lock would otherwise write outs DVC records under the locked
  versions.

## Running the pipeline (run cache, retiming a case, `dvc gc`)

- Every non-forced `dvc repro` on the compute machine passes `--no-run-cache`. A compare stage's
  `results/` out is cached, so DVC's run cache is active for it and would restore an earlier
  run's result directory whenever the deps match one, for example after a config is reverted;
  a report would then join a months-old timing with fresh ones. `-f` already skips the run
  cache. Each result's `environment.toml` records `measured_at`, so a restored one shows.
- Retiming a case (`domain/solver/measurement-protocol.md`) is four plain `dvc` commands, run
  by hand: bring the dataset, family and train stages its report depends on up to date, check
  that `dvc status` lists none of them, time every compare stage with `-f -s`, then report.
  Without the first step, `-s` would time a stale `dataset.h5`. No command chains them.
- Before any `repro` the compute machine runs `neuralls pipeline render --check` and stops
  if it fails: a stale `pipeline/code/*.toml` would leave changed code unrerun.
- The run branch commits `dvc.lock` after every repro, and the compute machine's DVC store
  holds the only copy of every past result and report. `dvc gc` is only ever run with
  `--all-commits`, which keeps every out any commit's lock names. `dvc gc -w` keeps only the
  workspace's outs and deletes every earlier lock commit's results.
- The desktop publishes every lock commit the run branch gained since the last one it
  published, oldest first, each from its own checkout, so each MLflow session carries the lock
  commit that recorded it; publishing is idempotent by report digest.
