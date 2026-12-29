# composition/pipeline

Assembly of the DVC pipeline: the operations and the stages each plans, the code and package
versions a stage depends on, the rendered `dvc.yaml` files, and the command every stage runs.

## Workspace layout (`layout.py`, `platform/config/pipeline_files.py`)

`neuralls pipeline render` owns `pipeline/runtime-versions.toml` and every file under
`pipeline/code`, `pipeline/data` and `pipeline/experiments`:

```
pipeline/
  data/dvc.yaml                              family-*, dataset-* stages, shared by every experiment
  data/units/<operation>/<name>.toml
  experiments/<case>/<config>/dvc.yaml       train-*, compare-*, report and scaling-* stages of one experiment
  experiments/<case>/<config>/units/<operation>/<subject>.toml, units/report.toml
  code/<operation>.toml                      the operation's code dep
  runtime-versions.toml, machine.yaml        shared by every file; machine.yaml is git-ignored
```

DVC writes one `dvc.lock` beside each `dvc.yaml`. Every stage has `wdir` at the checkout root, so
its command, deps and outs are the same paths whichever file declares it, and DVC links stages of
different files by them: `dvc repro pipeline/experiments/<case>/<config>/dvc.yaml` runs the data
stages it needs. A stage name is unique only in its file, so code that names a stage names it with
its file (`domain/pipeline/stage.py::StageAddress`, `pipeline_files.py::subject_address`).

A unit file states what runs it (`platform/config/unit_file.py`): `operation`, then `experiment`
(`<case>/<config>`) for a stage of an experiment, then `subject` for one of several stages of its
operation (the assignment, the method, the analysis). The config follows. Its place carries no meaning a stage
reads. A subject is one path segment (`domain/pipeline/operation.py::subject_segment`): past
`SUBJECT_LIMIT` characters it is shortened and ends in a hash of the whole name, which the unit
keeps.

Every family writes its members to `family_out(name)`, `${roots.raw}/families/<name>` under
`FAMILIES_DIR`, so the render can tell a source whose family config is missing from a hand-placed
raw file.

## Operations (`operations/`)

An operation is a kind of stage: `DataOperation(name, work, machine, plans)`, whose stages every experiment
shares, or `ExperimentOperation(name, work, machine, plans)`, whose stages belong to one
(`operations/contract.py`). `plans` turns the loaded configs into `StagePlan(name, unit, document,
inputs, outs)`; `work` is the function a stage calls with its unit file, in
`composition/work/<operation>.py`, which owns everything from reading the unit onwards. The code dep
of the operation's stages is the import closure of `work`'s module (`code_entries`). `machine` says
whether its stages are timed: `MachineUse.TIMED` adds the machine facts to their deps and
`platform/process_threads.py` to their code dep, since `neuralls stage` caps the pools and picks the
CPUs before the work and a time is comparable only under one placement. An operation module, this
package and `stage_start.py` are in no closure, so an edit to them reruns nothing; a work module
must therefore import nothing from `composition.pipeline`.

`operations/registry.py` lists the operations (`DATA_OPERATIONS`, `EXPERIMENT_OPERATIONS`, `KINDS`
by name); only the render and `stage_runner.py` import it. `operations/__init__.py` stays empty.
To add an operation, write its work module and its operation module, list it in the registry and
give the toy pipeline of `tests/integration/test_stage_reads.py` a stage of it.

`operations/scaling.py` plans one `scaling-<id>` stage per `[[analyses]]` entry of a case
(`scaling_plan`), with the unit `units/scaling/<id>.toml` (the case file narrowed by
`analysis_units.narrow_to_analysis`) and the one out `reports/<case>/<config>/scaling/<id>`. Its deps besides
the unit are `methods.toml` and `systems.parquet` of each point's report
(`composition/assignments/scaling_inputs.py::scaling_inputs`, the resolver the stage itself
reads through), two files inside the directory out of a report stage of another `dvc.yaml`:
DVC runs those reports first and reruns the analysis only when one of the two files changes,
not when a figure of the report does. A point must name an experiment that has a report
(`LoadedCheckout.reported`, the cases that plan systems), else
`UnknownExperimentRefError(key, analysis, experiment, reported)` at render. The operation is
`MachineUse.FREE`: it times nothing, so another machine's facts do not rerun it.

A stage reads only its deps: a file its work opens and `plans` does not declare is a change DVC
never sees. `tests/integration/test_stage_reads.py` runs a stage of every operation under a log of
the files it opens and fails on any other. What a child process reads (`git`, for the revision a
result records) is outside that log.

## Render (`render.py`)

`render_pipeline(cases, checkout, sources, runtime, launcher) -> RenderedPipeline` renders configs
loaded with sentinel roots (`SymbolicRoots`, `loaded.py`). `LoadedCheckout(roots, families,
datasets, jobs)` holds what experiments share: each `LoadedFamily(path, config)`, one dataset config
per id and one `LoadedJob(id, document)` per id; two different configs under one id are
`ConflictingDatasetConfigError` or `ConflictingJobConfigError`. `LoadedCase(path, file, datasets,
jobs, configs)` holds a whole case file (a `CaseFile`; `config` is its case, `file.analyses` what
`operations/scaling.py` plans from), the dataset config of each `[[datasets]]` entry, sweep members
included, each job with its dlkit profiles merged in (`platform/config/job_unit.py::read_merged_job`)
and the repository configs all of these were read from, the shared sets included, which only the
orphan check reads.

Each job is written once, as `pipeline/data/units/job/<id>.toml`: no stage's unit, so it has no
header and dlkit loads it as it lies. Train, compare and report units name their datasets and jobs
by these data-level units (`unit_writer.py::cited_units`, also their deps), never by a file under
`configs/`: a comment, a key order or an unnamed sweep value there changes no rendered file and
reruns nothing.
 Each operation plans its stages; `render_stage`
adds what every stage shares (command, unit, code, runtime versions, machine params of a timed
stage). The result holds one `PipelineFile(path, graph)` per `dvc.yaml`, each unit document, each
code document and the runtime-versions document. A case with no stage gets no file; two cases with
one `<case>/<config>` are `DuplicateExperimentError`.

- Path limit (`domain/pipeline/path_budget.py`): an out whose longest path, with the longest
  checkout prefix and the suffix of DVC's temporary copy, reaches Windows' 260 characters is
  `PathBudgetError(stage, out, length)`. An operation gives the longest file it always writes in a
  directory out (`PlannedOut.longest_file`). A report's figures lie deeper than the file it gives,
  in directories named by dataset, recipe and system, so the check does not bound them.
- Paths: `pipeline_path(path, roots, stage)` (`stage_paths.py`) is the one mapping. A path under a sentinel is a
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
  sweep of a case over it must select at most that many: else (`family_slices.py`)
  `FamilySliceError(reason, dataset, held_out=, declared=)`, `reason`
  `samples_not_held_out_count` or `first_n_above_held_out_count`. Outs: `dataset.h5`, `split.json`, `members.json` and
  `manifest.json` in `<[output] data_dir, else ${roots.processed}>/<id>/`, uncached, and the
  cached `timings/datasets/<id>.toml`.
- `train-<assignment>`: one stage per assignment dlkit trains (`assignments/train_units.py::train_units`). Deps: its unit, then every
  unit it cites (its dataset's and its job's), then every input from `train_inputs`: `dataset.h5`, `split.json` and `manifest.json` of the assignment's
  dataset (a dataset stage's outs, so DVC trains after generating); then
  `pipeline/code/train.toml`, `pipeline/runtime-versions.toml` and the params dep
  `pipeline/machine.yaml: machine`, since the fit record keeps the training's wall time. Outs: the
  checkpoint, uncached and persisted (heavy, it never leaves the machine that trained it), and
  the cached fit record, which DVC pushes. Training also keeps a write-once copy of the
  checkpoint, `<md5>.ckpt` in the archive root, which is no out: the record names it by the md5
  it carries, so compare loads that copy, and a result computed from an older model still finds that model after a retrain. The unit document is `train_unit_document` of the
  narrowed case: only the assignment, its job (path and
  `architecture`), its dataset source and the case's notation, which the run names render; the
  systems and the compare and report settings are not written, so retuning a solve or restyling a report never retrains. Render and every
  stage refuse to run with a dlkit job patch variable (`DLKIT_<SECTION>__<key>`) set (`DlkitOverridesError`), since dlkit
  would merge it into every job: render in `checkout_render.py`, every stage once in
  `stage_start.py::start_stage`.
- `compare-<method>`: one stage per compare method (`assignments/compare_units.py::compare_units`). Deps: its unit, the dataset and job
  units it cites, then every input from `compare_inputs`: `dataset.h5`, `split.json` and
  `manifest.json` of each matrix dataset and each fit dataset, `members.json` of each fit or training dataset
  and each other dataset the method is evaluated on (`comparison/member_separation.py::member_dataset_dirs`; none
  for a method fitted on nothing or only on the dataset it is evaluated on), `split.json` and `manifest.json`
  of each dataset a loaded model was trained on (its fit record must match that split and
  the data digest of that manifest, which also presents the method), each such model's checkpoint and fit record (a train stage's outs,
  so DVC compares after training), and the vector files of `raw_lhs` and `raw_rhs` RHS sources; then `pipeline/code/compare.toml`,
  `pipeline/runtime-versions.toml` and the params dep `pipeline/machine.yaml: machine`, so a unit
  timed on another machine or with another thread count reruns. Out: the cached
  `results/<case>/<config>/compare/<method>`. The unit document is `compare_unit_document` of the narrowed
  case, without the notation and the report settings, so restyling a report reruns no compare.
  Two methods of one name are refused (`DuplicateMethodNameError`). A case that plans no system only trains: it has no
  compare and no report stage, and a compare unit without a comparison is `NoComparisonsError`
  when it is parsed (`platform/config/loaders/case.py::parse_compare_unit`). A report unit names no
  system: the report reads the planned ones from the results.
- `report`: one stage per experiment with a comparison. Deps: its unit, the
  dataset and job units it cites, then every input from `report_inputs`: every method's result directory
  (each a compare stage's out, so DVC runs the report after them), `dataset.h5` and `split.json`
  of each of the unit's datasets and each fit dataset, whose pinned splits `splits.toml` records,
  the fit record of each trained model a method loads, `manifest.json` of each training dataset,
  `members.json` of each fit or training dataset and of every other dataset of the unit (which of them a method
  was evaluated on is in its result, so the report declares all and reads those),
  and `timings/datasets/<id>.toml` of each fit and training dataset, whose generation time the
  method's offline cost charges a share of (a fit dataset in no case's datasets has no stage writing its timing:
  `FitDatasetNotRenderedError(stage, path)`); then `pipeline/code/report.toml` and
  `pipeline/runtime-versions.toml`. It times nothing, so it reads no machine params: a result,
  dataset, timing, unit or code change reruns it, a new generation timing reruns it and no
  compare. Out: the cached `reports/<case>/<config>`. The unit document is `report_unit_document`
  of `report_unit(case)`: every method entry and assignment with its job and dataset, the
  datasets the systems are drawn from, the report settings and the notation, with the systems
  and the other compare settings at their defaults. Two methods the configs show the
  report would draw under one label, such as two networks of one architecture trained on one
  dataset, are `IndistinctExperimentMethodsError(key, methods)` (`distinct_methods.py`), before
  any compare runs. A label states the rows its method was fitted on, which the configs do not
  tell, so the render compares only methods that read one dataset in one way: fitted inside the
  comparison (the train fold) or loaded from trained models (the train and validation folds). Any
  other two methods whose labels turn out alike, such as a `pod` and a `neural_pod` of one rank on
  a dataset without validation rows, are refused by the report.
- Runtime versions are a dep of every stage: a numerics library upgrade can change the bytes a
  stage generates, and a rerun that writes the same bytes changes no out hash, so nothing
  downstream reruns.
- Order: the operations in registry order, each one's stages sorted by name, so the case order
  changes no file. Two stages of one file sanitized to one name are `DuplicateStageNameError`.
- Commands: `launcher + ("stage", <unit path>)`. Production uses `PRODUCTION_LAUNCHER`
  (`("neuralls",)`), the console script, which is the same on every machine; a path to the
  interpreter would differ per machine and need quoting.
- Code deps: `code_closure(sources, code_entries(operation))`, read off the functions, so
  renaming a module cannot leave a stale entry.

## Workspace (`workspace.py`, `checkout_render.py`)

- `pipeline_files(rendered)` is the text of every file: each `dvc.yaml` through PyYAML
  (`safe_dump`, keys in render order, block style, no line folding), the rest through `tomli_w`,
  each headed by a "rendered" comment.
- `PipelineWorkspace` is the port (`read`, `write`, `delete`, `files_under`); the filesystem
  adapter is `platform/storage/pipeline_workspace.py::FsPipelineWorkspace`.
  `check_workspace(rendered, workspace)` returns a `WorkspaceDiff(changed, added, stale)` and
  writes nothing; `write_workspace` writes the changed and added files and deletes the stale
  ones: any file under `pipeline/code`, `pipeline/data` or `pipeline/experiments` the render no
  longer produces, such as the files of a deleted case, but the `dvc.lock` beside a rendered
  `dvc.yaml`, which is DVC's.
- `checkout_render.py` is the shell: it finds the checkout holding the working directory
  (`find_checkout_root`), loads `configs/cases/**/*.toml` (`load_case`) and
  `configs/families/**/*.toml` with sentinel roots, reads `src/neuralls` and `uv.lock`, and writes (`write_rendered_checkout`) or
  checks (`check_rendered_checkout`). Before rendering it refuses every `*.toml` under
  `configs/datasets`, `configs/jobs`, `configs/method_sets`, `configs/profiles` and `configs/rhs` that no case's `configs` names
  (`render.py::require_no_orphan_configs`, `OrphanConfigError(paths)`): no stage reads such a
  file, so an edit to it would change nothing that runs.

## Inputs

`composition/generation/dataset_inputs.py::dataset_inputs(config) -> DatasetInputs` is the one resolver of what a dataset stage reads
besides its unit; the render declares its `sources` as deps and generation takes every path from
it (`DataGenerationContext.inputs`), so the two cannot drift. Each source is a
`domain/generation/sample_ids.py::SourcePath` (`GlobPath`, declared as its literal root, or
`FilePath`): the matrices, parameter files, solution bindings and RHS stream of `[source]`, each
archive strategy's files (its own glob, else the generation-level or `[source]` fallback), and
`strategy_files`, the `StrategyFiles(solutions, rhs)` each synthetic strategy's own options name,
read through the typed `StrategyFileOptions`. `with_declared_files(name, spec)` is what a synthetic
strategy runs with: its file options replaced by these. No `[source] matrix_path` is
`MissingMatrixSourceError(dataset_id)`. A family stage reads nothing besides its unit.

`assignments/compare_inputs.py::compare_inputs(unit, config_dir, settings, models) -> CompareInputs(configs,
dataset_dirs, training_dataset_dirs, trained_models, raw_vectors)` is the one resolver of what a compare stage reads besides its
unit, each path once: the render declares it and `run_compare_unit` checks it before running
(`require_compare_inputs`, `MissingCompareInputsError(missing, key)`), then checks every trained model
the method loads with `comparison/trained_methods.py::require_current_models`: its fit record of
the dataset, its data and its split as they are now, its checkpoint's md5 the one the record names
(`StaleFitRecordError`: `OTHER_DATA` when the dataset was generated again with other data,
`OTHER_CHECKPOINT` when another training replaced the file). Both checks
come before the result directory is emptied, so the stage never
runs a model its record does not describe. `dataset_dirs` are the matrix and fit datasets, each
read whole (`DATASET_FILES_READ`) and held while the method runs (`hold_datasets`). A fit dataset is the
`InlineFit.fit_dataset` of each method the unit solves with, declared or generated from a POD
recipe assignment (`fit_dataset_dirs`, from `compare_units.py::case_method_specs`). A method that
loads trained models adds each model's checkpoint and fit record (`trained_models`, from the
`TrainedModels` of the case config: `assignments/case_models.py::case_trained_models`) and the
`TRAINING_DATASET_FILES_READ` (`split.json`, `manifest.json`) of each dataset a model was trained
on. `member_dataset_dirs` are the datasets whose `members.json` the fit-and-evaluation check reads.

`assignments/report_inputs.py::report_inputs(unit, config_dir, settings, *, checkout, target) ->
ReportInputs(methods, dataset_dirs, fit_timings, fit_records, member_dataset_dirs)` is the one resolver of what a report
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

## Stage runner (`stage_runner.py`, `stage_start.py`)

`run_unit(unit, settings) -> StageRun(machine, written)` runs one unit in this process: it reads
the unit's operation, looks it up in `KINDS`, runs `start_stage` and calls the operation's work. A
file with no `operation` is `InvalidUnitError(path, reason)`, an unknown one
`UnknownOperationError(path, operation)`. `start_stage(checkout, settings)` checks the
installed runtime packages against `pipeline/runtime-versions.toml` (`require_installed` with
`installed_pin`, which reads `platform/installed_packages.py`: a release pin's installed version,
a git pin's commit from `direct_url.json`), then enters the machine (below). The work of each operation:

- `family`: write the family's members (`generation/family_generation.py::generate_family`).
- `dataset`: build the dataset through `generation/process_data.py::generate_dataset`,
  its timing kept in the checkout holding the unit.
- `train`: train the assignment through `assignments/training_batch.py::train_unit`
  into its checkpoint and fit record. A failed training raises
  `TrainingFailedError(assignment, error)`, so the stage exits non-zero and DVC records nothing.
- `compare`: run the one method through `assignments/compare_method.py::run_compare_unit`
  into its result directory
  (`platform/reporting/result_envelope.py::result_location`). The method's own failure is its
  `[failed]` outcome and the stage exits 0.
- `report`: write the report through `assignments/comparison_report.py::run_report_unit`
  into `reports/<case>/<config>`.

The family, dataset and train stages overwrite their outs on a data root in place and never delete or rename a previous run's file:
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
  on (`assignments/compare_method.py::run_compare_unit`), so once it matches both resolve to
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

## Stale outs (`rerun.py`)

`rerun_command(stage)` is the command that replaces the out a `StaleOutputError`
(`composition/stale_output.py`) names, `dvc repro -f -s <file>:<name>`. The CLI adds it to the
error's message (`cli/error_messages.py::error_text`): the work that raises the error knows its stage
as `ExperimentStage(key, operation, subject)` only, so `platform/config/pipeline_files.py` and
`domain/pipeline/stage.py` are in no closure and an edit to the layout reruns no compare.
`run_command(key)` is `neuralls run <case>/<config>`, the command that brings an experiment up
to date, its report included; `error_text` adds it under a `MissingPointReportError`, a scaling
point whose report is not written.

## Running the pipeline (run cache, retiming a case, `dvc gc`)

- `neuralls run <address>` (`pipeline_run.py::repro`) raises `StalePipelineError(diff)` unless the
  checkout holds what its configs render, since DVC reads only the rendered files and a stale
  `pipeline/code/*.toml` would leave changed code unrerun. It then starts `dvc repro` as a child
  process (`platform/dvc_command.py::run_dvc`) and returns its exit code. A Ctrl-C reaches DVC and
  its stage from the terminal; `neuralls run` waits until they have stopped. `run_targets.py` maps the
  address to one `RunTarget(address, file, pattern, stages)` per `dvc.yaml`
  (`platform/storage/dvc_files.py::read_dvc_files`), or raises `UnknownAddressError(address, known)`
  or `NoMatchingStageError(address, pattern, stages)`. DVC gets the globs (`--glob
  <file>:<pattern>`), not the names they match: a Windows command line holds 32767 characters. It
  holds no staleness rule, no force policy and no stage order; those are DVC's.
- `neuralls run` always passes `--no-run-cache`, and so must a bare `dvc repro`. A compare stage's
  `results/` out is cached, so DVC's run cache is active for it and would restore an earlier
  run's result directory whenever the deps match one, for example after a config is reverted;
  a report would then join a months-old timing with fresh ones. `-f` already skips the run
  cache. Each result's `environment.toml` records `measured_at`, so a restored one shows.
- Retiming a case (`domain/solver/measurement-protocol.md`) is three `neuralls run` commands, run
  by hand: bring the case up to date, time every compare stage with `-f -s`, then report. Without
  the first step, `-s` would time a stale `dataset.h5`. No command chains them.
- A case deleted from the configs leaves the `dvc.lock` the run branch committed for it, which
  the check calls stale: `neuralls pipeline render` there deletes it.
- The run branch commits every `pipeline/**/dvc.lock` after every repro, and the compute machine's DVC store
  holds the only copy of every past result and report. `dvc gc` is only ever run with
  `--all-commits`, which keeps every out any commit's lock names. `dvc gc -w` keeps only the
  workspace's outs and deletes every earlier lock commit's results.
- The desktop publishes every lock commit the run branch gained since the last one it
  published, oldest first, each from its own checkout, so each MLflow session carries the lock
  commit that recorded it; publishing is idempotent by report digest. A lock commit made between a
  case's retiming and its report holds a report older than its results, and one made between a method's
  removal and its report a report that lists it: publishing skips both, exit code 0, and the
  commit of the next report publishes them.
