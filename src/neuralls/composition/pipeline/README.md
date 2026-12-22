# composition/pipeline

Assembly of the DVC pipeline: what each stage reads, the code and package versions it depends
on, the rendered stage graph and its files, and the command every stage runs. Each module is a
pure core over in-memory values plus one thin shell.

## Workspace layout (`layout.py`)

`neuralls pipeline render` owns `dvc.yaml`, `pipeline/runtime-versions.toml` and every file under
`pipeline/units` and `pipeline/code`; `dvc.yaml` reads each machine's data roots from the
git-ignored `pipeline/machine.yaml` (`vars`). `UnitKind` (`family`, `dataset`, `compare`) is the
closed set of stage kinds: a unit is `pipeline/units/<kind>/<name>.toml` (`unit_path`) and a kind's
code dep `pipeline/code/<kind>.toml` (`code_path`). `unit_kind_of(path)` reads the kind from the
directory below `pipeline/units`; any other path is `UnitPathError(path, reason:
UnitPathRejection)` (`NOT_UNDER_UNITS`, `UNKNOWN_KIND`). A compare unit is
`pipeline/units/compare/<case>/<config>/<method>.toml`, the place `compare_stage.py::CompareTarget`
names; `CompareTarget.of_unit` reads case, config and method back from it (else
`NOT_A_COMPARE_UNIT`), so the stage finds its result directory, `results/<case>/<config>/<method>`
(`CompareTarget.result`), from where its unit lies. Every family writes its members to `family_out(name)`,
`${roots.raw}/families/<name>` under `FAMILIES_DIR`, so the render can tell a source whose family
config is missing from a hand-placed raw file.

## Render (`render.py`)

`render_pipeline(cases, families, sources, runtime, launcher, roots) -> RenderedPipeline` is pure.
Its inputs are configs the shell loaded with sentinel roots (`SymbolicRoots`): `LoadedFamily(path,
config)`, named by its file's stem, and `LoadedCase(path, datasets, compare)`, the dataset config
of each `[[datasets]]` entry, sweep members included, and one `LoadedCompareUnit(unit, inputs)` per
compare method: the case narrowed to the method (`assignments/compare_units.py::compare_units`) and
what its stage reads (`compare_inputs`, below). The result holds the `PipelineGraph`, each unit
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
  it could read another stage's files with no link DVC knows of. Outs: `dataset.h5`, `split.json` and
  `manifest.json` in `<[output] data_dir, else ${roots.processed}>/<id>/`, uncached, and the
  cached `timings/datasets/<id>.toml`.
- `compare-<case>-<config>-<method>`: one stage per compare unit, `<case>` the case config's
  directory and `<config>` its stem. Deps: its unit, then every input from `compare_inputs`: the
  dataset configs, sweep specs and job configs the unit names, `dataset.h5`, `split.json` and
  `manifest.json` of each matrix dataset and each fit dataset, the vector files of `raw_lhs` and
  `raw_rhs` RHS sources, and `timings/datasets/<id>.toml` of each fit dataset, whose generation
  time the fit's offline cost charges a share of; then `pipeline/code/compare.toml`,
  `pipeline/runtime-versions.toml` and the params dep `pipeline/machine.yaml: machine`, so a unit
  timed on another machine or with another thread count reruns. Out: the cached
  `results/<case>/<config>/<method>`. The unit document is `case_unit_document` of the narrowed
  case, notation and report settings at their defaults, so restyling a report reruns no compare.
  The shell refuses a method that loads a trained checkpoint (`rules.py::CheckpointMethodError`)
  and two methods of one name (`DuplicateMethodNameError`); a case that plans no system has no
  compare stage.
- Runtime versions are a dep of every stage: a numerics library upgrade can change the bytes a
  stage generates, and a rerun that writes the same bytes changes no out hash, so nothing
  downstream reruns.
- Order: families, then datasets, then compare stages, each sorted by name, so the case order
  changes no file. Two
  stages sanitized to one name are `DuplicateStageNameError`.
- Commands: `launcher + ("stage", <unit path>)`. Production uses `PRODUCTION_LAUNCHER`
  (`("neuralls",)`), the console script, which is the same on every machine; a path to the
  interpreter would differ per machine and need quoting.
- Code deps: each kind's closure starts from the module its runner lives in
  (`family_stage.py`, `dataset_stage.py`, `compare_stage.py`) and from `stage_start.py`, which every stage runs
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
  compare unit and resolves its inputs with the sentinel settings) and
  `configs/families/**/*.toml` with sentinel roots, reads `src/neuralls` and `uv.lock`, and writes (`write_rendered_checkout`) or
  checks (`check_rendered_checkout`).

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

`compare_inputs.py::compare_inputs(unit, config_dir, settings) -> CompareInputs(configs,
dataset_files, raw_vectors, timings)` is the one resolver of what a compare stage reads besides its
unit, each path once: the render declares it and the stage checks it before running
(`require_compare_inputs`, `MissingCompareInputsError(missing)`). A fit dataset is the
`InlineFit.fit_dataset` of each method the unit solves with, declared or generated from a POD
recipe assignment; `timings` are those datasets' ids.

## Stage runners (`stage_runner.py`, `stage_start.py`, `family_stage.py`, `dataset_stage.py`, `compare_stage.py`)

`run_unit(unit, settings) -> StageRun(machine, written)` runs one unit in this process: it reads
the unit's kind from its path relative to its checkout, runs `start_stage` and dispatches
exhaustively on `UnitKind`. `start_stage(checkout, settings)` holds no dispatch: it checks the
installed runtime packages against `pipeline/runtime-versions.toml` (`require_installed` with
`installed_pin`, which reads `platform/installed_packages.py`: a release pin's installed version,
a git pin's commit from `direct_url.json`), then enters the machine (below). `run_family_unit` loads the unit as a family config and writes its members
(`generate-family`'s core); `run_dataset_unit` builds the dataset through
`process_data_from_config` (`generate-single`'s core), keeping its timing in the checkout
holding the unit. `run_compare_unit_file` loads the unit as a case, checks its inputs and runs its
one method through `assignments/comparison_batch.py::run_compare_unit` (`neuralls compare`'s core)
into `results/<case>/<config>/<method>` of the checkout holding the unit; the method's own failure
is its `[failed]` outcome and the stage exits 0.

The family and dataset runners overwrite their outs in place and never delete or rename a previous run's file:
outs on a data root are `persist: true`, and a share refuses to delete or rename a file a past
run opened. A family whose output directory holds a file no member writes fails with
`StaleFamilyMembersError(output_dir, stale)` (`composition/generation/family_generation.py`).

## Machine (`machine.py`)

`dvc.yaml` resolves every data path through `pipeline/machine.yaml`, while a stage writes
through the profile's roots; if they differed, DVC would hash one directory while the stage
wrote another.

- `profile_roots(settings)` spells the three roots as the file does, each a
  `domain/pipeline/machine.py::RootSpelling` (`Path.as_posix()`: forward slashes, a UNC share
  `//host/share/...`); an unset one is `UnsetRootError(variable)`.
- `write_machine(checkout, settings, threads)` (`neuralls pipeline machine`) writes the roots
  and `platform/tracking/runtime_environment.py::collect_machine_facts` on `resolve_device()`;
  `threads` None takes `torch.get_num_threads()`. A fact the platform cannot read is
  `UnreportedMachineFactError(fact)`, never an "unknown" value: every timing is keyed on it.
- `require_matching_roots(settings, machine_vars)` raises `MachineRootsMismatchError(mismatches)`
  listing each `RootMismatch(root, profile, machine)`.
- `enter_stage_machine(checkout, settings) -> StageMachine(facts, placement)` reads the file
  (`platform/config/machine_vars.py`), checks the roots, then applies `machine.threads` through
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
  (torch, torchalg, dlkit, numpy, scipy, h5py, polars, pyarrow); other packages (dev tools) are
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
