# domain/pipeline

Pure DVC pipeline graph: the stages `neuralls pipeline render` writes to `dvc.yaml`, and the
document itself as plain data. No I/O, clock or environment; it depends only on `neuralls.shared`
(`tach.toml`). Composition builds the stages (one builder function per stage kind) and writes the
YAML.

## Types

- `paths.py`
  - `DataRoot` (`raw`, `processed`, `output`, `archive`): a machine data root, the key under
    `roots` in the git-ignored vars file each machine writes; `archive` is the write-once
    checkpoint archive training keeps every model in.
  - `RootedPath(root, relative)`: a path under a data root, rendered `${roots.<root>}/<relative>`
    so the committed `dvc.yaml` is the same on every machine.
  - `RepoPath(path)`: a path inside the checkout, relative to its root.
  - Both reject an absolute, empty, `..`-carrying or backslashed path with
    `PipelinePathError(path, reason: PathRejection)`.
- `stage.py`
  - `StageName(value)`: `[a-z0-9-]+` (DVC reserves `@` for `foreach` and rejects `/`);
    `StageName.sanitize(text)` lowercases and turns every run of other characters into one
    hyphen, trimmed (`dataset/cg10_ANI-64k` gives `dataset-cg10-ani-64k`). `StageNameError(text)`.
    `forced_rerun()` is `dvc repro -f -s <name>`, the command errors about outdated outs give:
    DVC may call the stage that wrote them up to date.
  - `Dep = PathDep(RepoPath | RootedPath) | ParamsDep(file: RepoPath, keys)`; a params dep names
    at least one key (`ParamsDepError(file)`), since DVC reads a keyless entry as the whole file.
  - `Out = CachedOut(RepoPath) | UncachedOut(RootedPath)`. Data on the share is never cached
    (too large) and never deleted before a rerun (deleting a file a past run opened fails on the
    share), so its stage overwrites it in place.
  - `Stage(name, cmd, deps, outs)`: one type for every stage kind. It rejects an empty command
    (`EmptyCommandError`), an unsafe token (`UnsafeCommandTokenError(stage, token)`) and a path
    named twice among deps and outs, or a params file named twice
    (`DuplicateStagePathError(stage, path)`).
  - `PipelineGraph(stages)`: stages in render order; two with one name raise
    `DuplicateStageNameError(name)`.
- `dvc_document.py`: `to_dvc_document(graph, vars_files)`, the `dvc.yaml` mapping.
- `revision.py`: `checkout_revision_of(head, porcelain)`, the revision a result records, a
  `shared/runtime_environment.py::CheckoutRevision`: `DirtyRevision(head)` only when a
  `git status --porcelain` line (either side of a rename, quoted or not) names a path under
  `CODE_PATHS` (`src`, `configs`, `pipeline`, `dvc.yaml`, `pyproject.toml`, `uv.lock`), else
  `CleanRevision(head)`. The run branch's `dvc.lock` and stage outs (`results/`, `reports/`,
  `timings/`, `fits/`) change with every run and never mark a result dirty.
  `lock_commit_of(head, tracked, lock_status)` is the `LockCommit` a publish tags: `LockAt(head)`
  when git tracks `dvc.lock` and the working one is the commit's, `LockModified()` when it
  differs (changed, staged or deleted), `NoTrackedLock()` when git tracks none.
- `lock.py`: what a `dvc.lock` records. `LockedFile(path, md5)` is a dep or out as the lock
  spells it, `LockedStage(deps, outs)` one stage's entry, `DvcLock(stages)` the entries by
  `StageName`; `restricted_to(names)` keeps the entries of `names` it records. `NoLockFile()` is
  a checkout without one; `CheckoutLock` is either. A publish logs its case's entries.
- `machine.py`: the git-ignored `pipeline/machine.yaml`.
  - `RootSpelling(text)`: one root as `dvc.yaml` reads it, non-empty and forward slashes only
    (`InvalidRootSpellingError(text)`); `RootSpelling.of(path)` is `path.as_posix()`.
  - `MachineRoots(raw, processed, output, archive)`: one `RootSpelling` per `DataRoot`;
    `spelling(root)`.
  - `MachineFacts(host, cpu_model, cpu_logical_count, threads, device)`: what a timing depends
    on besides code and library versions (those are the code and runtime-version deps). Every
    fact is reported: a collector that cannot read one raises
    `UnreportedMachineFactError(fact: MachineFact)`; `threads` below one is
    `InvalidThreadCountError(threads)`.
  - `MachineVars(roots, machine)`; `machine_document(vars)` is the YAML mapping, `roots` keyed by
    `DataRoot` value and `machine` (the key a timed stage's params dep names).
  - `root_mismatches(profile, machine)`: each `RootMismatch(root, profile, machine)`, in
    `DataRoot` order.

## Rendering rules

- `vars`: the vars files in the given order; omitted when there are none.
- `stages`: graph order; per stage the keys `cmd`, `deps`, `params`, `outs`, an empty one
  omitted. Deps and outs keep the order the builder gives, so one set of inputs always renders
  one file and the builder groups them (unit, configs, data, code).
- `cmd`: the tokens joined with single spaces, never quoted. Each token must match
  `[A-Za-z0-9_./-]+`, the characters both POSIX sh and Windows cmd pass through unchanged;
  quoting rules differ between the two shells, so a token needing them is rejected, not quoted.
  A launcher is therefore a bare command name or a forward-slash path without spaces.
- `deps`: path deps as their rendered paths.
- `params`: one `{file: [keys]}` entry per params dep.
- `outs`: a cached out as its path; an uncached out as `{path: {cache: false, persist: true}}`.
