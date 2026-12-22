# composition/pipeline

Assembly of the DVC pipeline: what each stage reads and the code and package versions it
depends on. Each module is a pure core over in-memory values plus one thin reader.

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
