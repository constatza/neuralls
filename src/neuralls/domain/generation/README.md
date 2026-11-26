# Generation Module

The generation package turns matrices and optional archives into processed
training datasets. Most users should interact with it through `process-data`
first and only then drop into the package internals.

## Directory-Per-Sample Raw Layouts

Some raw sources arrive as one subdirectory per sample, each holding a
constant-named file — e.g. `raw/0/K_ff.mtx`, `raw/1/K_ff.mtx`, … rather than
`raw/K_ff_0.mtx`, `raw/K_ff_1.mtx`, … `matrix_path` (and `rhs_path`/
`solution_path`/`parameters_paths`) accept this directly as a glob whose
wildcard is a whole directory segment instead of part of a filename:

```toml
[source]
matrix_path = "/data/raw/*/K_ff.mtx"   # one level
# matrix_path = "/data/raw/**/K_ff.mtx"  # any depth, recursive
```

The sample id is derived from the matched **directory's** name, not the
filename — because the filename (`K_ff.mtx`) is identical for every sample,
it cannot carry the id, so the regex that would otherwise search the
filename stem searches the directory name instead. This is automatic: it
follows from the glob's own shape (whether its last segment is a literal
constant or itself contains a wildcard), not a separate config flag.
`sample_id_regex`'s default (last run of digits) and any custom override
both apply the same way, just against the directory name.

Every raw format (`.txt`, `.npy`, `.mtx`, `.mtx.gz`, `.npz`) is supported
through this glob path, including directory-per-sample `.mtx` layouts —
not just the flat, filename-globbed `.txt`/`.npy` case.

**Pitfall:** `enumerate_by = "name"` sorts lexicographically, which does
*not* match numeric order once there are 10+ samples (`"10"` sorts before
`"2"`). For numerically named sample directories, rely on the default
`sample_id_regex` (or an explicit one) rather than `enumerate_by`.

## Handling Arbitrarily-Named Matrix Files

When a colleague provides matrices with parameter-encoded filenames (no sequential
integer ID), set `enumerate_by` in the `[source]` block of the dataset TOML:

```toml
[source]
matrix_path = "/data/matrices/E1_*_E2_*.txt"
enumerate_by = "name"   # lexicographic — deterministic across runs
```

`enumerate_by` sorts the glob results by the chosen criterion and assigns sequential
IDs 0, 1, 2, …  No renaming or modification of the source files is required.

| Value | Sort criterion | When to use |
| --- | --- | --- |
| `"name"` | Lexicographic filename | **Default choice** — fully reproducible |
| `"ctime"` | File creation timestamp; Linux records none, so it raises `ValueError` | Files arrived in a known order (Windows/macOS) |
| `"mtime"` | Last-modified timestamp | Files were last touched in a known order |

Equal timestamps break by file name, so ids are deterministic.

`enumerate_by` and `sample_id_regex` are mutually exclusive; specifying both raises
a validation error.

Config-driven generation and the public composition entrypoint
`neuralls.composition.generation.dataset_builder.build_dataset(...)` both honor
`enumerate_by` and pass it through to the glob source streams.

Each strategy in a mixture draws from its own stream: unless a strategy sets its own
`seed` override, its seed is derived from the mixture seed and the strategy name
(`helpers.derive_strategy_seed`). A shared seed would make two strategies on the same
matrix emit identical RHS vectors. Each binding (one matrix) derives its own mixture seed
from the mixture seed and its binding index (`helpers.derive_seed`), so two matrices with
equal counts never draw the same stream. The derivation is deterministic for a given mixture seed.

For multi-matrix sources, a generated strategy's count is split with the remainder
rule (`allocation.split_remainder`). Each matrix gets `count // matrix_count` samples,
and the `count % matrix_count` leftover samples go to distinct matrices chosen by a
generator seeded from the mixture seed under the label `matrix-split`. Each matrix's share is
split the same way across its bindings, with a generator seeded under `binding-split` and the
matrix index, so the two levels never reuse one stream. Nothing is dropped, so the counts always sum to the request, and no matrix
gets more than one leftover sample. Every strategy accepts any number of matrices, so a
mixture may combine archive and generated strategies. `replacement = true` is rejected
(config validation, `GenerationConfig._reject_replacement`, and `_reject_replacement_request`).

Trajectory strategies (`residuals`, `cg_errors`,
`jacobi_probes`) take a row budget. They differ in where their starting systems come from:
`residuals` is archive-backed (a `solutions_glob` or the explicit solution rows, each file used once),
while `cg_errors` and `jacobi_probes` draw random probe vectors and have no file pool,
so no glob caps their sample count. Each base system (one solve) yields
K_rows rows, where K_rows = `len(window.resolve_indices(stop + 1))`, the number of kept steps. For a
positive start this is `ceil((stop - start + 1) / step)`. It is fixed, independent of the initial guess,
and registered per strategy in `runner.py` as `rows_per_base_system`. The budget becomes
B = ceil(R / K_rows) base systems, and the same split above (or the archive map) is applied
to base systems, not rows. The overshoot O = B * K_rows - R is trimmed from one matrix
that owns a base system: the lowest-index one for generated strategies, the owner of the
last unit for archives. Trimming never removes a whole base system, so every matrix keeps
at least one row.

Archive strategies (`solution_archive`, `rhs_archive`, `scaled_solutions`, `validated_archive`)
draw from a grid of `M` matrices by `K` files and emit (matrix, file) pairs through
`allocation.archive_units`. Unit `t` goes to matrix `t % M`, file
`(matrix + t // M) % K`, so no pair repeats. A request is capped at `M*K` base systems and the
cap is returned as one `RowsCapped` notice naming the strategy and the requested and emitted rows.
`samples = -1` means all `M*K` pairs, each once.
The orchestrator writes each binding's files into `file_indices`, and the provider loads
exactly those files. A single matrix with several bindings is rejected for archive
strategies before any glob read, because every binding would draw the same files.

Each archive strategy's glob sets its pool: `solutions_glob` for `solution_archive`,
`scaled_solutions` and `validated_archive`, and `rhs_glob` for `rhs_archive`. The
per-binding `solution_path` source and an archive glob are competing pools, so a
strategy that has both is rejected with a ValueError instead of letting files repeat.

**Python API:**

```python
from neuralls.domain.generation.source_streams import GlobMatrixStream, EnumerateBy

stream = GlobMatrixStream("data/E1_*_E2_*.txt", enumerate_by=EnumerateBy.NAME)
# stream.sample_ids → (0, 1, 2, …)
```

## Holding Out Matrices From a Parametric Family

When a `[source]` glob spans a parametric matrix family (many distinct matrices,
e.g. randomized material parameters) and you need some of them excluded from
training/POD-snapshot generation — so a separate comparison dataset can evaluate
against matrices nothing has been fit on — set `include_indices` or
`exclude_indices` in `[source]` (mutually exclusive):

```toml
[source]
matrix_path = "/data/matrices/E1_*_E2_*.txt"
enumerate_by = "name"
exclude_indices = [85, 86, 87]   # or: include_indices = [85, 86, 87]
```

Both are plain lists of the ids `enumerate_by`/`sample_id_regex` assigned — no
computation needed, just decide which ids to keep or drop. The same filter is
applied uniformly to every glob-based stream opened from that `[source]` block
(`matrix_path`, `rhs_path`, `solution_path`, `parameters_paths`), so a
multi-matrix source's existing id-matching validation (`bind_sources`) keeps
holding. Referencing an id that doesn't exist in a given stream raises
immediately rather than silently doing nothing.

**A stored matrix row is not a raw family id.** A generated dataset's matrix
array is physically laid out as one block of rows per matrix binding, in
ascending raw-id order, and each row's matrix id is recorded in
`matrix_sample_index`; neither a row position nor that id equals the original
`enumerate_by` id after `include_indices`/`exclude_indices` filtering. The
comparison planner (`composition/comparison/plan.py`) addresses matrices by the
recorded id and reads them by physical row, so a case never names either.

`configs/cases/45x15randomE/default.toml` and its
`configs/datasets/{train,test}/45x15randomE/*.toml` datasets are a worked
example: train datasets `exclude_indices` a held-back subset, and
`gaussian-eval.toml` `include_indices`s the same subset with `samples` set to
its exact size (one row per matrix) and `[split] test_ratio = 1.0`, so each of
its matrices is one held-out matrix a `[[comparison_sweeps]]` entry can select.

## User Path

### Basic

Build one dataset from one config:

```bash
uv run process-data /path/to/dataset.toml \
  --case-config /path/to/case.toml
```

### Intermediate

Build every dataset declared in one case config:

```bash
uv run generate-all /path/to/case.toml
```

### Advanced

Import generation internals when you need to extend strategy behavior:

```python
from neuralls.composition.generation.dataset_builder import build_dataset
from neuralls.domain.generation import open_batch_stream, run_generation
```

## Strategy Progression

Start with the simplest family that matches the model target.

| Level | Strategy | Output |
| --- | --- | --- |
| Basic | `normal` | `(b, x)` |
| Basic | `krylov` | `(b, x)` |
| Intermediate | `rhs_archive` | `(b, x)` |
| Intermediate | `solution_archive` | `(b, x)` |
| Advanced | `residual_traces` | `(r_k, x_k)` |
| Advanced | `residuals` | `(r_k, x_true - x_k)` |
| Advanced | `cg_errors` | `(r_k, e_k)`, `e_k = z - x_k` for Gaussian probes `z` (POD-CG snapshots) |
| Advanced | `jacobi_probes` | `(A e_k, e_k)`, `e_k` = random probes damped by weighted-Jacobi sweeps (POD-JP snapshots) |
| Basic | `sinusoidal_field` | `(b, x)`, `b[i]` = `sin(omega/n * i + phi)` |

## Sinusoidal Field

`sinusoidal_field` (`strategies/sinusoidal_field.py`) draws RHS entries from
a 1D sinusoid over the vector's own index: entry `i` of each sample is
`sin(omega/n * i + phi)`, where `n` is the vector length, with `phi` drawn
uniformly from the strategy's seeded RNG once per sample, then solved for
`x = A^-1 @ b`. `omega` (config field, default `2*pi`) is normalized by `n`
so it reads as "total radians of phase swept across the whole vector" (e.g.
`2*pi*k` for `k` full cycles) rather than "radians per index step" — the
same `omega` produces a comparably-shaped waveform whether the matrix is
size 100 or 10000, instead of oscillating faster as `n` grows. Unlike every
other strategy in this package (which draws entries independently), this
produces a smooth, structured RHS that still varies sample-to-sample and
reproduces exactly under a fixed seed — useful as a comparison RHS
distribution unrelated to whatever random family trained the preconditioner.
A comparison that wants this distribution without generating a dataset for it
can instead use the `sinusoidal` `rhs_source` kind
(`composition/comparison/rhs_generation.py::generate_sinusoidal_rhs`), the
same `sin(omega/n * i + phi)` formula computed on the fly from the matrix
dimension alone — see `composition/README.md`'s generated-RHS-kinds note.

## Snapshot Trajectories

`cg_errors` (`strategies/cg_errors.py`) and `jacobi_probes`
(`strategies/jacobi_probes.py`) are thin strategies over one pure module,
`trajectory.py`, which holds every step they share:

1. `draw_probes(rng, count, n, distribution)`: Gaussian or Rademacher probes `z`,
   not normalized, drawn from the strategy's seeded generator.
2. Propagation. `cg_error_traces` is the known-solution CG realization:
   `b = A z`, `x_0 = 0`, exactly `window.stop` iterations through the injected
   tracing solver, rows `(r_k, e_k = z - x_k)` with
   `r_k = b - A x_k` as the solver returns it. The solver
   (`interfaces.TracingSolverCallable`) takes a block of right-hand sides and returns
   one `SolverTrace` (residual and iterate histories) per system in system order, so an
   implementation may solve the independent systems together or in parallel. The systems go to it
   in consecutive blocks whose histories fit `_SOLVER_CALL_HISTORY_BYTES` (64 MiB);
   each block is reduced to the window's rows before the next is solved, so the full
   histories of a long system list never exist at once. The archive-backed `residuals`
   strategy runs the same function on its archived solutions. `jacobi_probe_traces`
   runs `window.stop` sweeps of the weighted-Jacobi error propagation
   `v <- v - omega * D^-1 A v` (torchalg's `apply_jacobi_damping_trajectory` for
   dense matrices; its sparse `JacobiSmoother` for CSR, whose torch CSR constructor
   checks index and shape invariants and which prepares its matrix-dependent state
   once and sweeps every probe at once as one `(n, probes)` block, so a row can
   differ from a probe-at-a-time sweep by roundoff only), rows `(A e_k, e_k)`. `omega` defaults to unset, matching
   `torchalg.preconditioners.implementations.amg.smoothers.JacobiSmoother`'s own
   spectral-radius rule, so "smooth" means the same weighted-Jacobi map the AMG
   smoother runs.
3. Window selection with the shared `StepWindow` (below); a trajectory shorter
   than the window raises `TrajectoryShortfallError`.
4. `scale_rows(residuals, errors, scaling)`: the strategy's `snapshot_scaling`
   (`NormSnapshotScaling(norm, power)`, by default `norm = "l2"`, `power = 1`, or `NoSnapshotScaling`)
   multiplies each pair by `c_k = ||e_k||^-power`, with `||e_k||_2` or the energy
   norm `||e_k||_A = sqrt(e_k . r_k)` (no extra matrix product, since `r_k = A e_k`;
   `A` is the scaled matrix of the binding). Both rows get the same factor, so
   every stored pair still satisfies `A e = r`; a zero row is left unchanged.
   `power = 1` gives unit-norm errors and `power = 0` is the identity.

Jacobi directions the smoother handles well are quickly attenuated, so what
survives after `window.stop` sweeps is, by construction, smoother-resistant —
the directions a POD coarse space needs to cover. CG errors after `k` iterations
are the components Krylov acceleration has not yet removed. Both strategies emit
`ResidualTraceRows` (`residuals` = `r_k`, `solutions` = `e_k`), one row per kept
step per probe; `cg_errors` draws Gaussian probes only. The probes are the
strategy's own systems: `cg_errors` is registered as a single-RHS strategy only to
receive the tracing solver and ignores any binding RHS or solution sample.
`stop` is not comparable between them: CG is Krylov-optimal and converges whatever
the condition number, while weighted-Jacobi damping depends on
`rho(I - omega D^-1 A) < 1`.

## Step Selection

`StepWindow` (`step_window.py`) is the one shared abstraction for "which
steps of a trajectory to run and keep," used by `trajectory.py`
(and so by `residuals`, `cg_errors` and `jacobi_probes`) — every strategy that
harvests snapshots from a bounded iterative trajectory of a single system
(`krylov.py` is not a consumer: its samples are random basis combinations,
not sequential iterates). It replaced the `cg_iters`/`every_n`/`steps`
fields those strategies used to express this independently.

Mirrors Python's own `slice`/`range` vocabulary — `stop`/`start`/`step`:

- **`stop`** (required, no default) is the hard iteration/sweep cap handed
  to the solver/smoother — exactly `stop` steps are ever attempted, never
  more. This is what guarantees a strategy never "solves to convergence and
  then discards most of the trajectory": the cap *is* the selection
  parameter, not something decided independently of it.
- **`start`** (optional, default -1 = last step only) is the first step
  kept, inclusive. Negative values count back from the last step
  (`-stop..-1`); positive values are absolute (`1..stop`). Step 0 is never
  emitted: generation always starts CG at x0 = 0, so iterate 0 is the base
  pair (r0 = b, e0 = x*), and keeping it would put the right-hand side and
  the true solution into the dataset as trajectory rows. The rule is
  enforced once, in `_StepWindowFields`, by resolving the window against a
  full-length trajectory and rejecting it if the first kept index is 0, so
  every trajectory config (`residuals`, `cg_errors`,
  `jacobi_probes`) inherits it. Zero and
  starts below `-stop` are rejected. Row count per base system is
  `len(window.resolve_indices(stop + 1))`, fixed and independent of x0; no
  value-based trimming or scanning is done.
- **`step`** (default 1) keeps every `step`-th row within the selected
  range.

Trajectory configs expose no CG tolerance. A tolerance could only stop a
trajectory before `stop`, and the row budget below depends on every trajectory
being full length, so the keys are rejected at config construction as unknown
fields (`extra="forbid"`).

Call sites use `window.select_with_indices(trajectory)` to get the kept
rows and their original step indices from one call over one array — this
is what guarantees the two can never be computed from mismatched arrays by
mistake.

### Trajectory CG iteration count

`trajectory.cg_error_traces` calls the solver with `iterations=window.stop` and no
tolerance: `TracingSolverCallable` has no stopping test, so the default solver
(torchalg's `BatchedPCGSolver`) runs exactly `stop` iterations on every system whose
residual does not reach exactly zero first. One that does breaks down (its next step
length is `0 / 0`), and its trace ends at the zero residual, as a single-RHS solve would.

The row budget assumes every base system yields exactly K_rows rows, which holds only
when its solve runs to `window.stop`. A base system whose trace ends earlier is an error:
`trace_utils.require_full_trajectory` raises `TrajectoryShortfallError` (a `RuntimeError`)
on its raw rows, before trimming, in both trajectory propagations. Padding a short trajectory would hide the early stop, so it is
not done. A window the solver cannot reach is therefore a config error: tighten `stop` or
pick a window the solver reaches. `jacobi_probes` always runs
exactly `window.stop` sweeps, so it never raises this error.

## Residual Families

The repo now uses explicit residual strategy names:

- `residual_traces` for residual-to-iterate pairs
- `residuals` for residual-to-error pairs
- `cg_errors` for residual-to-error pairs from random Gaussian probes

These names are the supported user-facing identifiers in dataset configs and
tests.

Residual and trace strategies interpret positive `samples` as the exact final
flattened row budget. Internally they generate ceil(samples / K_rows) complete CG
traces, then trim the final trace block so downstream arrays and row-kind metadata have
exactly `samples` rows. `samples = -1` means all `M*K` (matrix, file) base systems for
finite archive-backed trace sources.

Archive-backed pure-pair strategies can skip an initial slice of the deterministic
archive order with `skip`. When `shuffle = true`, files are shuffled once with
the configured seed. The pool is the remaining `permutation[skip:]`. Explicit
`file_indices` (set per binding by the orchestrator, not by users) index into that
pool, so every binding of a multi-matrix archive draws its own disjoint files.

`FileInputProvider` (in `providers.py`) reads every file through the injected `ArchiveSource`
and caches nothing itself. Every archive-backed strategy (`solution_archive`, `rhs_archive`,
`scaled_solutions`, `validated_archive`, and `residuals`) routes through it. Composition gives each generation run its own
`CachingArchiveSource` (`platform/storage/archive_source.py`), so an archive shared across many
matrix bindings is read from disk once per file within the run, and nothing loaded outlives the
run. The cache is not shared between runs: each dataset config in a `generate-all` batch
reads a shared archive again. `ArchiveData`
(pre-loaded in-memory archives, e.g. from `single_solution`) always takes priority over
`solutions_glob` when both are available for a strategy. With an explicit `solution_path`,
`_prepare_generation_context` loads every row of the file once (file order) into
`solution_rows`, and the file takes no part in binding, so its ids are not matched to the
matrix ids. Only solution-archive strategies receive these rows; a generated strategy never
does, whatever its count. With `samples = -1`, each binding's archive is that full block. With
an explicit positive count `N` on `solution_archive`, binding `b` draws rows `(b + p) mod K` for
`p` in `range(N)`, the same cyclic map as the glob archives, so bindings get different rows. `N`
above the file's `K` rows is capped at `K` per binding and reported as one `RowsCapped` notice.

## Package Map

- `orchestration.py`: the streamed batch pipeline. `open_batch_stream()` opens the run's
  streams (`_open_streams`), resolves the per-binding allocation (`binding_allocation.py`) and
  plan, then drives `generate_batches()` (see `batch_generator.py`) batch by batch.
  `BatchStream.matrix_sample_ids` lists the distinct matrix ids the planned rows bind, in
  the order the rows first reference them; batches follow that binding order, so a writer
  that stores each id once sizes its matrix store from it before the first batch.
  `_make_strategy_runner()` returns the `StrategyRunner` that produces one strategy's rows for
  one binding, loading each binding's inputs once (`_BindingInputs`, `_load_binding_inputs`).
  Dataset-level norm and scale values are folded in by `ScalarAggregator`. Internal state
  (opened streams, per-binding strategy allocation, the run's resolved context) is held in frozen
  dataclasses (`OpenedStreams`, `BindingAllocation`, `_GenerationRunContext`) threaded through the
  pipeline instead of positional tuples. There is no whole-dataset payload builder. The pure
  allocation math, strategy properties, row generation and matrix caching it drives live in the
  four sibling modules below, each with no dependency on `orchestration.py` itself.
- `binding_allocation.py`: pure per-binding strategy-count and archive-file-index allocation,
  given a seed. `_resolve_binding_strategy_counts()` is the entry point: generated counts are
  split across matrices then across each matrix's bindings with the remainder allocation
  (`allocation.py`), so no sample is dropped; archive counts are mapped onto the (matrix, file)
  grid with `archive_units()`, so no pair is emitted twice. `_single_matrix_allocation()` handles
  the one-matrix case, where every binding takes the global counts.
- `strategy_properties.py`: compile-time properties of known generation strategies —
  `_STRATEGY_PROPERTIES` says which strategies are file-backed archives and which override key
  holds their glob (`_archive_glob_for_strategy`), and which are solution archives specifically
  (`_is_solution_archive`, `_explicit_solution_strategies`).
- `strategy_rows.py`: `_generate_strategy_rows()` runs one strategy for one binding through
  `run_generation()` (`runner.py`) and returns its `_StrategyRows` (rhs, solutions, row-kind
  codes), classifying each row's `RowKind` from the strategy's trace iteration indices when
  present (`_row_kind_codes_for`).
- `matrix_cache.py`: `_cached_matrix_loader()` returns a loader that scales and measures one
  matrix sample per call (`alpha = scale_factor(A, spec.scaling)`, stored matrix `A / alpha`), keeping only the most recently requested sample (`_CachedMatrix`)
  cached — bindings are visited in order, so one matrix in memory at a time is enough. The
  single-entry cache is a `single_slot.SingleSlot`, not `functools.lru_cache`, so the "one
  slot, most recent wins" rule is explicit rather than a decorator depending on call order.
  `orchestration._make_strategy_runner`'s per-binding `_inputs_for` cache uses the same
  `SingleSlot` for the same reason.
- `single_slot.py`: `SingleSlot[K, V]`, a one-entry cache with an explicit `get(key, loader)` —
  the shared replacement for the `lru_cache(maxsize=1)`-on-a-closure pattern above.
- `batch_plan.py`: the row budget of a run, fixed before generation. `plan_batches()` turns
  the resolved `BindingAllocation` into an immutable `BatchPlan` of per-binding, per-strategy
  row counts. `BindingAllocation` is defined here (re-exported by `orchestration.py`). A plan
  holding the open-ended `ALL_SAMPLES` count is not exact, so its totals raise instead of
  returning a guess. `BatchPlan.require_exact()` raises a ValueError that names the open-ended
  strategies, so the streamed writers refuse such a plan instead of falling back.
  Every archive-style source is sized from its file list before generation, so its plan is
  exact and is never refused. An explicit `solution_path` file is sized by `ArchiveSource.row_count()`
  in `archive_files.py` (a .npy header read, no values; a .txt file is one sample). A glob
  `solution_path` is sized by its matched file count K, from the stream's sample ids (a listing,
  no content read). Its rows feed each binding by position: `samples = -1` takes all K rows on
  every binding, and an explicit count N draws the cyclic rows `(b + p) mod K`, capped at K and
  reported as one `RowsCapped` notice on `BatchStream.notices`. Archive strategies with an archive glob map `samples = -1` to M×K (matrix, file)
  units, or K rows for a single matrix. `require_exact` only refuses a generated strategy with
  `samples = -1` that has no file list to size it.
- `batch.py`: `SampleBatch`, one strategy's rows for one binding (rhs, solutions, row kinds,
  matrix sample ids, the binding's parameter vectors) and the notices the strategy reported
  for them. Its constructor rejects inconsistent row counts, and `slice()` cuts a bounded
  chunk; only the first slice keeps the notices, so each is reported once
- `batch_generator.py`: `generate_batches(plan, run_strategy, batch_size=)` yields batches in
  binding order, then plan strategy order, each at most `batch_size` rows. Strategy outputs
  are still produced whole, so the bound applies to what is yielded, not to generation
- `sample_writer.py`: `SampleWriter`, the write-only sink for streamed dense generation.
  `write_batch(batch)` writes rhs, solutions, row kinds, matrix sample ids, parameter
  vectors and the matrix (one broadcast copy per row, or one row when the layout is
  single-matrix) at a running row offset. `finalize()` checks the written rows against
  the plan, closes the store, and returns `DatasetArtifacts` (array names, shapes, dtypes).
  Arrays are created lazily at the first batch, at the plan's full row count. It has no
  read methods.
- `scalar_aggregate.py`: `ScalarAggregator` keeps the first binding's scaled-matrix norm
  (with the set of `ScaleField`s some binding disagreed on) and one `alpha` per matrix sample
  id, so its state grows with the number of distinct matrices, never with the number of
  bindings. A matrix seen twice with a different `alpha` raises `ConflictingMatrixScaleError`.
  `ScaleSummary.matrix_scales` becomes the manifest's per-matrix factors and
  `ScaleSummary.disagreements` goes to composition, which logs one warning per field
- `notices.py`: the outcomes generation reports instead of logging: `RowsCapped` (a request its
  source could not fill, known at planning time) and `SolveNotice`, the closed union of what a
  strategy finds while producing rows: `SolveNotConverged` (a CG row that stopped early) and
  `InvalidPairs` (archive pairs above the verification tolerance, kept).
  Allocation caps travel on `BatchStream.notices`; solve and pair notices on the `SolvedRows`
  result and then on its `SampleBatch`. The domain never logs:
  `composition/generation/generation_log.py` renders and logs every notice
- `specs.py`: frozen input DTOs mirroring the config's own `[source]`/`[generation]`
  sections — `SourceSpec` (where samples come from), `MixtureSpec` (strategy mixing + RNG),
  `DatasetSpec` (assembly: mixture + replacement/scaling/norm-type). `open_batch_stream()`
  and `build_dataset()` accept these instead of the same ~15-20 fields re-declared as loose
  kwargs at every call-chain layer
- `ports.py`: `ArrayStore` (the write-only dense store that `SampleWriter` depends on),
  `ArchiveSource` (the read-only view of the archive files: `exists`, `is_file`, `glob`,
  `modified_time`, `creation_time`, `row_count`, `load_vector`) protocol definitions
  consumed by the composition layer; the block tracing solver protocol,
  `TracingSolverCallable`, lives in `interfaces.py`. `ArchiveSource` is injected beside
  `readers` into `open_batch_stream()` and reaches the file-backed strategies through
  `run_generation(archive_source=...)`; the archive-backed and single-RHS registrations
  require it, so `domain/` never lists, stats or opens a file itself
- `runner.py`: strategy registry and dispatch
- `source_streams.py`: sample discovery and loading. The `_RawSampleSource` protocol
  (defined here, next to its consumer) is composed into a generic `_SampleStream[T]`
  wrapper that decides what a sample *means* — `_MatrixStream` (dense/sparse matrix API)
  or `_VectorStream` (1D vector API). The seven public `{Npy,Txt,Glob,Mtx}{Matrix,Vector}Stream`
  classes (minus `MtxVectorStream`, which doesn't exist) are thin subclasses that only pick a
  source, built from `file_sources.py`, and an injected reader (`reader: MatrixReader` for
  `Txt`/`Mtx`/`Glob`, `reader: DenseReader` for `Npy` — see `file_sources.py` below).
  `open_matrix_stream()`/`open_vector_stream()` are the entrypoints: each first classifies
  the path expression as `_GlobExpr` or `_SingleFileExpr` (glob vs. exactly-one-file
  cardinality — the two are genuinely different kinds, not alternate formats of the same
  thing), then, for a single file, dispatches on suffix. Both take a `readers: MatrixReaders`
  bundle and hand each constructed stream whichever of `.generic`/`.dense` it needs. Not yet
  collapsed into a single lookup-by-format dispatch: the single-file variants are selected by
  stream type in `tests/generation/test_source_streams.py::test_factory_selects_the_stream_type_by_expression`,
  which compares `type(...)`, so collapsing them means rewriting those class-identity
  assertions to behavioral ones.
- `sample_ids.py`: sample-id derivation and enumeration rules for glob-matched files —
  `EnumerateBy` (assign sequential ids by name/ctime/mtime instead of parsing filenames),
  `_split_glob_root` (split a glob into its literal root dir and the remaining, possibly
  multi-segment/recursive, pattern — `Path.glob()` already walks arbitrary depth and `**`
  once given the right root, so no custom traversal is needed), `_build_glob_index`
  (resolve a glob to `{sample_id: path}`), `_is_glob_expression`. Sample ids come from
  wherever the glob's own wildcard put the varying part: `_id_source_text` uses the matched
  directory's name when the glob's leaf (filename) segment is a literal constant (e.g.
  `*/K_ff.mtx` — a directory-per-sample layout), otherwise the matched file's stem (today's
  `A_*.txt` layout) — never a heuristic search across the whole path, so a digit in a
  directory name is never confused with one in a filename.
- `file_sources.py`: raw per-sample file readers satisfying `_RawSampleSource` structurally —
  `_NpyFileSource` (single file or a stack via mmap), `_SingleFileSource` (exactly one
  sample, one reader call — used for `.txt` and `.mtx`: once format dispatch moved into the
  injected reader, those two had no behavioral difference left to justify separate classes),
  `_GlobFileSource` (one sample per matched file). None of these parse bytes themselves —
  format dispatch and the eager-vs-memory-mapped choice both live in
  `platform/storage/matrix_readers.py`. Two reader shapes are injected, not one, bundled in
  `MatrixReaders`: `MatrixReader` (`Path -> ndarray | csr_array`) for sources whose format is
  discovered per path (`_SingleFileSource`, `_GlobFileSource` — a glob may match a mix of
  `.txt`/`.npy`/`.mtx` files), and `DenseReader` (`Path -> ndarray`) for `_NpyFileSource`,
  whose format — and therefore dense-ness — is already fixed at construction. Giving every
  source the same union-returning reader would force format-known callers to narrow a type
  that was never actually ambiguous for them.
- `bindings.py`: pure ID-level binding across matrix/rhs/parameters/solution sample streams —
  `SystemBinding` and `bind_sources()` (single-matrix broadcast when only one matrix id exists,
  otherwise bindings are keyed by matrix id).
- `providers.py`: archive or synthetic sample providers
- `allocation.py`: pure remainder-aware splits (no I/O). `split_remainder(total, M, seed=...)`
  gives each matrix `total // M` units and hands the `total % M` leftovers to distinct
  matrices chosen by a seeded `numpy` generator, so nothing is dropped and the split is
  reproducible. `archive_units(M, K, count)` maps unit positions onto (matrix, file) pairs
  with `i = t % M`, `j = (i + t // M) % K`, so archive files never repeat until the M*K grid
  is exhausted; the count is capped there by the function itself
- `matrix_operator.py`: `MatrixOperator`, a frozen wrapper around one system matrix (dense
  ndarray or CSR) that exposes `matvec`, `solve_direct`, and `eigensystem`. The LU/Cholesky
  factor and eigen results are memoized on a private cache, so all samples drawn from one
  matrix share one factorization. Dense uses `scipy.linalg` (`cho_factor` when
  `assume_pos_def`, else `lu_factor`; full `eigh` sliced to the requested end via `end_indices`,
  the ascending-spectrum index rule also used by `eigen_strategies.py`'s "smallest"/"largest"
  selection). CSR uses `splu` on the CSC form and `eigsh`; the CSR "smallest" eigensolve is
  shift-invert at `sigma=0` with `which="LM"` because ARPACK cannot reuse the operator's LU
  factor, and "largest" uses `which="LA"`. CSR never densifies and cannot return the full
  spectrum, so `random` eigenvector selection is dense-only. `ensure_symmetric` holds the
  symmetry check shared by both formats.
- `transforms.py`: pure transforms such as `A @ x`. `SolveTransform(matrix, SolveConfig)`
  returns `SolvedSystems` (the solutions and one `SolveNotConverged` per CG row that stopped
  early); it and `EigenvectorCombinationTransform` wrap the `SystemMatrix` in a `MatrixOperator`
- `interfaces.py`: the strategy protocols and `GeneratedSamples`, the closed union of what one
  strategy run emits: `SolvedRows` (rhs/solution pairs and their notices), `ResidualTraceRows`
  (`(r_k, e_k)` snapshot traces of `cg_errors` and `jacobi_probes`) or `ErrorTraceRows`
  (archive-backed CG traces of `residuals`, with their base systems). Each variant knows its
  `row_count`, and `strategy_rows.py` turns any of them into training pairs with one `match`
- `trace_utils.py`: trace trimming, offsets, and indexing helpers;
  `TrajectoryShortfallError` and `require_full_trajectory` reject base systems that
  converged before `window.stop`
- `trajectory.py`: the pure snapshot-trajectory steps (`draw_probes`, `cg_error_traces`,
  `jacobi_probe_traces`, `scale_rows`) shared by the trajectory strategies
- `step_window.py`: `StepWindow` — which steps of a bounded trajectory to
  run and keep (see "Step Selection" above)
- `strategies/`: concrete generation implementations
- `helpers.py`: a thin re-export surface over the seven focused modules below, kept so
  existing `from .helpers import X` imports keep working. New code imports directly from
  the owning module instead.
- `seeds.py`: deterministic, independently-labelled seeds (`derive_seed`,
  `derive_strategy_seed`, `rng_from_seed`) — every random stream that must not repeat
  another one takes its own label path under the mixture seed, hashed with CRC32 so string
  labels are stable across processes.
- `descriptions.py`: describes strategies as scientific facts. `describe_strategy` turns one validated strategy config into its facts: every algorithmic parameter (a Krylov dataset states its subspace dimension `m`, a probe dataset its sweeps `k`, count `N`, its probe distribution `𝒟` only when not Gaussian and, when set, its snapshot scaling norm `‖·‖` and power `β`, an inverse-mode strategy its solver and tolerances) plus the strategy's realized row count and a closed seed value (`ExplicitSeed`, `DerivedSeed` or `NoSeed`) that `StrategyProvenance` keeps as typed fields, deriving the `N` and `s` facts from them instead of storing them; archive globs, file selection, and row-storage flags are provenance or operational and are never facts. Names come from the shared strategy-name table (`Krylov Subspace Solutions`, `Jacobi-Filtered Probes`, ...), so a name states what the data is and an unknown strategy raises rather than echoing its identifier. `describe_generation_result()` is the realized form (`N`) that composition logs once per strategy after the run. Every field of a strategy config (and of `SolveConfig`) is annotated `Fact(KEY)`, `Nested()` or `Omitted(role)` in `strategy_configs.py`, and `describe_strategy` walks them with `shared/fact_binding.describe_model`; a field with no binding raises `UnboundFieldError`, and a registry-wide test enforces that every registered config binds all its fields. A parameterless config is simply one whose fields are all omitted (`NeutralOnesConfig`, `SolutionArchiveConfig`).
- `provenance.py`: `describe_dataset_generation(spec, realized)` describes each strategy the `SampleWriter` recorded rows for, validates its options with its registered config class, and returns the `DatasetGenerationProvenance` that `build_dataset` stamps into the manifest. Row counts come only from `realized` (`DatasetArtifacts.strategy_rows`, counted from the batches actually written), never from the spec: a trace strategy's mixture count is already a row budget, an archive count may be `-1`, and a mixture splits one total across strategies. A strategy whose options carry a `seed` stamps it (`None` means unseeded); otherwise generation derives each binding's stream from the mixture seed (`derive_seed(seed, "binding", i)`, then the strategy label), so the provenance stamps the mixture seed once as `root_seed` and no per-stream value that no stream used. Strategies that wrote no rows are absent.
- `counts.py`: strategy sample counts (`rounded_counts`, `resolve_strategy_counts`) and
  trace-row counts for trajectory-harvesting strategies (`trace_rows_per_system`,
  `trace_rows_per_base_system`, `required_trace_systems`, `resolve_trace_generation_counts`,
  `_build_trace_indices`).
- `linear_solve.py`: `_solve_linear_systems(operator, rhs, SolveConfig)` dispatches through the
  `_SOLVERS` registry, keyed by `SolveConfig.method` (`"direct"`, `"cg"`), a closed set the
  config validates once. `"direct"` calls `MatrixOperator.solve_direct` (cached factor), and
  `"cg"` calls `scipy.sparse.linalg.cg` on the wrapped matrix and reports each row that did not
  converge. The format is read by the operator, not the dispatch. `_verify_solution_accuracy`
  computes relative residuals; the caller decides what a residual above tolerance means.
- `eigen_strategies.py`: `_compute_eigendecomposition` requests only the `count` eigenpairs
  for "smallest"/"largest" and the full dense spectrum for "random"; `_select_eigenvectors`
  and `_generate_eigenvector_combinations` pick and linearly combine the result.
  "smallest"/"largest" reuse `matrix_operator.end_indices` for the index slice, the same rule
  `MatrixOperator._take_end` applies to the dense full spectrum, so the two places agree.
- `archive_files.py`: `select_archive_files` (deterministic, optionally shuffled file
  selection from a glob, listed through the `ArchiveSource`). The cheap row count of an
  explicit solution file is `ArchiveSource.row_count`.
- `krylov.py`: `_lanczos_iteration` builds a Krylov subspace basis with early termination on
  breakdown; `_generate_krylov_combinations` draws random combinations from it.
- `strategy_configs.py`: `require_which_supported_by_format` rejects `which="random"` for CSR.
  `platform/config/models/data_models.py::DataConfigFile` calls it for every
  eigenvector strategy, because `matrix_format` (`[output]`) and `which`
  (`[[generation.strategy]]`) are declared in the same TOML file

Config-driven generation entrypoints now live in
`neuralls.composition.generation.processing`, which wires the generation domain
to the default tracing solver (`TracingSolverCallable`, `interfaces.py`).

## Dataset Storage

The generation domain is storage-agnostic. It emits one
`GeneratedDatasetPayload` plus a staged matrix artifact path, and composition
selects the concrete storage family through `[output].dataset_format`.

Stored order is generation order: rows are written binding by binding, and strategy by strategy within a binding. The sample-level shuffle is gone, because dlkit shuffles every epoch during training. The mixture `shuffle` setting is accepted for compatibility and no longer changes stored order. A strategy-level `shuffle` on an archive still selects which files are drawn when the count is smaller than the file pool. That is selection randomness, not row order.

The matrix format is chosen by `[output].matrix_format` and threaded to the
streamed writer. A CSR run keeps every sample sparse end to end: the
source loads as `csr_array`, scaling divides the stored values without densifying,
the operator-based solves and both snapshot trajectories (`cg_errors`, `jacobi_probes`) accept csr matrices,
and the CSR stream stores each sample as-is. Strategies outside that set have
not been checked against csr input, and `random` eigenvector selection is
rejected for csr by config validation. CSR storage is written by the zarr and hdf5 dataset formats (npy is refused at generation), and a dataset cannot mix dense and CSR samples.
Dense storage formats densify CSR input explicitly.

Supported generation values: `zarr` and `hdf5`. `npy` is refused.

Platform storage owns the concrete implementations:

| Component | Location | Role |
| --- | --- | --- |
| `write_dense_streamed` / `write_csr_streamed` | `composition/generation/` | Stream batches into a staged directory and commit it |
| `ArrayStore` (`ZarrArrayStore`, `Hdf5ArrayStore`) | `platform/storage/array_store.py` | Dense write backends for `SampleWriter` |
| `ArchiveSource` (`FsArchiveSource`) | `platform/storage/archive_source.py` | Filesystem listing, timestamps, row counts and vector loads for archive-backed generation; production instance `FS_ARCHIVE_SOURCE` in `composition/generation/default_services.py` |
| `DatasetManifest` | `platform/storage/manifest.py` | Typed manifest contract for persisted datasets |

The manifest is the canonical dataset contract. Read paths do not assume fixed
filenames beyond what the manifest declares.

Generated datasets also persist row-level comparison metadata in the same
storage family as the dataset itself. The persisted metadata artifacts are:

- `row_kind`
- `matrix_sample_index`

Internal workflow logic uses `StrEnum` semantic types, while storage encodes
those enums as compact integer arrays through shared pure codecs. Safe
comparison selection is derived from the persisted `row_kind` metadata rather
than from a separate stored allowlist.

## System Scaling

`[generation] scaling` is a `SystemScaling` (`shared/system_scaling.py`): `{ kind = "none" }`
or `{ kind = "gershgorin", dimension_factor = "one" | "sqrt_n" }`, default Gershgorin with
`sqrt_n`. Each matrix sample is divided by its own `alpha`, and an archived single RHS
bound to it is divided by the same `alpha`, so matrix samples, RHS vectors and solutions
are one consistent system with the raw solution.

The manifest's `scaling` block records the scaling, a representative matrix norm and one
`alpha` per matrix sample id (`matrix_scales`, JSON keys are the ids as strings). A
comparison divides a raw external RHS by the `alpha` of the matrix it is solved on, so
multi-matrix datasets keep every matrix's factor rather than one dataset-wide value.

Comparison safety semantics apply to RHS rows, not matrices. A single persisted
matrix may legitimately pair with both safe non-residual RHS rows and unsafe
residual-derived RHS rows.

## Extension Rules

When adding a strategy:

1. add a config model in `strategy_configs.py`
2. implement the strategy under `strategies/`
3. register it through `@register_strategy`
4. document the public strategy name and its required fields in user-facing docs
5. add generation and config tests

## Where It Connects

Generation stays inside the domain layer and depends only on:

- solver tracing for CG-derived strategies
- the trace-sample containers in `domain/normalization.py`
- shared constants and math helpers

`build_dataset()` in `neuralls.composition.generation.dataset_builder` is the only generation path.
Every dense and CSR build, in `zarr` or `hdf5`, streams through `write_dense_streamed()` or
`write_csr_streamed()`: `open_batch_stream()` yields batches, `SampleWriter` writes them, and the
manifest is written last. Memory is bounded by `write_batch_size`. A run whose plan is not exact
(an open-ended `ALL_SAMPLES` count) raises a ValueError naming the strategy; there is no fallback.
The generation domain never imports or instantiates storage objects, and never parses raw sample
bytes itself either: `open_batch_stream()` takes an injected `readers: MatrixReaders` (built once
in `composition/generation/streamed_write.py` from `platform.storage.matrix_readers`) and threads
it down to every raw sample source, together with an injected `archive_source: ArchiveSource`
that lists and loads the archive files. All file I/O — writing the dataset and reading raw matrix/
vector files — is confined to the composition and platform layers.
