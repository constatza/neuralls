# Measurement protocol

How the comparison measures cost: which regions are timed, what is warmed before them, what stays
outside them, which device runs what, how repeats reduce to one number, and how failures and memory
are recorded. The names of the quantities are in the cost vocabulary of `README.md` (this directory);
the stored columns and tables are in `platform/README.md`. This document owns the procedure.

A comparison measures four regions, each a closed unit: the **per-process warm-up**, a method's
**offline fit** (a POD basis, fitted once inside the comparison), a method's **setup** for one matrix,
and one **solve** of one right-hand side (RHS). Everything else is outside every timer (see "What
no timer includes").

## Timing policy

Every timed region except the process warm-up runs under the case's `TimingRepeatPolicy`
(`shared/timing.py`, set in `[comparison_baseline] timing`): `warmup` discarded executions, then
`repeats` timed ones, reduced by `statistic`. The default is one warm-up and three repeats reduced
by the median.

- The warm-up absorbs first-call costs that the process warm-up cannot pre-pay: kernels at the real
  operands' sizes and sparsity, lazy imports, allocator growth, cold caches. Its time is dropped.
  Its peak memory is used only where the device has no scoped peak (see "Memory").
- The median follows Hoefler and Belli (SC'15, "Scientific benchmarking of parallel computing
  systems"): run times are right-skewed by interference, and the median is robust to that where the
  mean is not. Three samples are the smallest count with a median that is not an extreme.
  `TimingStatistic` also offers `mean` and `min`.
- Every repeat's wall time is stored next to the reduced number (`samples_s`), so the spread stays
  visible and the two-level bootstrap redraws the repeats with the same reduction.
- The effort is capped (`MAX_TIMING_REPEATS`) because every execution repeats the whole region for
  every (matrix, method) and every pair. A case that needs cheap runs sets `repeats = 1` and
  `warmup = 0`.
- Each execution is bracketed by a device synchronization before the clock starts and before it
  stops (`shared/device.py::track_resource_usage`). CUDA launches are asynchronous, so without it
  the clock would read launch overhead instead of device work.
- The policy and `fit_device` are measurement settings. Neither is part of any method's identity, so
  changing them does not make a stored method run stale.

### Repeat agreement

A region may pass `repeat_timed_outcome` a fingerprint, a small integer summarizing what each
execution produced. Repeats whose fingerprints differ from the first timed execution's make the
event `Diverged`: its samples measured different work and are not comparable. The first divergence
is logged once. The stored agreement is one of:

- `SingleRun`: one timed execution, nothing to compare.
- `Unchecked`: several executions but nothing to compare, either because the region has no
  fingerprint or because its fingerprint is `None` (a result with nothing a repeat could differ in).
  A region raising before the comparison is also `Unchecked`.
- `Agreed`: every repeat reproduced the first fingerprint.
- `Diverged(first, other)`.

The fingerprints are, per region: the hash of the fitted bytes for a fit (a POD basis, or a
learned local prolongator's pooled candidates); the CRC-32 of the built preconditioner's class and
realized facts for a setup (`setup_fingerprint`: level count and coarse dimension of a hierarchy,
which for POD-SA is realized per matrix and so checked; `None` for Identity, Jacobi, ILU, IC(0),
neural and POD-coarsened AMG, which therefore store `Unchecked`); the iteration count for a solve.

## One method per process

In the pipeline each method of a case is timed in its own process: one
`compare-<method>` stage of the experiment's `dvc.yaml` (`neuralls stage <unit>`). `neuralls compare` runs the same
units one after another in one process, so there a later method's CPU peak can include an earlier
method's. Stages run one after another on one machine, with the thread count
of `pipeline/machine.yaml` applied at stage start, so no two methods share the machine while one of
them is timed. The machine facts (host, CPU model, logical CPU count, threads, device) are a params
dep of every compare stage: a method timed on another machine, or with another thread count, is
another measurement and reruns.

Retiming a case measures it in one go, every method in a fresh process on the same machine,
code and current data, then reports it. Its train, compare and report stages are those of
`pipeline/experiments/<case>/<config>/dvc.yaml` (`<file>` below), its dataset and family stages the
ancestors of `<file>:report` in `pipeline/data/dvc.yaml`. The commands, run by hand in order (no command chains them):

```
neuralls pipeline render --check                      # stop on a stale rendered pipeline
dvc repro --no-run-cache <its dataset-*, family-* and train-* stages>
dvc status <the same stages>                          # refuse while one is listed
dvc repro -f -s -k <file>:compare-<method> ...        # every compare stage of the file
dvc repro -s --no-run-cache <file>:report
```

The first repro brings the data the timings read up to date; a repro of the report itself would
also time every stale method, which the forced step then times again. `-s` alone would time a
stale `dataset.h5`. `-f` times every method now rather than restoring it from an earlier run of
the same deps (it skips DVC's run cache); `-s` then reruns nothing upstream, and `-k` times the
other methods past one method's infrastructure error, after which the report is skipped. Each
result's `environment.toml` records `measured_at`, the UTC time its method started.

## Per-process warm-up

`shared/device.py::warm_up_device` runs once per process and device, before the first method; in
a compare stage, whose process times one method, it runs before that method. It covers what every
process pays once: device initialization and the first, JIT-compiled or lazily loaded, call of
each kernel family. It runs a throwaway 64-row SPD system through the kernels every timed region reaches: dense matmul,
triangular solve, CSR matvec, the dot and axpy loop of CG (five iterations), and the dense
factorizations a POD fit and coarse solve use (QR, Cholesky, SVD, symmetric `eigh`, LU). Without
it, whichever method runs first would absorb the CUDA context, cuBLAS and cuSPARSE handle creation
and kernel loading, and the comparison would depend on method order.

It warms the solver device (`resolve_device()`: CUDA when visible, else CPU) and, when it
differs, the fit device. It does not warm an iterative spectral-radius estimate, kernels at the real
operands' sizes and sparsity, or a CPU solve on a machine whose solver device is CUDA; the per-run
warm-up above absorbs those.

## Offline fit (POD and POD-SA inside the comparison)

A POD basis and a learned local prolongator (POD-SA, `local_pod_sa` coarsening) depend on their fit
dataset, never on the matrix they precondition, so `composition/comparison/_method_fit.py` fits
each once per method, before the method's timed setups and before the workload memory observer
starts. No setup pays for it; every build borrows the fitted coarse space
(`composition/preconditioners/fitted_coarse_space.py`). Every other method has nothing to fit
here: neural POD's snapshots come from its checkpoint's predictions, so it fits inside its setup.

**Outside the timer.** For POD, the train-fold rows of the fit dataset's pinned split are read
(only train rows, so no held-out system shapes the basis it is solved with; `n_snapshots` cuts the
row count), cast to float64, the energy weight is formed (the train-fold mean matrix as torch CSR)
and both are copied to the fit device. Float64 because the SVD of nearly dependent snapshots loses
accuracy in float32. For POD-SA, the distinct scaled matrices the train fold binds (its
construction members) are read as float64 CSR and copied to the fit device; it reads no snapshot
row, since it draws its own. A dataset that cannot be read is a broken input and stops the
comparison.

**Fit device.** `[comparison_baseline] fit_device` is `auto` (default: CUDA when visible, else CPU),
`cpu` or `cuda`. Measured on an RTX 4090 (synthetic n=2940, N=1010, c=100) the Euclidean fit takes
51 ms on CUDA vs 140 ms on CPU and the energy fit 0.72 vs 0.82 s; the device actually used is stored
in `[fit]`. It is
independent of the solver and checkpoint device. It is resolved once per batch, before any method
runs (`assignments/comparison_execute.py::batch_fit_device`): a batch with no method that fits
here (`_method_fit.needs_fit_device`: POD and POD-SA) takes the solver device, so a CUDA fit device
that is not visible never blocks it; fitting methods that disagree on the device are an error; an explicit `cuda` that is not visible raises
`FitDeviceUnavailable`, never falling back to the CPU.

**Timed region.** For POD only `compute_pod_basis` (`composition/preconditioners/pod_fit.py`)
runs under the timer, fingerprinted by the basis bytes. For POD-SA one execution is every
construction member's SA V-cycle setup (`vcycle_amg` at the coarsening's `theta` and the method's
depth and sweeps: the snapshots are drawn under it, so it is part of the fit) followed by
torchalg's `fit_local_prolongator` (the members' PCG error snapshots, their Ritz vectors and the
pooled orthonormal span), fingerprinted by the pooled candidates' bytes. Each POD-SA execution
runs inside torchalg's `fresh_memos()`: the members are the same matrix objects in every repeat,
so without it only the warm-up would pay for their memoized Jacobi damping estimates. Both run
with the policy's discarded warm-up, repeats and statistic, on the fit device. The fit is
deterministic on one device (POD-SA's snapshots are seeded per member), so a `Diverged` fit
signals a nondeterministic kernel; it is logged and not stored. POD's captured-energy check that
warns below 95% of the snapshot energy runs after timing.

**Caught failures.** A POD rank above the rows the fit reads is not one: it is refused before
the fit, outside the timer (`PODRankAboveFitRowsError`), and the comparison stops without a
result. The compute failures of `shared/device.py::is_compute_failure`:
`ValueError` and numpy's or torch's `LinAlgError` (`COMPUTE_FAILURES`: a rank the snapshots cannot
reach numerically, a weight that is not positive definite, more POD-SA Ritz vectors per member than its
snapshots span) and out-of-memory errors (CUDA's `OutOfMemoryError`,
or torch's plain `RuntimeError` for a failed CPU allocation, told apart by its allocator message in
`is_out_of_memory`) make the fit a failure of the method: every matrix then records that error as
its setup failure and nothing is built. Any other exception is a bug and propagates. A failure in
a timed run keeps the cost measured up to the failing execution. Running out of memory while
copying the inputs happens before any timed run, so the fit has no sample and costs `Unavailable`
(never zero). The device cache is released after the fit's tensors are dropped.

**What is stored.** The `[fit]` table of the method's `summary.toml` is a `MeasuredFit`: the reduced
seconds, the peak memory of the fit, provenance `MEASURED`, every repeat's seconds and the fit
device. The samples and device are required to read it back. A method that loads trained models
fits nothing in the comparison: its `[fit]` is the sum of its models' training wall times, read from
the fit records their `train-*` stages wrote (`HISTORICAL`, no samples, no device). A training's wall
time runs from the sweep's dispatch of its dlkit job to the job's end, measured by the sweep's
lifecycle hooks since dlkit reports no training duration: the job's own data loading is inside it,
the checkpoint copy and fit record written after it are not.

**Generation.** The dataset generation time is the wall time of the whole build, every strategy
and the storage writes (not the split pinning), with the process peak-RSS growth as its memory. The
build returns it and generation keeps it in `timings/datasets/<dataset id>.toml` of the checkout,
outside the dataset directory, whose bytes must not depend on it; it discards the earlier timing
before the build, so a build that fails leaves none. Compare never reads it: the report reads it
back (`HISTORICAL`), and a dataset without one leaves generation `Unavailable`. In the pipeline
the timing file is a dep of the report stage and of no compare stage, so a regenerated dataset
whose bytes are unchanged reruns the report and no compare. A method is charged only the share of the dataset's
rows in the folds its fit read: the train fold for a POD or POD-SA fit, the train and validation
folds for a trained model, which selects its checkpoint on validation. No fit reads the test
fold, so a recorded generation is never charged whole. A dataset without a
pinned split, or with an empty train fold, leaves generation `Unavailable`. The charged stage keeps
the whole dataset's seconds, the share and the folds.

## Setup, per (method, matrix)

Each method is built once per matrix and that build serves the matrix's sibling RHS systems. No
prepared object, hierarchy or factorization crosses a matrix boundary, so every (method, matrix)
has its own measured setup event whatever the method's role in torchalg.

**Outside the timer.** Checkpoints are loaded once per method by a method-owned
`CheckpointStore`, and preloaded (`PreconditionerService.preload`) before the matrix's timed
region; builds borrow the loaded predictors and never release them, so a discarded repeat cannot
unload a model that the kept build uses. The matrix's host-to-device copy, the neural methods'
dense conversion, and the staging of extra inputs (parameter arrays) are untimed. Inside the
timer: constructing the preconditioner, its `setup()` (hierarchy construction, the POD transfer
and coarse matrix from the fitted basis, neural-POD fitting), the schedule wrapper and the binding
of extra inputs. A preload failure is the matrix's setup failure with no timing.

**Device.** The timer is synchronized on the matrix's device. A neural method's matrix and RHS stay
on the model device, since the predictor takes the matrix as input on every apply and a CPU copy
would be copied to the model each time. Every other method's operands stay on the CPU, where
torchalg's placement decides the solve device (see "Solve").

**Two timings of one build.**

1. *Warm-memo timing, first.* The build runs without clearing torchalg's memos. Its warm-up is at
   least one execution whatever `timing.warmup` says (`MIN_WARM_MEMO_WARMUP`), because with none
   the first sample would pay the memo miss and the median would no longer be the memo-free time.
   Its reduced time and samples are stored as `memo_warm_setup_s` and `memo_warm_samples_s`. Its
   agreement is not stored (a `Diverged` one is still logged). The built object is deleted, its
   peak memory goes to the workload observer, and the device cache is released, so two builds are
   never resident at once. A failure here is the matrix's setup failure with the measured timing,
   and no fresh timing follows.
2. *Fresh-memo timing.* Every execution, warm-up included, runs inside torchalg's `fresh_memos()`
   (`comparison_run.py::_build_with_fresh_memos`), which clears all memos on entry, so the timing
   does not depend on the order of the two. This is the stored `setup_s`, `samples_s` and
   agreement, and the first timed build of this timing is the object that serves the solves.

`setup_s - memo_warm_setup_s` is the memoized work. Fresh memos are the reported number because a
real deployment pays that work once per matrix, while the benchmark repeats one matrix's single real
setup several times on the same matrix object; the memos are keyed on that object, so without
clearing only the warm-up would pay for them and the median would hide a cost a real setup pays.
Nothing else in the fairness rule is shared across methods or matrices: the memos are keyed on
level matrices only, never on the fitted POD basis (which stays outside setups, fitted once per
method) nor on any other method's objects, and the caches of randomized methods (aSA, BAMG) live
inside one setup and die with it. No metric or figure reads the warm-memo timing yet.

**Per-matrix seeds.** A randomized setup (aSA, BAMG) is built from a seed derived from its
configured seed, the matrix set and the matrix id (`_preconditioner_setup.py::setup_config_for_matrix`,
stream `SETUP_SEED_STREAM`, apart from the RHS seeds). The matrix set enters as the CRC-32 of its
id, a value stable across processes, because matrix ids repeat across matrix sets. The warm-up and
all repeats of one matrix, in both timings, share one seed, so their fingerprints agree; different
matrices draw different candidates, which puts the seed's variability into the matrix-level
interval at no extra cost. The method's identity, slug and facts keep the configured seed, and
figure cards state the derivation.

## Solve, per (method, system)

`domain/solver/comparison.py::solve_system` times one PCG or flexible-CG solve of one RHS with the
matrix's single built preconditioner, from a zero initial guess, under the policy.

- **Device.** The solve runs where torchalg's cost-based placement puts it (`choose_device`): an
  accelerator-resident matrix stays where it is, a CPU matrix goes where the cost model says,
  because a GPU kernel's launch and synchronization latency loses to the CPU on small problems and
  on sequential triangular sweeps. `resolve_device()` therefore does not decide it. The matrix,
  RHS, initial guess, reference solution and a module preconditioner are moved there once before
  the timer, so no repeat pays a host-to-device copy, and every vector compared afterwards
  (`x` against `x*`, the true residual) shares the device.
- **Repeats.** The warm-up and the repeats each run the whole solve. The fingerprint is the
  iteration count. A solve that raised is `Unchecked`; a non-finite iterate keeps the agreement of
  its completed repeats. A failed solve keeps its measured time.
- **Excluded.** The reference solution (a factorization per matrix and a solve per RHS, to a
  residual target tied to `rtol`), the true-residual evaluation, the exact-error and energy-error
  metrics and all other diagnostics run outside the timer. The device cache is released after every
  solve.

## Memory

Peak memory is a reading of one operation or one method's lifetime. It is never a comparison across
platforms or, on the CPU, across methods.

- **CUDA.** PyTorch's allocator peak, scoped to the timed execution (`reset_peak_memory_stats` at
  its start). It excludes the CUDA context, library workspaces and non-PyTorch allocations, so it
  is not total device memory.
- **CPU.** The process's resident-set high-water mark (`ru_maxrss`; `peak_wset` on Windows) read as
  a delta across the execution. It has no reset, so the delta is a lower bound whenever an earlier
  workload already set a higher process peak. A compare stage's process times one method, so that
  earlier workload is only the process warm-up, the fit and the method's own earlier operations,
  never another method.
- **The warm-up's role.** An event's peak comes from `event_peak_memory`: on CUDA the first timed
  execution's peak; elsewhere the larger of the warm-up's and the first timed execution's, because
  the warm-up (the identical computation) raises the high-water mark first and leaves the timed
  delta at about 0.
- **Workload observer.** `WorkloadMemoryObserver` is started per method after the fit and combines
  the peaks of its setups (both timings) and solves, plus the allocator state between operations,
  without resetting counters around an already-timed operation. Its result is the workload peak
  memory of the method's summary. On the CPU it additionally takes the process delta over the
  method's lifetime, which in a compare stage is the peak RSS of the method's own process.
- A solve or setup with no peak reading stores an explicitly unknown peak, never a zero.

## What no timer includes

Checkpoint loading and preloading, dataset and matrix reads, device copies of the matrix and RHS,
extra-input staging, reference solutions, residual and error diagnostics, validation, system
scaling, figure staging and plotting, persistence and MLflow calls are outside every online timer.
`tests/architecture/test_timed_regions_do_no_io.py` enforces that no persistence or tracking call
appears in a timed region's arguments. So no checkpoint or data-read cost is silently charged to a
method, and **online time per pair** is exactly that matrix's measured setup plus the pair's solve.
The offline fit is measured separately and is charged to no setup.

## Failures

A recoverable setup failure (including a failed fit, a preload failure and an exception in either
setup timing) stores one failed setup event with the timing and peak measured up to the failure and
records a breakdown result for every RHS of the matrix; no solve runs. A solve that does not
converge or raises is a failed attempt that keeps its time and iterations; reports treat it as
censored, never averaged as a success, and it stays in the denominator of the success rate.
Failures are logged as warnings with the method, matrix set, matrix and RHS they belong to.

## Where each phase runs

```mermaid
flowchart TD
  F["Fit (POD, POD-SA only): torch eigh/SVD; POD-SA adds member SA setups and PCG snapshots<br/>on fit device (auto: CUDA if visible, else CPU)"] --> S
  S["Setup: create_preconditioner with A on the CPU<br/>Rust *_BY_DEVICE['cpu'] kernels + torch (LU, pinv, eig, dense B^T A B)"] --> P
  P{"Placement: choose_device(placement_problem(A, P))"}
  P -->|"SEQUENTIAL_SWEEP: ic0, ilu"| CPU
  P -->|"SPMV_BOUND, nnz < 500k: identity, jacobi, all AMG"| CPU
  P -->|"SPMV_BOUND, nnz >= 500k"| GPU
  P -->|"A already on an accelerator (neural)"| GPU
  CPU{"exports to native PCG?"}
  CPU -->|"identity, jacobi, ic0, ilu"| RN["Rust PCG loop (native.pcg)"]
  CPU -->|"all AMG (Jacobi smoother, no export)"| TT["torch PCG loop, ATen sparse mv, torch cycle"]
  GPU --> TG["P.to(cuda) drops any native cycle<br/>torch PCG loop on CUDA"]
```

| Method | Setup (CPU) | Solve at n ≈ 3k |
|---|---|---|
| identity | none | Rust PCG |
| jacobi | Rust `csr_diagonal` | Rust PCG |
| ic0, ilu | Rust factor and triangular solver | Rust PCG (`PcgTriangularPair`) |
| aggregation AMG | Rust strength, aggregation, prolongation, Galerkin, Arnoldi; one torch Krylov pass; torch LU | torch PCG, torch cycle, `lu_solve` |
| POD AMG | torch `BᵀAB` and LU; Rust diagonal and Arnoldi; one torch Krylov pass | torch PCG, dense transfers, `lu_solve` |
| POD-SA AMG | per level: SA aggregation, a batched torch SVD of the fitted candidates, Galerkin product; Jacobi damping; torch LU | torch PCG, torch cycle, `lu_solve` |
| adaptive SA | Rust kernels per level and stage; four torch Krylov passes; Rust Gauss-Seidel relaxation | torch PCG, `pinv` product |
| bootstrap AMG | Rust Gauss-Seidel, triangular, Galerkin, LS kernels; one torch Krylov pass; torch `pinv` | torch PCG, `pinv` product |
| neural | — | A on the model's device (CUDA when visible), torch PCG |

The solve loop differs by method class. AMG methods (Jacobi smoother) have no native cycle export
in torchalg 0.3.1, so their solve runs torchalg's torch PCG loop, while identity, Jacobi, IC(0) and
ILU(0) run the Rust loop `native.pcg`. Their online times therefore include different per-iteration
loop overhead. A native path for the AMG cycle is requested upstream in torchalg
`docs/requests/native-paths-for-neuralls.md`.

Adaptive SA's prolongator spectral estimates bypass torchalg's memo, so its
`setup_s - memo_warm_setup_s` understates its relaxation-weight work; both timings pay for it.

`setup_device` and `solve_device` are recorded per event: the device type of the matrix the
preconditioner was built on, and the device torchalg's placement chose for the solve operands. The
solve loop (Rust or torch) is not recorded yet, because torchalg does not report it.

## Where each number is stored

| Measurement | Stored as |
|---|---|
| setup, fresh memos | `setup_events`: `setup_s`, `samples_s`, `peak_memory_bytes` with `memory_status`, `repeat_status` |
| setup, warm memos | `setup_events`: `memo_warm_setup_s`, `memo_warm_samples_s` |
| setup device | `setup_events`: `setup_device` (`cpu` or `cuda`) |
| solve device | `solve_attempts`: `solve_device` (`cpu` or `cuda`) |
| solve | `solve_attempts`: `solve_s`, `samples_s`, `peak_memory_bytes` with `memory_status`, `repeat_status` |
| offline fit | the `[fit]` table of `summary.toml`, read and written only by `platform/reporting/offline_cost_codec.py`; generation is charged by the report and not stored with the method, and the report lists each completed method's charged generation and whole offline cost in its `methods.toml` |
| workload peak memory | `summary.toml` |

The columns and their types are in `platform/README.md` (method artifacts); the types behind them
are `SetupCompleted`, `SetupFailed`, `SolveAttempt` and `MeasuredPeakMemory` in
`domain/solver/models/benchmark_events.py`, `MeasuredFit` and `OfflineStages` in `domain/solver/models/cost.py`, and the
agreement types in `shared/device.py`.
