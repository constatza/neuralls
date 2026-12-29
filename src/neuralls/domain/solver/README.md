# Solver Workflow Boundary

`neuralls.domain.solver` owns comparison DTOs and pure reporting reductions.
CG, PCG, FCG, monitoring primitives, solver results, and preconditioner
implementations are delegated to `torchalg`.

## Canonical benchmark data

`models/benchmark_events.py` defines the canonical online measurements:

- `MatrixSetupEvent` records one method setup for one matrix, with the matrix's row count `n_dofs` (at least 1), set for a failed setup too.
- `SolveAttempt` records one RHS attempt and requires its `SetupEventId`.
- a completed setup (`SetupCompleted`) carries the warm-memo median and samples (`memo_warm_s`, `memo_warm_samples_s`), a failed one (`SetupFailed`) none; both events and every attempt carry the `RepeatAgreement` of their timed repeats (`repeats`);
- setup and solve success/failure are closed variants;
- peak memory is either measured or explicitly unknown (what is measured: `measurement-protocol.md`);
- representative seconds and every repeat sample are retained separately.

`comparison.solve_system(A, b, preconditioner, *, name, reference, params)` solves one system
with one method's built preconditioner on the device torchalg's placement picks (`_solve_device`: an
accelerator-resident `A` stays where it is, a CPU one goes where `torchalg.placement.choose_device`
sends it for its size and the preconditioner's `Placement`, CUDA only where the GPU is expected to
win). `A`, `b`, the zero guess, the reference solution and a module preconditioner are moved there
once before the timer starts, so no timed repeat pays a host-to-device copy and every compared
vector shares one device; the caller frees device memory between solves. It uses the failure-aware repeat timer, so a solver exception
still yields a measured failed attempt with its representative duration,
samples, and peak memory rather than an unmeasured zero-cost row. The solver layer never logs:
every outcome is on the returned `CGComparisonResult`.

Online time is setup plus solve only. Checkpoint and dataset reads, reference
solves, staging, plotting, persistence, MLflow calls, and historical generation
or fit remain outside it. Required computation after I/O belongs to a
timed setup or solve event.
The diagnostic reference `x*` serves only exact-error metrics; preconditioners and
the compared solves never see it. `error_metrics.reference_solver` factors a matrix
once on the host (SciPy sparse LU for CSR, Cholesky for dense) into a `ReferenceSolver`
whose `solve` is reused for every right-hand side of that matrix.
`comparison.prepare_reference` turns a failed factorization into
`ExactSolutionUnavailable` for all of the matrix's systems, and
`comparison.compute_reference_solution` returns `Reference = ReferenceSolution(x, outcome) |
ExactSolutionUnavailable` for one right-hand side, which `solve_system` requires. The comparison
run factors the stored matrix, not the representation a method solves with, so every method of a
matrix is compared against the same `x*`. Each reference solve checks the true relative residual
against `error_metrics.reference_target(rtol, margin).applied_rel`, which is
`max(rtol * reference_precision_margin, 10 * eps)`; the default margin is `1e-3`
(`models/config.py::REFERENCE_PRECISION_MARGIN`), validated to `(0, 1)` where the comparison
config is parsed. `ReferenceTarget.is_clamped` says when the float64 floor raised the request;
the caller computes it once per method and reports the clamp. A reference that misses its
target is unavailable for exact-error metrics, while the comparison solve still runs.

`CGComparisonResult.energy_error` is `EnergyError = ExactEnergyError(history) |
EnergyErrorBound(bound) | EnergyErrorUnavailable(reason) | EnergyErrorFailed(reason)`
(`models/energy_error.py`): the exact curve when a reference solution exists, else the
Golub-Meurant lower bound from the timed solve's energy decrements, never both. `Unavailable` is
an expected absence (no usable iterate, no energy history); `Failed` is a metric that raised,
which the comparison run reports to the operator while keeping the solve. `error_history_a_rel` is a derived view of the exact
curve for the convergence frame and plots.

`models/workload.py` represents a method summary as either complete or
explicitly incomplete. Both variants retain planned, attempted, and converged
RHS counts, the workload setup, solve and online sums of the cost vocabulary (pair and
`_amortized`), and workload peak memory. Incomplete summaries name the
unattempted systems and cannot be ranked.

## Event reductions

`reporting/event_frames.py` is the Polars serialization boundary. Nullable
columns encode closed event variants only in normalized frames; core domain
objects remain variant-based. A stored frame is refused (`ValueError`) before its rows are
decoded unless its columns have the declared schema, the columns a status names are set exactly
in the rows of that status, every number is finite and non-negative and no identity repeats;
the platform readers decode what they read, so a stored table that yields no events is refused there.

`validate_setup_solve_frame_links` is the shared frame-level link check: each
solve links to exactly one completed setup with matching dataset, matrix, and
method identity. Platform Parquet readers call the same validator before a
stored artifact is read.

The setup and solve Parquet frames are canonical for realized event timing,
repeat samples, outcomes, per-event memory, and attempted/converged counts.
They intentionally do not persist the planned `SystemTag` sequence or the
method-lifetime peak observed by the Task 2 reducer. `summary.toml` is therefore
canonical for planned membership, missing system IDs, and workload-lifetime
memory; those values cannot be reconstructed from only the two event frames.

`reporting/aggregation.py` validates planned identities and solve-to-setup
links before deriving costs. Planned RHS membership is counted by
`(dataset, matrix_id)` before attempts are joined:

Each name below follows the cost vocabulary ("Cost vocabulary" under "Benchmarking statistics"):

```text
online_s                    = setup_s + solve_s                       (one pair)
online_amortized_s          = setup_s / full_matrix_planned_rhs_count + solve_s
matrix_setup_s              = setup_s * group_planned_rhs_count
matrix_setup_amortized_s    = setup_s * group_planned_rhs_count / full_matrix_planned_rhs_count
matrix_online_s             = matrix_setup_s + matrix_solve_s
matrix_online_amortized_s   = matrix_setup_amortized_s + matrix_solve_s
workload_online_s           = fsum(matrix_online_s)
workload_online_amortized_s = fsum(matrix_online_amortized_s)
```

The run loop sets a matrix up once and shares it with its RHS; only the reported numbers charge it
differently. The pair names charge every planned (matrix, RHS) pair of the group its matrix's whole
measured setup, as for a family in which every pair has its own matrix. The `_amortized` names
belong to the multi-RHS path: they charge each pair the setup divided by the matrix's full planned
RHS count, so one matrix setup is charged once even when sibling RHS values belong to different
recipes, and the groups of a matrix add up to one setup. Workload sums use `math.fsum` over
representative event values; warmups and individual repeat samples are never added to them.

`online_s` and `online_amortized_s` of the observation view are defined only for systems that
converged, while workload sums also include the solve time of failed attempts, so the two are
different denominators and are never compared as if they shared one.

`reporting/classification.py` consumes planned tags, setup events, solve
attempts, and a report level. A `ConvergenceSummary` keeps planned, attempted,
and converged counts distinct and reports iteration statistics over converged
attempts only. Explicit per-method planned membership retains an interrupted
method in every recipe/dataset group even when execution never reached that
group's first setup. Every `GroupAggregated` report carries `observations`, the group's rows of the
all-methods observation view (`classify_level` receives the view of the whole workload and keeps the
rows of the group's systems): a `RecipeProfileReport` holds its one recipe's rows, a
`WorkloadMixtureReport` the pooled rows of every recipe it names. The recipe-versus-mixture split
gates which figure kinds apply: a raw-scale aggregate (mean, sum, quantile, convergence factor,
break-even, heatmap, full cost) needs one recipe on one matrix set, because pooled it would depend
on the mixing weights, while the scale-free ECDFs, performance profiles, pairings and speed ratios
are also computed on a mixture's pooled `observations` (every function is keyed by
`(dataset, system_id)`, and system ids are unique per comparison, so recipes cannot collide). Failed attempts keep their measured time in the observation frame and in
workload totals, and every per-system metric excludes them through `select`.

## Observation view and metric catalog

`reporting/observations.py::observations(method, planned_systems, setup_events, solve_attempts, convergence)`
joins the four stored frames of one method into one row per planned system
(`OBSERVATION_SCHEMA`); `observations_of_methods` concatenates methods, sorted by method,
dataset, matrix and RHS ordinal. The view is computed in memory from the stored parquets and is
never persisted, so it needs no `compare` re-run. The inputs are validated first: a frame of
another method, a duplicated or unplanned system, a solve that contradicts its planned system and
a solve linked to a failed or foreign setup, and a convergence history of another method or of an
unplanned system raise `ValueError`.

| Column | Source |
|---|---|
| `dataset`, `recipe`, `matrix_id`, `system_id`, `rhs_ordinal` | `planned_systems` |
| `method` | the `method` argument (`planned_systems` has no method column) |
| `outcome` | `Outcome` value: `solve_outcome_expr` on the `solve_attempts` row; no row and `setup_events.setup_status = failed` is `setup_failed`; otherwise `not_attempted` |
| `iterations` | `solve_attempts.iterations`; null unless the outcome is `converged` or `unconverged` |
| `solve_s` | `solve_attempts.solve_s`; null without a solve row |
| `setup_s` | `setup_events.setup_s` of the system's `(dataset, matrix_id)`; null without a setup row |
| `planned_rhs` | planned systems of the system's `(dataset, matrix_id)` over every recipe in `planned_systems`, the count the setup is divided by |
| `online_s`, `online_amortized_s` | `setup_s + solve_s` and `setup_s / planned_rhs + solve_s`; null when either term is null |
| `time_per_iteration_s` | `solve_s / iterations` for `converged` and `unconverged` rows with at least one iteration |
| `convergence_factor` | `convergence_factor.py::convergence_factors` of the system's `convergence` rows; null without a stored history, without an iteration in it, or for a zero initial residual |
| `true_residual_rel` | `solve_attempts.true_residual_rel`; null when unmeasured |
| `stopping_threshold_rel` | `true_residual.stopping_threshold_rel(rtol, atol, rhs_norm)` from `planned_systems` and `solve_attempts.rhs_norm`; null without a nonzero measured RHS norm |
| `n_dofs` | `setup_events.n_dofs` of the system's matrix, its row count; null without a setup event |
| `timing_spread` | `(max - min) / median` of `solve_attempts.samples_s`; 0 for one sample, null without a solve row or for a zero median |
| `setup_samples_s`, `solve_samples_s` | `setup_events.samples_s` of the system's matrix and `solve_attempts.samples_s`, every timed repeat of each event, which the two-level bootstrap redraws; null without the event |
| `timing_statistic` | `planned_systems.timing_statistic`, the `TimingStatistic` the row's events were reduced by, which the two-level bootstrap reduces each redraw with |
| `setup_repeat_status`, `solve_repeat_status` | `repeat_status` of the system's setup event and solve attempt (`single`, `unchecked`, `agreed`, `diverged`); null without the event |

Vocabulary. A **timing repeat** is the same operation timed again to cut noise; its samples are
reduced to one representative `setup_s` or `solve_s` and are never summed as separate RHS solves.
A **bootstrap resample** is an in-memory redraw of whole matrices and, for a time, of each drawn matrix's timing repeats. An **RHS system** is one
matrix and one right-hand side. The report uses these time names consistently:

| Name | Value | Status |
|---|---|---|
| **Setup time per matrix** (`setup_s`) | Representative preparation time for one method and matrix, shared by its RHS systems | Measured |
| **Solve-only time per pair** (`solve_s`) | Representative solve time for one RHS after setup; excludes setup and offline work | Measured |
| **Online time per pair** (`online_s`) | Solve-only time plus its matrix's whole setup | Derived, not a separately timed operation |
| **Amortized online time per pair** (`online_amortized_s`) | Solve-only time plus its matrix's setup divided by its full planned RHS count, across recipes | Derived allocation, not a separately timed operation |
| **Solve-only workload sum** (`workload_solve_s`) | Sum of representative solve-only times over the planned pairs, including failed attempts; a pair with no solve adds none | Derived sum; not an end-to-end wall-clock timer |
| **Online workload sum** (`workload_online_s`) | Every planned pair's matrix setup, a failed setup included, plus the solve-only workload sum | Derived sum; not an end-to-end wall-clock timer |
| **Amortized online workload sum** (`workload_online_amortized_s`) | One representative setup per matrix plus the solve-only workload sum; for a report subgroup, its proportional share of each matrix setup | Derived sum; not an end-to-end wall-clock timer |
| **Full cost** (`full_cost_seconds`) | Online workload sum plus known offline generation and fit costs | Derived; unavailable when an applicable offline cost is unknown |

The terms **setup** and **solve** follow the conventional phase split used in multigrid studies;
the setup cost is amortized when a matrix is reused for multiple RHS solves. **Solve-only** states
that setup is excluded; **amortized** marks every quantity that shares a setup over the RHS of its
matrix.
`mean_over_systems` pools selected systems; `mean_over_matrices` averages their per-matrix means.

Notation. Method $p$; matrix $m \in \mathcal{M}$, $K = |\mathcal{M}|$; system $s$ = (matrix, RHS), $m(s)$ its matrix; $r_m$ the planned RHS count of $m$; $\mathcal{S}$ the planned systems, $\mathcal{A}_p \subseteq \mathcal{S}$ attempted systems, $\mathcal{C}_p \subseteq \mathcal{A}_p$ converged systems of $p$; $k_{p,s}$ iterations. $\tau_{p,s,j}$ is the wall time of **timing repeat** $j = 1..R$ of the same solve; $\operatorname{stat}$ is the configured `TimingStatistic` (median default).

$$t^{\mathrm{solve}}_{p,s} = \operatorname{stat}_{j}\,\tau^{\mathrm{solve}}_{p,s,j}, \quad t^{\mathrm{setup}}_{p,m} = \operatorname{stat}_{j}\,\tau^{\mathrm{setup}}_{p,m,j}$$

$$t^{\mathrm{online}}_{p,s} = t^{\mathrm{setup}}_{p,m(s)} + t^{\mathrm{solve}}_{p,s}\ \text{(every pair pays its matrix's whole setup)}, \qquad t^{\mathrm{online,amortized}}_{p,s} = \frac{t^{\mathrm{setup}}_{p,m(s)}}{r_{m(s)}} + t^{\mathrm{solve}}_{p,s}\ \text{(setup shared by the matrix's planned RHS)}$$

$$T^{\mathrm{solve}}_p = \sum_{s \in \mathcal{A}_p} t^{\mathrm{solve}}_{p,s}, \qquad T^{\mathrm{online}}_p = \sum_{s \in \mathcal{S}} t^{\mathrm{setup}}_{p,m(s)} + T^{\mathrm{solve}}_p, \qquad T^{\mathrm{online,amortized}}_p = \sum_{m} t^{\mathrm{setup}}_{p,m} + T^{\mathrm{solve}}_p \quad\text{(workload sums; failed attempts keep their time)}$$

The online workload sum charges the setup per **planned** pair: each pair would need its own setup to be solved alone, so a matrix whose setup failed is still charged that setup once per planned pair. Such pairs have no solve and a null `online_s`, so when a setup fails `workload_online_s` exceeds the sum of the pairs' `online_s`. In a cohort subgroup $r_m$ counts the cohort's planned RHS of $m$, and the amortized sum takes the cohort's proportional share $r_m / r^{\mathrm{all}}_m$ of each matrix's setup, where $r^{\mathrm{all}}_m$ counts the RHS planned for $m$ over every recipe.

$$T^{\mathrm{solve}}_p = \underbrace{\sum_{s \in \mathcal{C}_p} t^{\mathrm{solve}}_{p,s}}_{\texttt{workload\_converged\_solve\_s}} + \underbrace{\sum_{s \in \mathcal{A}_p \setminus \mathcal{C}_p} t^{\mathrm{solve}}_{p,s}}_{\texttt{workload\_failed\_solve\_s}}$$

A `MethodWorkloadSummary` stores `workload_setup_s`, `workload_setup_amortized_s`, `workload_solve_s`,
`workload_failed_solve_s`, `workload_online_s` and `workload_online_amortized_s`, and derives
`workload_converged_solve_s`; the setup sums are not split by outcome, since one setup per matrix
serves all its RHS.

A mean of $t^{\mathrm{online,amortized}}$ over converged systems is **not** $T^{\mathrm{online,amortized}}_p/|\mathcal{S}|$: a failed system's setup share is simply missing.

**Populations** for a metric $x$ defined on a set $\mathcal{D}_x$ of outcomes: $\mathcal{P}^{\mathrm{own}}_p = \{ s : \mathrm{outcome}_{p,s} \in \mathcal{D}_x \}$ and $\mathcal{P}^{\mathrm{common}} = \bigcap_{p'} \mathcal{P}^{\mathrm{own}}_{p'}$; $\mathcal{P}_{p,m}$ = its systems on matrix $m$, $\mathcal{M}_{\mathcal{P}} = \{ m : \mathcal{P}_{p,m} \neq \emptyset \}$. `Population.OWN` and `Population.COMMON` select them.

**Two means, never called just "mean":**

$$\bar{x}^{\mathrm{sys}}_p = \frac{1}{|\mathcal{P}_p|} \sum_{s \in \mathcal{P}_p} x_{p,s}\ \text{(crude pooled)}, \qquad \bar{x}^{\mathrm{mat}}_p = \frac{1}{|\mathcal{M}_{\mathcal{P}}|} \sum_{m \in \mathcal{M}_{\mathcal{P}}} \frac{1}{|\mathcal{P}_{p,m}|} \sum_{s \in \mathcal{P}_{p,m}} x_{p,s}\ \text{(every matrix weighs the same)}$$

**Quantiles** (linear interpolation, the numpy/polars default, which is also what seaborn's box draws), $h = (n-1)\alpha + 1$: $q_\alpha = x_{(\lfloor h \rfloor)} + (h - \lfloor h \rfloor)(x_{(\lfloor h \rfloor + 1)} - x_{(\lfloor h \rfloor)})$. Box = $q_{0.25}, q_{0.5}, q_{0.75}$; whiskers reach the most extreme system within $[q_{0.05}, q_{0.95}]$.

**Matrix-cluster bootstrap interval** (reads stored values only; $B$ = `BOOTSTRAP_RESAMPLES`, $\alpha = 1 -$ `CONFIDENCE_LEVEL`). For resample $b = 1..B$ draw $m^{(b)}_1..m^{(b)}_{K'}$ uniformly with replacement from $\mathcal{M}_{\mathcal{P}}$, $K' = |\mathcal{M}_{\mathcal{P}}|$, and recompute the bar's statistic:

$$\bar{x}^{\mathrm{sys},(b)} = \frac{\sum_{i}\sum_{s \in \mathcal{P}_{p,m^{(b)}_i}} x_{p,s}}{\sum_{i} |\mathcal{P}_{p,m^{(b)}_i}|}, \quad \bar{x}^{\mathrm{mat},(b)} = \frac{1}{K'}\sum_{i} \frac{1}{|\mathcal{P}_{p,m^{(b)}_i}|}\sum_{s \in \mathcal{P}_{p,m^{(b)}_i}} x_{p,s}, \quad \mathrm{CI} = [q_{\alpha/2}, q_{1-\alpha/2}]\ \text{of}\ \{\bar{x}^{(b)}\}_{b=1}^{B}$$

Seeded with `DEFAULT_RANDOM_SEED`; `None` if $K' <$ `MIN_INTERVAL_MATRICES` (5): a percentile bootstrap undercovers below about ten clusters, and two matrices give only three distinct resamples, so a single-matrix or few-matrix case gets descriptive distributions and no interval; a matrix with no system in the population is dropped. Nothing about the solves is recomputed: it resamples stored per-system values, grouped by matrix, because RHS of one matrix share it and the effective sample size is $K$. `benchmarking/uncertainty.py::matrix_cluster_interval` computes it for `ClusterStatistic.MEAN_OVER_SYSTEMS`, `MEAN_OVER_MATRICES` and `MEDIAN`; it is the interval of the metrics that are deterministic per pair (iterations, convergence factor).

**Two-level bootstrap interval** (every metric in seconds: the means of the times, the speed ratio). A time is $x_{p,s} = a_{p,s}\,t^{\mathrm{setup}}_{p,m(s)} + b_{p,s}\,t^{\mathrm{solve}}_{p,s}$, each $t$ the configured `TimingStatistic` of its event's $R$ stored timing repeats $	au_{\cdot,j}$ (`setup_samples_s`, `solve_samples_s` of the observation view), with $(a, b)$ = $(0, 1)$ for `solve_s`, $(1, 1)$ for `online_s`, $(1/r_{m(s)}, 1)$ for `online_amortized_s`, $(1, 0)$ for `setup_s` and $(0, 1/k_{p,s})$ for `time_per_iteration_s` (`reporting/timed_values.py::timing_of`). Each resample (a) draws matrices as above, (b) inside each drawn matrix redraws the $R$ repeats of every event with replacement, its setup once for all its RHS, and reduces them by the event's `TimingStatistic` (the observation view's `timing_statistic`, from the planned system), and (c) recomputes the values and then the statistic; a speed ratio redraws both methods' events of the matrix. An event with $R = 1$ has nothing to redraw, and with no spread in any event the interval equals the matrix-cluster one. It covers matrix-to-matrix variability and timing noise; the inner reduction is the statistic the stored point was reduced by, so the interval is for the same estimator as the point. `benchmarking/uncertainty.py::two_level_interval` computes it from `TimedCluster`s built by `reporting/timed_values.py`.

**Time per iteration** (per system with a real iteration count $k \ge 1$; `UNCONVERGED` runs count because time and iterations are both real and a rate is not censored; `SOLVER_ERROR` and setup failures do not): $\theta_{p,s} = t^{\mathrm{solve}}_{p,s} / k_{p,s}$. It isolates per-iteration cost (preconditioner application, flexible-CG overhead) from numerical effectiveness; fixed per-solve overhead inflates $\theta$ when $k$ is small, which is why a figure's bar is the ratio of sums $\Theta_p$ (`time_per_iteration_summary`, below) and the per-system $\theta_{p,s}$ are drawn only as points.

**Convergence factor** (per converged system with a stored residual history): the stored `convergence` frame holds the relative residual norm $\hat{r}_{p,s,j} = \|r_j\| / \|b\|$ as the solver recorded it during the solve (`residual_rel`) at iterations $j = 0..J_{p,s}$, $j = 0$ the initial residual and $J_{p,s}$ the last stored iteration. $\gamma_{p,s} = (\hat{r}_{p,s,J} / \hat{r}_{p,s,0})^{1/J_{p,s}}$ is the geometric mean of the per-iteration reductions, so $\gamma < 1$ and smaller is faster; it is the same however the reduction was spread over the iterations, and a zero final residual gives 0. It is undefined for $J = 0$ and for a zero initial residual (a zero right-hand side). Only `CONVERGED` systems enter: an `UNCONVERGED` history stopped where the cap or a breakdown cut it, so its factor does not describe a solve that reached the tolerance, and the figure states $k/n$ so the excluded systems stay visible. The history is read in memory from `convergence.parquet` into the observation view; no stored schema changes.

`reporting/metrics.py::METRICS` is the catalog; its labels and formulas are the single source and this table repeats them verbatim. The failure rule is the `defined_on` column: a system whose outcome is outside it has no value for the metric and is excluded from every mean, quantile and interval, never counted as zero and never given the iteration cap.

| `MetricId` | Label | Observation unit | Defined on | Formula |
|---|---|---|---|---|
| `ITERATIONS` | iterations to converge | system | `converged` | $k_{p,s},\quad s \in \mathcal{C}_p$ |
| `SOLVE_S` | solve-only time per system [s] | system | `converged` | $t^{\mathrm{solve}}_{p,s} = \operatorname{stat}_{j}\,\tau^{\mathrm{solve}}_{p,s,j}$ |
| `ONLINE_S` | online time per pair (setup + solve) [s] | system | `converged` | $t^{\mathrm{online}}_{p,s} = t^{\mathrm{setup}}_{p,m(s)} + t^{\mathrm{solve}}_{p,s}$ |
| `ONLINE_AMORTIZED_S` | amortized online time per pair (setup shared by the RHS of its matrix) [s] | system | `converged` | $t^{\mathrm{online,amortized}}_{p,s} = \frac{t^{\mathrm{setup}}_{p,m(s)}}{r_{m(s)}} + t^{\mathrm{solve}}_{p,s}$ |
| `SETUP_S` | setup time per matrix [s] | matrix (one value per method, dataset, matrix) | `converged`, `unconverged`, `solver_error` (the setup completed) | $t^{\mathrm{setup}}_{p,m} = \operatorname{stat}_{j}\,\tau^{\mathrm{setup}}_{p,m,j}$ |
| `TIME_PER_ITERATION_S` | time per iteration [s] | system | `converged`, `unconverged` | $\theta_{p,s} = \frac{t^{\mathrm{solve}}_{p,s}}{k_{p,s}}$ |
| `CONVERGENCE_FACTOR` | residual reduction factor per iteration | system | `converged` | $\gamma_{p,s} = \left(\frac{\hat{r}_{p,s,J}}{\hat{r}_{p,s,0}}\right)^{1/J_{p,s}},\quad s \in \mathcal{C}_p$ |

`reporting/summary.py` applies the rule in one place. `select(obs, metric, population)` keeps the
rows on which the metric is defined (one row per matrix for a matrix metric); `Population.COMMON`
keeps only systems, or matrices, defined for every method present in `obs`, so a method with no
defined unit empties it. `summarize(obs, metric, population)` gives one `SUMMARY_SCHEMA` row per
method: `n_planned` and `n_defined` count the metric's observation units, `n_matrices` the matrices
with a defined unit, and `n_unconverged`, `n_solver_error`, `n_setup_failed`, `n_not_attempted`
always count systems, whichever the metric's unit. A method with no defined unit has
`n_defined = 0` and null statistics, never 0. `mean_over_systems_ci_*` and
`mean_over_matrices_ci_*` are the 95% bootstrap interval (two-level for a time, matrix-cluster otherwise), null below `MIN_INTERVAL_MATRICES` matrices.
`time_per_iteration_summary(obs, population)` gives one `RATIO_OF_SUMS_SCHEMA` row per method
(`n_planned`, `n_defined`, `n_matrices` as above, `solve_s_sum`, `iterations_sum`,
`ratio_of_sums`) over the systems `select` keeps for `TIME_PER_ITERATION_S`:
$\Theta_p = \sum_{s \in \mathcal{P}_p} t^{\mathrm{solve}}_{p,s} / \sum_{s \in \mathcal{P}_p} k_{p,s}$,
which weighs every iteration the same, unlike the mean of $\theta_{p,s}$ that lets many short solves
(whose fixed per-solve overhead inflates their rate) outvote a few long ones; the sums and ratio are
null when the method has no such system.
`reporting/cohorts.py::by_cohort(obs, statistic, schema=...)` labels any per-method statistic by
RHS recipe: one block of `statistic`'s rows per recipe of `obs` (each computed on that recipe's
systems only, so `Population.COMMON` is taken within the recipe), behind a leading `cohort` column
holding the recipe's lossless key. It is drawn only at the matrix-set-and-RHS-type level, so a
stored table holds one block, and `single_cohort` rejects a table holding several. `Cohort`
(`WholeGroup | MixtureCohort`) says whether a figure draws one class or pools a mixture level's
systems, and `mixture_label` is how a pooled figure names what it pools ("equal-weight mixture
of …" for several recipes, "pooled over k matrix sets" for one recipe over several sets, both
joined by "; " for several of each; each pair counts once). `pools_a_mixture` is the one rule:
one recipe over one matrix set is a class, never reported as a mixture. `COHORT_SUMMARY_SCHEMA` and
`COHORT_RATIO_OF_SUMS_SCHEMA` are `cohort_schema` of `SUMMARY_SCHEMA` and `RATIO_OF_SUMS_SCHEMA`.
`reporting/matrix_breakdown.py::matrix_breakdown(obs, metric)` keeps each matrix apart: one
`MATRIX_BREAKDOWN_SCHEMA` row per method and planned matrix (`method`, `metric`, `dataset`,
`matrix_id`, `n_planned` planned RHS of the matrix, `n_defined` RHS that define the metric, `mean`),
sorted by method, dataset and matrix, with
$\bar{x}_{p,m} = \frac{1}{|\mathcal{P}^{\mathrm{own}}_{p,m}|} \sum_{s \in \mathcal{P}^{\mathrm{own}}_{p,m}} x_{p,s}$
over the method's own population on the matrix; `mean` is null, never 0, when no RHS of the matrix
defines the metric. A common population would empty every cell of a matrix on which any method
failed, which is what the breakdown is meant to show. A per-matrix metric (`SETUP_S`) raises
`ValueError`, since it has no RHS to average over.
`timing_noise(obs)` gives the median `timing_spread` per method and
`n_diverged`, its events (each matrix setup once, each solve) whose repeat agreement is
`Diverged` (from the view's `setup_repeat_status` and `solve_repeat_status`; their samples are
kept in every statistic), and
`outcome_counts(obs)` the number of planned systems per method in each `Outcome`
(`OUTCOME_COUNTS_SCHEMA`); figure cards record both. `benchmarking/uncertainty.py::ClusterBootstrap`
(`kind`, a closed `BootstrapKind`: `matrix_cluster_bootstrap` or `two_level_bootstrap`, chosen per
metric by `reporting/timed_values.py::bootstrap_kind_of`; `matrices`; `level`, `resamples`, the last
two defaulting to `CONFIDENCE_LEVEL` and `BOOTSTRAP_RESAMPLES`, the values the intervals resample
with) is what a card states about an interval it draws.

Reproduce a table from the stored parquets of a case config's result directories:

```python
import polars as pl

from neuralls.domain.solver.reporting.metrics import MetricId
from neuralls.domain.solver.reporting.observations import MethodFrames, observations_of_methods
from neuralls.domain.solver.reporting.summary import Population, summarize
from neuralls.platform.reporting.benchmark_events import (
    read_convergence,
    read_setup_events,
    read_solve_attempts,
)

frames = {
    method: MethodFrames(
        planned_systems=pl.read_parquet(directory / "planned_systems.parquet"),
        setup_events=read_setup_events(directory / "setup_events.parquet"),
        solve_attempts=read_solve_attempts(directory / "solve_attempts.parquet"),
        convergence=read_convergence(directory / "convergence.parquet"),
    )
    for method, directory in method_directories.items()
}
table = summarize(observations_of_methods(frames), MetricId.ONLINE_S, Population.COMMON)
```

## Benchmarking statistics

### Cost vocabulary

This table is the single source of every cost name in code, in stored files (`summary.toml`, figure
tables, MLflow metric keys, figure stems) and in the paper; other docs point here. How each quantity is measured is in `measurement-protocol.md`. Each keyword
denotes exactly one measured or derived quantity and means the same wherever it appears. The unit
is a (matrix, RHS) **pair**: $i$ a matrix, $q$ one of its RHS, $n_i$ its planned RHS count.

Name grammar: `[scope_][filter_]stage[_amortized][_statistic]_s`, each slot filled from the rows of
its kind, in that order. A `breakeven_` prefix makes the rest of the name the cost two methods
share at their break-even: without `_s` the name is the count of that break-even, with `_s` the
seconds of that cost at it. A figure stem is a cost name without `_s`, optionally wrapped in a
figure-form prefix and suffix that name what is drawn or its population (`ecdf_`, `paired_`,
`_bars`, `_scatter`, `_own`, ...) and never a quantity. `tests/architecture/test_cost_vocabulary.py`
builds the grammar from this table and checks every cost `MetricId` value, every workload-summary
field, the seconds and break-even columns of the stored workload, break-even, cost-curve and
full-cost tables and every cost-figure stem against it.

| Keyword | Kind | Quantity | Paper symbol |
|---|---|---|---|
| `setup` | stage | Measured wall time to build method m's preconditioner for matrix i. It runs once per matrix. | $s_{m,i}$ |
| `solve` | stage | Measured wall time of the PCG solve of pair (i, q). | $t_{m,i,q}$ |
| `online` | stage | Setup plus solve of one pair: $s_{m,i} + t_{m,i,q}$. | $t^{\mathrm{online}}_{m,i,q}$ |
| `generation` | stage | Dataset generation wall time × the share of snapshot rows in the folds the fit read. | $C^{\mathrm{gen}}_m$ |
| `fit` | stage | Wall-clock time to fit the method's artifact: a POD basis fitted once inside the comparison, or the network training job. | $C^{\mathrm{fit}}_m$ |
| `offline` | stage | `generation + fit` | $C_m$ |
| `full` | stage | `offline + workload_online` | $T_{\mathrm{full},m}$ |
| `amortized` | modifier | The setup term is replaced by its per-RHS share $s_{m,i}/n_i$. It belongs only to the multi-RHS path; the paper never uses it. | (none) |
| (no prefix) | scope | One pair. For `setup`, one matrix; for an offline stage, one method. | |
| `matrix_` | scope | Sum over the pairs of one matrix. | |
| `workload_` | scope | Sum over the planned pairs of a cohort. Every planned pair is charged its matrix's setup, a failed setup included, so `workload_online_s` exceeds the sum of the pairs' `online_s` when a setup fails. | $T_{x,m}$ |
| `dataset_` | scope | Whole dataset before the fold share (generation only). | |
| `reference_` | scope | The reference method's value of the rest of the name. | |
| `failed_` | filter | Restricted to pairs that did not converge. | |
| `converged_` | filter | Restricted to pairs that converged. | |
| `_mean` | statistic | Mean over the pairs of the population (over the matrices for `setup`). | $\overline T_{x,m}$ |
| `breakeven_<stage>` | derived | The count at which method m's `<stage>` cost equals method h's. | $N^\star$ |

So `matrix_online_s` $= n_i s_i + \sum_q t_{iq}$ and `matrix_online_amortized_s` $= s_i + \sum_q t_{iq}$
(over a whole matrix), `breakeven_online_amortized` is the multi-RHS count $n^*$ of RHS per
matrix and `breakeven_matrix_online_amortized_s` is `matrix_online_amortized_s` at $n^*$, equal for
both methods. `standalone`, `allocated`, `total` (as a cost), `training` (as a cost stage) and `time` as a
figure-stem word naming a stage are not cost names.

Where the numbers come from: `generation` is `HISTORICAL` (the timing its dataset's generation
kept), charged by the report from that timing and the pinned split, never by compare; a trained
model's `fit` is `HISTORICAL` too (its `train-*` stage's wall time, from the fit record), stored by
compare as the method's fit stage; a fit inside the comparison, `setup` and `solve` are `MEASURED` (`measurement-protocol.md`) and stored by
compare in the method's result directory; `offline` is `OfflineStages.combined()`
and `full` is `full_cost_seconds`, derived and never stored.

A stage that does not apply to a method (a classical method has neither offline stage) is
`NotApplicable` and adds nothing. A stage that applies but has no recorded number is `Unavailable` and is never read as
zero: the full cost is then `OfflineUnavailable`, which carries only the online seconds, and the
full-cost breakdown figure states that the full cost is unknown. Offline cost is paid once and online
cost once per workload, so a full cost names the workload it covers and neither is amortized into the
other.

The fit is not setup: a POD basis is fitted once per method before its timed setups, and each
setup only forms the transfer and coarse matrix from it. `OfflineStages.fit_origin()` states where a
method's fit happened without a stored field, from the fit stage's provenance: `InlineFit` for a
`MeasuredFit` (inside the comparison) or an `Unavailable` one (an inline fit that failed before any
timed run), `FitJob` for a `Known` (always `HISTORICAL`: a trained model's fit-record wall time),
`NoFit` when no fit stage applies. What each fit and setup
timer includes and excludes is in `measurement-protocol.md`.
**Online time per pair** is solve time plus that matrix's measured setup.

The **success rate** is converged attempts divided by planned RHS systems;
failures remain in the denominator and are never assigned a penalty time. An
**empirical cumulative distribution function (ECDF)** shows the fraction of
planned systems solved within an absolute time budget. A **Dolan--Moré
performance profile** instead shows the fraction within a factor of the
fastest method on each system. Both are scale-free per-pair views, so they are also drawn pooled
over a mixture level, labelled by what it pools (`mixture_label`); raw-scale aggregates are
drawn only for one recipe on one matrix set.

Every planned system ends in exactly one **outcome** (`reporting/observations.py::Outcome`).
`solve_outcome` / `solve_outcome_expr` derive it from the stored `solve_status` and
`residual_status` columns, never from an iteration count (zero iterations is a valid count for a
solved zero right-hand side and for `max_iterations = 0`). `decode_solve_frame` rejects
rows that contradict the derivation: a failed solve with an unmeasured residual must store 0
iterations, and a measured residual needs a nonzero right-hand side.

| Outcome | What happened | Stored | Measured time kept | Iteration count |
|---|---|---|---|---|
| `CONVERGED` | tolerance reached (a zero right-hand side converges unmeasured) | `solve_status = converged` | solve time | real |
| `UNCONVERGED` | the solver returned an iterate that missed the tolerance (iteration cap reached, or a solver-flagged breakdown that still returned a finite iterate; breakdown is not stored) | `failed` + `residual_status = measured` | full solve time | real: where the solver stopped; when the cap was hit, a lower bound on the iterations needed |
| `SOLVER_ERROR` | the solver raised, or returned a non-finite iterate (or one whose true residual is non-finite) | `failed` + `residual_status = unmeasured` | time until the error, or the full solve time for a non-finite iterate | none (stored as 0, not a count); a non-finite iterate keeps the real count in the failure reason (`non-finite iterate after 37 iterations`) |
| `SETUP_FAILED` | matrix setup raised; no right-hand side of that matrix ran | failed setup event, no solve row | setup time until the error | none |
| `NOT_ATTEMPTED` | planned, never run | planned system only, no solve row, no failed setup | none | none |

`SETUP_FAILED` and `NOT_ATTEMPTED` have no solve row, so the join of planned systems with setup
events decides them; the solve-row derivation covers the first three.

A **paired time** comparison uses the same matrix/RHS system for a configured
reference and method. Its **speed ratio** is reference time divided by method
time, so values above one favor the method. Pair counts retain both-solved,
reference-only, and method-only failures. Uncertainty resamples whole
**(dataset, matrix) clusters**, preserving dependence among sibling RHS
observations.
The reference is always the explicitly configured
`reference_preconditioner`; no observed result may select a fallback. If the
reference is absent or unavailable, paired ratios are omitted.

These are deterministic heterogeneous systems, not repeated COCO-style
restarts of one stochastic problem, so ordinary benchmark sweeps do not have
a meaningful expected running time (ERT). ERT would be appropriate only for
a separately designed restart experiment with a specified success
distribution and stopping rule.

`domain/benchmarking/` provides, all over the observation frame as polars frames:

- Dolan–Moré performance profiles (`performance_series`) and absolute ECDFs (`ecdf_series`) that
  retain failures in their denominators (`profiles.py`);
- paired reference/method systems (`paired_systems`), their per-system ratios (`speed_ratios`),
  the speed-ratio summary using only positive-value both-solved systems while retaining all
  both-solved, reference-only, and method-only counts (`speed_ratio_summary`), and `break_even`
  (`paired.py`), with its cumulative-cost curves (`break_even_curves`, `cost_curves.py`);
- the offline break-even count $N^\star$ of every method pair (`breakeven_full`,
  `breakeven_full.py`);
- `reference_among_methods`, which turns the configured `ReferenceSelection` into the reference
  name a group can be compared to;
- percentile intervals that resample whole `(dataset, matrix_id)` clusters with
  every sibling RHS observation (`uncertainty.py`); paired Wilcoxon p-values are not reported;
- the reference selection types and `resolve_reference_selection`, the state of the configured
  reference (`ReferenceSetting`) on one system given the methods whose completed result planned
  it and the methods whose result records a failure (`selection.py`); an unavailable reference
  carries its cause, `ReferenceFailed(exception_type, reason)` or `ReferenceNotRun`.

They are described under "Profiles, paired comparisons and break-even over the observation view".

Performance profiles normalize by the fastest method on each problem. A
failed attempt remains censored rather than receiving a penalty time, and
all-failed systems remain in every profile denominator. Paired
comparisons require a `ConfiguredReference`; `NoReferenceConfigured` and
`ReferenceUnavailable` produce no ratios, and no observed outcome can select a
fallback reference.

### Profiles, paired comparisons and break-even over the observation view

These functions read the observation frame and take a `MetricId` with one value per system
(`ITERATIONS`, `SOLVE_S`, `ONLINE_S`, `ONLINE_AMORTIZED_S`, `TIME_PER_ITERATION_S`, `CONVERGENCE_FACTOR`); a per-matrix metric
raises `ValueError`. The failure rule is `select`'s, so "solved" means the metric is defined on the
system's outcome.

`ecdf_series(obs, metric)` and `performance_series(obs, metric)` return a `ProfileSeries`:
`frame` has `PROFILE_SERIES_SCHEMA` (`method, x, fraction, n_planned, n_solved`), one row per solved
system, ascending in `x`, with `fraction` the number of solved systems of the method with value at
most `x` divided by `n_planned`, so a curve ends at `n_solved / n_planned` and ties share the
fraction of the whole tie. `planned` has `PLANNED_SCHEMA` (`method, n_planned, n_solved`), one row
per method of `obs`: a method that solved nothing has no curve row and is still counted there.
The ECDF `x` is the metric value (absolute budget, independent of the other methods). The
performance-profile `x` is the Dolan-More ratio $\rho_{p,s} = x_{p,s} / \min_{p'} x_{p',s}$ with
the minimum over the methods that solved $s$; an unsolved system stays in the denominator.

A system whose best value is 0 (a solve at the initial guess takes 0 iterations, a time can be 0)
has no ratio for any method. It is dropped from numerator and denominator of every method and
counted in `ProfileSeries.n_excluded_zero_best`; leaving it in the denominators would lower every
method's plateau by a system nobody failed on, which reads as failures. The ECDF keeps such a
system, since an absolute budget of 0 is meaningful.

`paired_systems(obs, reference, metric)` has `PAIRED_SCHEMA` (`method, system_id, dataset,
matrix_id, pair_kind, reference_value, method_value`): for each non-reference method, one row per
system planned for both where at least one side has a value. `pair_kind` is a `PairKind`: `both`,
`method_only` (no `reference_value`) or `reference_only` (no `method_value`). A system neither side
solved has no row. `speed_ratio_summary(obs, reference, metric, seed=...)` has
`SPEED_RATIO_SCHEMA`, one row per non-reference method:

| Column | Meaning |
|---|---|
| `n_systems_both_solved` | `both` rows, including those with a zero value |
| `n_ratio` | `both` rows with both values positive, the systems a ratio $x_{\mathrm{ref},s} / x_{p,s}$ exists for; a zero value makes it undefined, never infinite |
| `n_matrices` | distinct `(dataset, matrix_id)` among the ratio rows: the cluster count the interval rests on, since sibling RHS share a matrix and `n_ratio` overstates the effective sample size |
| `n_reference_only`, `n_method_only` | one-sided systems |
| `median_ratio`, `ci_low`, `ci_high` | median ratio (above 1 favours the method) and its bootstrap interval (two-level for a time, matrix-cluster otherwise); null without a ratio, interval null below `MIN_INTERVAL_MATRICES` matrices |

`speed_ratios(paired)` lists the per-system ratios behind the summary (`method`, `dataset`,
`matrix_id`, `system_id`, `ratio`), so a ratio CDF and the summary count the same systems. Reports
compare methods to the configured reference on `REFERENCE_METRIC` (`ONLINE_S`, online time per
pair); the paired scatter and the speed-ratio CDF also draw an `_amortized` variant; `reference_among_methods(obs, selection)` gives the reference name only for a
`ConfiguredReference` whose method has systems in the group.

`break_even(obs, reference)`, the multi-RHS `breakeven_online_amortized` count, has `BREAK_EVEN_SCHEMA` (`method, setup_mean_s,
reference_setup_mean_s, solve_mean_s, reference_solve_mean_s, breakeven_online_amortized`). The means are over
the population common to the pair alone: `SETUP_S` over the matrices both set up, `SOLVE_S` over
the systems both solved. Against the reference, on those populations,
$C_p(n) = \bar{t}^{\mathrm{setup}}_p + n\,\bar{t}^{\mathrm{solve},\mathrm{sys}}_p$ and

$$n^{*} = \frac{\bar{t}^{\mathrm{setup}}_p - \bar{t}^{\mathrm{setup}}_{\mathrm{ref}}}{\bar{t}^{\mathrm{solve},\mathrm{sys}}_{\mathrm{ref}} - \bar{t}^{\mathrm{solve},\mathrm{sys}}_p}$$

defined only when the denominator is positive. The projection covers online cost only
(setup and solve): it omits generation and fit, so it is not a full-cost break-even, and it
needs an explicit configured reference (no checked-in case configures one). The offline-plus-online
full cost is the separate `full_cost_breakdown` figure. Otherwise `breakeven_online_amortized` is null (the method is
not faster per RHS and never breaks even). With a positive denominator and a setup no dearer than
the reference's, `breakeven_online_amortized` is 0.0: the method never costs more. A pair with no
common unit has null means and a null `breakeven_online_amortized`.

`cost_curves.py::break_even_curves(obs, reference)` samples the two lines whose crossing is $n^*$,
so a break-even figure draws exactly what its table stores. It has `COST_CURVE_SCHEMA` (`method,
side, n_rhs, matrix_online_amortized_s, break_even, breakeven_online_amortized,
breakeven_matrix_online_amortized_s`): one row per compared method, `side` (`CostSide`: `method` or
`reference`) and $n = 1..N$, with $C(n)$, the online amortized cost of one matrix with $n$ RHS, in
`matrix_online_amortized_s` from that
pair's `break_even` means. $N$ is the largest planned RHS count of a matrix (`planned_rhs`),
extended to $\lceil n^* \rceil$ of the furthest break-even count but not beyond
`BREAK_EVEN_HORIZON_LIMIT` (1000), since a near-zero per-RHS saving puts $n^*$ arbitrarily far
out. `break_even` holds a `BreakEvenState` repeated on every row of a method: `breaks_even`
(`breakeven_online_amortized` is $n^*$ and `breakeven_matrix_online_amortized_s` $C_p(n^*)$),
`never` (not faster per RHS; both null) or `no_common_systems` (a mean is null, so
`matrix_online_amortized_s` is null too).

`domain/benchmarking/scaling.py` follows each method across experiments of different system size.
A point is one experiment and a series one method on one class of right-hand sides,
`SeriesKey(identity, recipe)`: a `MethodIdentity` and a `RecipeKey`. `size_point(systems, methods,
offline)` takes an experiment's systems view (`SYSTEMS_SCHEMA`), each method's `MethodIdentity`
and its whole offline `StageCost` and returns a `SizePoint(systems, methods, offline, matrix_set,
n_dofs)` or, as data, the `PointDefect` that makes it none: `NoCompletedMethod` (no system),
`NotHeldOut(systems)` (a system whose matrix a fit could have read), `MixedMatrixSets(matrix_sets)`,
`MixedSizes(sizes)` (not exactly one `n_dofs`) or `SharedIdentity(methods)` (two methods with one
identity); a method without an identity is `MissingMethodPresentationError`. So a point holds
held-out systems of exactly one matrix set and one size. `scaling_series(points)` numbers the
series in order of first appearance (point, then method name, then recipe key) and returns
`ScalingSeries(keys, sizes, frame)`, `sizes` the size of each point and the frame
(`SERIES_SCHEMA`) holding `summarize(..., Population.OWN)` of `SCALING_METRICS` (`iterations`,
`setup_s`, `solve_s`, `online_s`) per series and point with `series`, `rhs_class` (the recipe
key), `point`, `matrix_set` and `n_dofs`. Each class is summarized on its own systems and never pooled with another, since a
mean over several classes would depend on how many systems each contributes; a class a point's
experiment does not hold has no row there. Matching is strict, so a method present at one size
is a one-point series. `loglog_slope(sizes, values)` is the least-squares slope of $\log y$ on
$\log n$, a `LineFit`: `Fitted(slope)`, `TooFewPoints()` below two distinct sizes, or
`NonPositive(value)`. `series_slopes(series)` gives a `SeriesSlope(series, recipe, metric, fit,
n_sizes)` per series and metric, `n_sizes` the distinct sizes where the series has a value and
`fit` a `Slope`: `IncompletePoints(points)`, each an `IncompletePoint(point, n_planned,
n_defined)`, when a row of the series has `n_defined < n_planned` (`incomplete_point()`), since a
mean over the systems that converged is over another subset at each size and a line through
such means follows the subsets; else the `LineFit` of `mean_over_systems` over the points where
the series has a value. A point that holds the series' class and no row of the series is a
`MissingPoint(point, reason)` of `ScalingSeries.missing`, its `AbsenceReason` `method_failed` (the
point's report lists the method as failed) or `method_not_run` (it lists no result of it on the
class: not declared, or without a result, which a report cannot tell apart); a line fitted over
the sizes left is `FittedWithMissingPoints(slope)`, never `Fitted`, so a method that cannot run
at a size stays drawable and its slope is not read as one over every size.
`slopes_table(slopes, series)` stores them (`SLOPES_SCHEMA`: `series`, `rhs_class`, `metric`,
`slope_status` a `SlopeStatus`, `slope`, `n_sizes`, `incomplete_points`, a list of structs set
for `incomplete_points` only, and `missing_points`, a list of `{point, reason}` set whatever the
status; from `slope_fields` and `missing_point_fields`). The series and break-even tables state
`rhs_class` and the point's `matrix_set`; differing planned counts between sizes show in each
series row's `n_planned` and in the card's per-point `n_systems`. `power_law(sizes, exponent,
through=)` is $C n^p$ through one point, the reference a figure draws with `LINEAR_EXPONENT` (1,
work proportional to $n$). `scaling_breakeven(points, series)` is `breakeven_full` of each
right-hand-side class of each point, over its own systems, with `point`, `rhs_class`,
`matrix_set`, `n_dofs`, `series` and `reference_series` (`BREAKEVEN_SCHEMA`). A point is named by its position among the
analysis's points.

`breakeven_full.py::breakeven_full(obs, offline)` is the offline break-even count $N^\star$, the
`breakeven_full` of the cost vocabulary, in pairs: the pair count at which two methods' full
costs $C_m + N\,\bar t^{\mathrm{online}}_m$ and $C_h + N\,\bar t^{\mathrm{online}}_h$ are equal. It
needs no configured reference. `offline` maps each method to its whole offline cost as one
`StageCost` (`models/cost.py::combined_offline` of the methods' `OfflineStages`, or the `offline`
table a report's `methods.toml` lists, so an analysis over reports calls it without a stage
breakdown): for every method $m$ whose cost is `Known`
(generation plus fit, $C_m$) and every other method $h$ of the group whose cost is `Known` or
`NotApplicable` ($C_h = 0$, a classical method), it takes the pairs both converged and

$$N^\star_{m,h} = \frac{\Delta C}{D}, \qquad \Delta C = C_m - C_h,\quad
D = \bar t^{\mathrm{online}}_h - \bar t^{\mathrm{online}}_m,$$

with $\bar t^{\mathrm{online}}$ the mean pair `online_s` (each pair charged its matrix's whole
setup) over that population. An unavailable or missing offline cost is never read as zero: such a
method has no row in either role. A method whose cost does not apply has no row as $m$, since its
rows would mirror those holding it as $h$; two methods with known costs appear in both
orientations, which are consistent mirrors (the formula is antisymmetric). The signs of $D$ and
$\Delta C$ give a closed state (`BreaksEven | AlwaysCheaper | CheaperUntil | Never` in the domain,
`FullBreakEvenState` in the table):

| $D$ | $\Delta C$ | `break_even` | `breakeven_full` |
|---|---|---|---|
| $> 0$ | $> 0$ | `breaks_even`: $m$ cheaper from $N^\star$ pairs on | $N^\star$ |
| $> 0$ | $\le 0$ | `always_cheaper` | null |
| $= 0$ | $< 0$ | `always_cheaper` | null |
| $< 0$ | $< 0$ | `cheaper_until`: $m$ cheaper only below $N^\star$ pairs | $N^\star$ |
| $\le 0$ | $\ge 0$ | `never` | null |

plus `no_common_systems` when the two converged on no pair in common. The count is serial compute
with no worker count: offline generation and online pair solves are both embarrassingly parallel,
so dividing one side by workers would be unfair to the other. The interval is the two-level
bootstrap (matrices, timing repeats) of $D$; $C_m$ and $C_h$ are single measurements and stay
fixed, so $\Delta C$'s sign fixes which count the interval bounds, a monotone function of $D$ whose
percentile interval is the image of $D$'s:

- $\Delta C \ge 0$: the count from which $m$ is cheaper, $F(D) = \Delta C / D$ for $D > 0$ and
  $+\infty$ (never) otherwise, non-increasing, so the bounds are $[F(D_{97.5}), F(D_{2.5})]$;
- $\Delta C < 0$: the count up to which $m$ is cheaper, $U(D) = \Delta C / D$ for $D < 0$ and
  $+\infty$ (always) otherwise, non-decreasing, so the bounds are $[U(D_{2.5}), U(D_{97.5})]$.

A $D$ interval straddling 0 crosses the state boundary and gives an `inf` upper bound (more than
2.5% of resamples never break even, or are always cheaper), rather than dropping those resamples;
no interval below `MIN_INTERVAL_MATRICES` matrices. `BREAKEVEN_FULL_SCHEMA` is `method,
reference_method, offline_s, reference_offline_s, online_mean_s, reference_online_mean_s,
break_even, breakeven_full, ci_low, ci_high, n_pairs, n_matrices`, where `reference_method` is $h$,
not the configured reference, and `reference_offline_s` is $C_h$.

$N^\star$ and $n^*$ answer different questions. $n^*$ (`breakeven_online_amortized`) is per matrix:
how many RHS of one matrix share one setup before a dearer setup pays off, with no offline cost.
$N^\star$ (`breakeven_full`) is per method artifact: how many pairs, each charged its own setup,
pay off the generation and fit.

## Diagnostic solver results

`CGComparisonResult` remains a solver-diagnostic DTO. Its
`solve_time_seconds` is the representative solve-only PCG/FCG measurement;
`setup_cost` copies the full linked matrix setup into every sibling RHS diagnostic result and
must not be summed across them. The canonical setup event is counted once. The result's
`offline_generation_time_seconds` exposes available historical generation
cost separately. It does not aggregate generation, setup, and solve into an
online sum; setup-aware aggregate reporting derives sums only from linked
benchmark events.

Per-iteration residual and energy-error histories, timing samples, and memory
diagnostics remain available for artifacts and single-run plots. Workload
ranking uses complete event summaries.

Three different residual numbers exist and none replaces another. The solver's
stopping test and `SolveConverged.final_relative_residual` use its recursive estimate.
`SolveAttempt.residual` (`MeasuredResidual`/`UnmeasuredResidual`) is `||b - A x||/||b||`
recomputed from the returned solution after the timed region (`true_residual.measure_residual`);
it never changes how a solve is classified, and it is unmeasured when the solver raised or the
right-hand side is zero. `measure_residual` returns `NonFiniteResidual` for a non-finite iterate or
a residual that overflows; `solve_system` then records the solve as a failed one with an
unmeasured residual, no histories and no energy-error second solve, instead of storing a NaN. `SolveAttempt.exact_reference` (`ExactSolutionSolved` with the
reference solution's achieved residual, or `ExactSolutionUnavailable` with the reason) records
the direct solve that supplies `x_exact`. An exact energy-error history exists only when
that reference solved, and it always comes from the second, untimed diagnostic solve, because
the timed solve never receives `x_exact`. `true_residual.stopping_threshold_rel` gives the level
at which the solver stops (`max(rtol, atol/||b||)`, taken from torchalg's own criterion).

## Presentation planning

`GroupPresentation` lives in `models/group_presentation.py` (it shares no name with the shared presentation modules) and carries a typed `scope` (`models/figure_scope.py`: `RecipeScope | DatasetScope | AllDatasetsScope`, plus `MethodScope` for method figures) that sinks render. Dataset, recipe, and system scopes explicitly say "Comparison matrix set"; the pooled scope says "All comparison matrix sets". Method scopes render the method alone. A `RecipeScope`, a `SystemTag`, a `SolveAttempt` and the report labels hold the typed `RhsRecipe` (`shared/rhs_recipe.py`), whose machine key is the event frames' `recipe` column and the recipe segment of a group id; `PreconditionerPlotStyle` carries the method's `PreparedMethodPresentation` with family and colour key, never text.

Presentation planning (`prepare_presentations`, `reduce_realized_facts`) lives in `domain/presentation/planner.py` (see its README). `GroupPresentation.methods` carries a `GroupMethodPresentation` for each method that has systems in that group: its prepared presentation plus the realized facts invariant over the method's systems in the group (only facts that `is_compact_by_policy` accepts join the compact view). A realized fact is invariant only if every system of the method in the group was realized and they agree, so a group containing a system whose setup failed states none.

## Boundary rule

`BenchmarkMethodSink` is the narrow persistence port for a completed method
workload. Its domain-owned `MethodWorkload` payload carries the validated
method configuration and diagnostics as required data alongside canonical
events; the port
accepts only `(workload, summary)` through `record_method`, and an implementation writes into the
one method result it is bound to (`platform/reporting/result_directory.py::FileBenchmarkMethodSink`,
a result directory); the caller chooses where that is. Metric calls are forbidden during event
emission.

Composition maps typed configuration and loaded tensors to `torchalg` runtime
objects. Platform code persists and plots returned domain payloads. Domain code
does not parse TOML, open MLflow runs, resolve filesystem layout, or write
artifacts.

## Stage costs

`models/cost.py::StageCost` is a closed sum for the cost of one offline stage:
`NotApplicable` (the method has no such stage; reads as zero in sums and plots),
`Known(wall_time_seconds, peak_memory_bytes, provenance)` (`MEASURED` or `HISTORICAL`), and
`Unavailable(reason)` (the cost applies but was never recorded; it carries no number, so it is never
read as zero). The fit stage is a `FitStage`: any `StageCost`, or a `MeasuredFit(cost, samples_seconds, device)` for a POD fit timed inside the comparison, whose `Known` `MEASURED` cost is the policy's statistic over the raw repeat `samples_seconds` on `device` (`OfflineStages.fit_stage()` reads it as that plain `Known`). A measured fit is only ever a `MeasuredFit`: a bare `Known` in the fit stage is a training run's `HISTORICAL` cost, and the codec refuses to encode one that is `MEASURED`. A fit inside the comparison is typed `InlineFitStage` (`NotApplicable`, `MeasuredFit`, or `Unavailable` when it failed before any timed run). The generation stage is a `GenerationCost`: `NotApplicable`, `Unavailable`, or a
`TrainShareOfGeneration(dataset, share)` that keeps the whole dataset's `Known` generation and the
`TrainShare` charged to the artifact: a value in (0, 1], the share of the dataset's rows in the
`FitFolds` of the pinned split the fit read (`train` for a POD fit inside the comparison;
`train_and_validation` for a neural training job, which selects its checkpoint on validation);
`charged()` scales the seconds by the share. No fit reads the test fold, so a recorded generation
is never charged whole. `OfflineStages(generation, fit)` pairs the
two offline stages of a method, `charged_generation()` is the generation as a `StageCost`, and
`OfflineStages.combined()` adds the charged stages into the `offline` cost: seconds sum, peak memory is
the largest, and the result is `Unavailable` when either stage is. Compare stores only the fit
stage: the method's measured fit (`composition/comparison/_method_fit.py::fit_cost`), or for a
method that loads trained models the sum of their fit records' wall times
(`composition/comparison/method_data_origin.py::CheckpointBased.fit_cost`); the report
chooses the generation variant from a validated method data origin
(`composition/comparison/postprocessing/generation_share.py::generation_share`) and pairs the two
(`platform/reporting/stored_benchmark.py::StoredMethod.offline`): a method with nothing fitted has
neither stage, and a fit inside the comparison is charged its measured fit and the train-fold share
of its dataset's generation, which is `Unavailable` without a kept generation timing or a pinned
split with train rows; a trained method is charged its training time and the train-and-validation
share of its training dataset's generation, `Unavailable` when its models were trained on several
datasets or folds.

`models/fit_record.py::FitRecord(wall_time_s, dataset, folds, data_digest, split_digest,
extra_feature_names, checkpoint, tracking)` is what a `train-*` stage writes beside its checkpoint
(`fits/<case>/<config>/<assignment>.toml`, codec `platform/storage/trained_model.py`): the
training's wall time, the dataset and `FitFolds` it read, the digest of the dataset's
arrays (as its manifest records it) and of the pinned `split.json` it read, so data or a split
generated again is told from what the model was fit on, the extra
dataset arrays the network takes, `checkpoint`, the `CheckpointMd5` of the checkpoint the job
wrote (32 lowercase hex digits; `archive_name()` is `<md5>.ckpt`, the archived copy's name under
the archive root), and `tracking`, the run it logged to live (`TrackedRun(uri, run_id)` or
`Untracked`), for viewing only. A field that breaks the record's invariant is
`FitRecordFieldError(reason)`, `reason` an `InvalidFitRecordReason`, the one list of reasons the
record's codec also reports. `FitRecord.fit_cost()` is its `Known` `HISTORICAL` fit
stage. Compare and the report read a trained model's cost and data from it alone, never from a
tracking store.
`recorded_seconds` returns the seconds of a `Known` cost and `None` otherwise.
`MethodWorkload` also requires the resolved method's path-free data evidence; the artifact writer records it with the scientific presentation, so provenance is stored as data, not rendered text.

## Matrix members

`domain/matrix_identity.py::matrix_digest(matrix) -> MatrixDigest` is a matrix's identity across datasets: the sha256 of its canonical form (CSR, float64, duplicates summed, stored zeros dropped, ascending indices, shape included), so a dense array and any CSR layout of one matrix hash alike, while a float32 copy that rounds a value is another matrix. Matrix ids cannot serve: each dataset numbers its matrices itself. `models/matrix_members.py::matrix_members(record, digests) -> MatrixMembers(split, fit, held_out)` names both sides of a split record by digest (`fit`: every matrix of the train or validation fold; `held_out`: `held_out_matrix_ids()`, so none for a single-matrix dataset; `split`: the digest of the pinned split file). Members with one digest on both sides cannot be constructed: `MatrixOnBothSidesError(shared)`, so a build whose source gives one matrix under two ids, one in a fit fold and one held out, never finishes. `shared_members(fit, evaluation)` lists each matrix in the fit side of one dataset and the held-out side of another as `SharedMember(digest, fit_ids, held_out_ids)`. Compare and the report refuse a method on any such matrix (`composition/comparison/member_separation.py`), which is why `held_out` in `systems.parquet` holds for every reported method and not only for those fitted on the system's own dataset.

## Split records

`models/split_record.py::DatasetSplitRecord` states what a dataset's pinned split held out: the split digest, fold row counts and the matrix ids of the fit (train plus validation) and test folds; the report builds one per recorded dataset from its pinned split and matrix bindings and writes them to its `splits.toml`. A single-matrix dataset is `SingleMatrixShared`, because its one matrix is in every fold by design and only RHS rows are held out; a multi-matrix dataset must be `MatrixDisjoint`, so a matrix in both folds is rejected on construction. `held_out_matrix_ids()` is the test matrices of a `MatrixDisjoint` record and none of a `SingleMatrixShared` one; `reporting/systems.py::systems_frame(observations, split_records)` adds the `held_out` column from it (`SYSTEMS_SCHEMA`: the observation view plus `held_out`), and refuses observations of a dataset without a record (`MissingSplitRecordError(dataset)`).
