# Configuration Guide

The public CLI is case-oriented. One case config binds datasets, jobs,
comparisons, and assignment batches.

## Warning

The runnable job contract is now fully lower-case DLKit-native.

Hard-cut rules:

- no legacy monolithic job configs
- no `[[models]]` in case configs
- no uppercase runnable sections such as `[JOB]`, `[SESSION]`, `[TRAINING]`, `[MODEL]`, `[DATASET]`, or `[DATAMODULE]`

## Config Roles

### `configs/datasets/**/*.toml`

Dataset configs own:

- raw input paths
- generation strategy
- system scaling (`[generation] scaling`, default `{ kind = "gershgorin", dimension_factor = "sqrt_n" }`) and output settings
- processed dataset identity

There should be as many dataset configs as there are real dataset variants.
Datasets stay dataset-only; they do not own model architecture or training
policy.

POD snapshot datasets use one of two strategies, which name the snapshot source
and so the fitted method (POD-CG or POD-JP):

- `cg_errors`: Gaussian probes `z`, `b = A z`, exactly `stop` CG iterations from
  `x_0 = 0`; rows `(r_k, e_k = z - x_k)` with `k = stop`.
- `jacobi_probes`: Gaussian or Rademacher probes (`probe_distribution`) damped by
  `stop` weighted-Jacobi sweeps (`omega`, default auto); rows `(A e_k, e_k)`.

Both keep one row per probe, the state after `stop` steps, and accept an optional
`snapshot_scaling` (default `{ kind = "norm", norm = "l2" }`; `{ kind = "none" }` keeps
the rows as generated). `{ kind = "norm", norm = "l2" }` or `norm = "energy"` scales each row pair by `||e_k||^-power` (`power`, default 1),
with the energy norm taken in the scaled matrix the rows were generated with. Both
`r_k` and `e_k` get the same factor, so every stored pair still satisfies `A e = r`.

### `configs/families/*.toml`

Family configs are the input of `neuralls generate-family`, which writes one
matrix file per member seed under `[output] dir`:
`construction/member-<seed:03d>.npz` and `held-out/member-<seed:03d>.npz`.
`[family]` picks the parametric family by `kind` (`rotated_anisotropy` or
`plane_strain_discs`, see `src/neuralls/domain/generation/README.md`),
and `[members]` lists `construction_seeds` and `held_out_seeds`, which never
share a seed. A member file that exists is kept unless `--force`, because a
rewritten archive has new zip timestamps and so a new dataset identity.

| Family config | kind | side | n |
|---|---|---|---|
| `ani-16k.toml` | `rotated_anisotropy`, eps 1e-3, angle U(20, 40) deg | 129 | 16384 |
| `ani-32k.toml` | same | 182 | 32761 |
| `ani-64k.toml` | same | 257 | 65536 |
| `elasticity-16k.toml` | `plane_strain_discs`, 12 discs, log10 E U(2, 3), nu 0.3, layout seed 7, radius 0.05 side | 90 | 16380 |
| `elasticity-32k.toml` | same | 127 | 32512 |
| `elasticity-64k.toml` | same | 180 | 65160 |

Every family has construction seeds 0-7 and held-out seeds 100-104, written
under `${NEURALLS_RAW_DIR}/families/<name>`. Each `<name>` has two datasets,
read through an ordinary `matrix_path` glob whose default `sample_id_regex`
makes every matrix id equal to its member seed:

- `datasets/train/<name>/cg10.toml` (`cg10-<name>`): the construction members,
  `cg_errors` with `stop = 10` and 512 probes (64 per member), and
  `[split] test_ratio = 0.0, val_ratio = 0.0`, so every construction member is
  in the train fold. The held-out members are a separate dataset, so a test
  fold here would only take fit data away.
- `datasets/test/<name>/gaussian-eval.toml` (`gaussian-eval-<name>`): the
  held-out members, `gaussian_forward` with `samples = 5` (one row per member)
  and `[split] test_ratio = 1.0`, the pinned test fold comparisons select from.

The separation is by directory, not by an id list: no `include_indices` or
`exclude_indices` is needed, and no construction seed can reach an evaluation
dataset.

### `configs/profiles/model/**/*.toml`

Model profiles are reusable lower-case DLKit model fragments.

`module_path` may be omitted when the model lives under the default `dlkit.nn`
surface.

They may contain:

- `[model]`
- optional `[data]` / `[data.module]` / `[[data.features]]` / `[[data.targets]]`
  — only when the data shape is genuinely coupled to the model architecture

They must not contain:

- `[run]`
- `[training]`
- `[tracking]`
- `[search]`

Most model profiles should stay thin (`[model]` only) and reference a shared
data profile from `configs/profiles/data/**` via `run.data` instead of
repeating the default data block. Only special model families should embed
custom runtime input structure directly in the model profile, for example:

- DeepONet branch/trunk inputs (`configs/profiles/data/deeponet-branch-trunk.toml`)
- conditional or FiLM-style models with multiple feature inputs (`configs/profiles/data/film-condition.toml`)
- PCA-specific runtime transforms used by only one model family

When a model family derives only shape-driven kwargs automatically, keep the
remaining architecture kwargs explicit in the profile. DeepONet profiles are the
main example: `branch_in_features`, `trunk_dim`, and `out_features` come from
data shapes, but `basis_dim` and the branch/trunk hidden widths belong in
`[model]`.

The DeepONet data profile uses `MinMaxScaler(dim = [0, 1])` before `Unsqueeze`
for vector-valued entries. That reduces value scale with one shared scalar range
per entry instead of per-coordinate normalization, so branch and target vectors
keep their internal relative magnitudes.

The checked-in model profiles pin `activation = "gelu"` wherever the target
network exposes an activation kwarg. `ScaleEquivariantSiren` is the exception:
its constructor does not accept a configurable activation.

Current checked-in examples (each family's `-optuna`/`-overfit` job siblings
reference the same profile so the architecture stays defined once):

- `scale-equivariant-constant-width-factorized.toml` — 6 layers, `silu`, `l2` norm
- `scale-equivariant-constant-width-factorized-relu.toml` — 3 layers, `relu`, no bias
- `scale-equivariant-embedded-factorized.toml` — 4 layers, `gelu`

### `configs/profiles/data/**/*.toml`

Shared data profiles for the common case: any number of model families with
identical data shape should point `run.data` at the same file here instead of
duplicating `[data]` in every model profile.

Current checked-in example:

- `array-default.toml` — the default `FlexibleDataset` + `ArrayDataModule`
  shape with no custom features/targets
- `array-small-batch.toml` — the same array data shape with `batch_size = 32`
- `deeponet-branch-trunk.toml` — maps the primary dataset feature to
  `branch` and the first parameter stream to `trunk`
- `film-condition.toml` — maps the primary dataset feature to `x` and the first
  parameter stream to `condition`

### `configs/profiles/training/**/*.toml`

Training profiles are the small shared optimization-policy layer.

`default.toml` is the baseline. Every other profile should deviate from it
in exactly one named way — that's what the filename documents. Don't stack
multiple deviations into one profile; add a new single-deviation profile
instead.

They may contain:

- `[training.*]`

Current checked-in examples:

- `default.toml` — baseline: 300 epochs, `max_lr = 1e-3`, early stopping
  patience 30 / min_delta 1e-4, LR plateau patience 7 / threshold 1e-3
- `conservative-plateau.toml` — AdamW (`lr=1e-3`, `weight_decay=1e-2`)
  with batch size 32 jobs and LR plateau patience 10 / cooldown 5 / threshold 1e-4
- `extended.toml` — deviates by epoch count: 400 epochs
- `extended-conservative-plateau.toml` — 400 epochs with LR plateau patience
  10 / cooldown 5 / threshold 1e-4
- `debug-overfit.toml` — 500 epochs, checkpointing disabled, `overfit_batches = 1`,
  and no early-stopping callback for expected validation divergence
- `strict-early-stopping.toml` — deviates by early stopping: patience 10,
  min_delta 1e-3

### `configs/jobs/**/*.toml`

Jobs are thin runnable entrypoints.

A train or search job owns:

- `run.type`
- references to one model profile and one training profile
- optional inline `[search]` for search jobs
- optional `[experiment]` when a job needs a stable explicit name

They should not duplicate the shared training block unless a job has a genuine
job-specific override.

A POD recipe (`configs/jobs/pod/*.toml`) is not a dlkit job: `[run]` holds only
`type = "pod"`, and `[pod]` holds `rank`, an optional `inner_product` and an
optional `n_snapshots`. It has no seed, precision or data profile. An assignment
pairs it with a dataset; `neuralls train` and `neuralls eval` skip it, and the
comparison fits its basis once per method from the dataset's pinned train fold.
Any other key is rejected.

### `configs/cases/**/*.toml`

Case configs bind:

- dataset ids
- job ids
- assignment ids, inferred when omitted
- comparison ids, inferred when omitted

A case config names no MLflow store, and any unknown top-level table fails
validation.

Comparison solver budgets in these cases allow up to 5000 iterations.

Every family's `default.toml` is a short showcase of each algorithm, not a
search: identity/Jacobi/IC0, AMG at coarse dim 10 and 100, and POD at rank 10
and 100, fitted from `gaussian-cg10` (`cg_errors`) and `smoother-filtered-probes`
(`jacobi_probes`) snapshots.
Default cases reference only plain, tracked dataset configs — never sweep output.
Several cases run as one command, `uv run neuralls run configs/cases/<family>/study-*.toml`
(one after another, see `src/neuralls/cli/README.md`); no config file lists other cases.
Neural network jobs are kept in explicit training/search variants. Parametric
searches live in sibling case files, one searched axis per file:
`coarse-dim-search.toml` (AMG dim / POD rank in 10, 100, 200, 300, on
`gaussian-cg50`) and `stop-search.toml` (`gaussian-cg0`/`cg10`/`cg50` snapshots
at POD rank 100). The rectangular-high-condition family adds the POD parametric study cases.
Every POD parametric study case is named `study-<axis>.toml`, so
`configs/cases/*/study-*.toml` selects all of them. The 45x15randomE cases are parametric — the underlying
problem is a family of ~100 stiffness matrices with randomized Young's moduli
(E1-E4), not one fixed matrix. These CG cases use the `gaussian-cg*` datasets as
POD snapshot inputs, with
`gaussian-cg50` also serving as the default matrix dataset where a train dataset
backs comparisons. Every randomE dataset uses the matrix glob
`45x15randomE/stiffness/*_subdomain_1_Kaa.txt`, `enumerate_by = "name"`, and
the matching Young-modulus parameter glob.

Every dataset config names its source in `[source] problem` (for example
`problem = "Spectral 3D field"`; letters, digits, spaces, and hyphens only). The
name is recorded in the dataset's scientific provenance together with every
generation strategy's parameters, and it is the only source of the problem name
shown in labels: it is never derived from a path or directory name. A dataset
generated without it has no provenance and must be regenerated before it can be
trained on or compared.

**45x15randomE train/eval matrix split**: because the same ~100-matrix family
would otherwise back both training and POD snapshot-input datasets
and the comparisons, every train dataset in `datasets/train/45x15randomE/` sets
`[source].exclude_indices` to the last 15 matrix ids (85-99, by
`enumerate_by = "name"` order), and `datasets/test/45x15randomE/gaussian-eval.toml`
sets `[source].include_indices` to that same list — so comparisons only ever run
against matrices no POD basis has seen. `include_indices`/
`exclude_indices` are plain `[source]`-level id lists (see
`domain/generation/README.md`); they don't require computing anything — the two
lists are just the same 15 ids, used as an exclude on the train side and an
include on the eval side. The eval dataset's `[[generation.strategy]]` sample
count is set to exactly 15 (one per included matrix), so each of its 15 matrices
is one held-out matrix, and its `[split]` (`test_ratio = 1.0`) makes the whole
dataset the pinned test fold that comparisons select from. The case then
declares one `[[comparison_sweeps]]` entry per RHS recipe; each selects the
dataset's first few held-out matrices with `selector = { kind = "first_n", n = ... }`
and solves one system per matrix (`rhs_count` raises the number of RHS draws per
matrix). `gaussian-eval.toml` uses the cheap `gaussian_forward` strategy rather than
`cg_errors`/CG trajectories because comparisons only read the *matrix*
from this dataset (RHS is synthesized fresh per system) — unlike
the training datasets, nothing ever reads this dataset's own RHS/solution rows,
so there's no reason to pay for CG solves here. The sweeps mirror the 45x15
RHS modes: random (gaussian), masked gaussian
(`mask = { kind = "random", density = 0.1 }`, a zero-mask any `rhs_source` kind accepts), raw-LHS, and low/high-frequency sinusoidal
— the sinusoidal pair uses `rhs_source = { kind = "sinusoidal" }`
(see `composition/README.md`'s generated-RHS-kinds note), not a generated
dataset. The companion 45x15
`default-search.toml` case binds one Optuna search job per network variant. Those
search jobs tune learning rate, layer count, activation, bias, dropout, and
scale-equivariant initialization/gain parameters.

### Rectangular POD parameter studies

The four `study-<axis>.toml` cases share one matrix and vary one input each,
over POD-CG and POD-JP only; their comparisons contain no classical
preconditioners. Every other input stays at one baseline shared by both
generators: rank c = 100, depth k = 20, N = 1000 rows
(`gaussian-cg20-n1000.toml`, `smoother-filtered-probes-nu20-n1000.toml`).
With one baseline, a gap between POD-CG and POD-JP comes from the snapshot
generator alone, not from a depth or budget difference; one CG iteration and
one Jacobi sweep each cost about one matvec, so equal k is an equal
generation budget. Each swept value is its own method, labelled from its
facts, so the per-method figures compare them directly. Every case solves
the same 80 systems: four RHS recipes (Gaussian, masked Gaussian, low- and
high-frequency sinusoidal, seeds 42-45) with `rhs_count = 20` each, on
`gaussian-cg20`'s matrix. `study-seed-43.toml` and `study-seed-44.toml` replicate
the baseline with other snapshot seeds, one case per seed because replicates
render alike.

- `study-rank.toml`: c in `{5, 10, 20, 50, 100}`, one POD recipe per rank. Every
  case sweeps at most five values per input.
- `study-samples.toml`: N in `{250, 500, 1000, 2000, 5000}` at c in `{50, 100}`
  (`gaussian-cg20.sweep.toml` plus the tracked `gaussian-cg20.toml` for
  N = 5000, `smoother-filtered-probes-nu20.sweep.toml`).
- `study-depth.toml`: depth k (CG iterations or Jacobi sweeps) in `{1, 5, 10, 20, 40}`
  at c in `{20, 100}` (`gaussian-cg-depth.sweep.toml`,
  `smoother-filtered-probes-depth.sweep.toml`).
- `study-metric.toml`: the Euclidean and the energy inner product
  (`pod-rank100-energy.toml`).

### Spectral-3D POD parameter studies

`spectral-3d-field/study-{rank,depth,samples}.toml` follow the same rules on
the 200-matrix spectral family, with the same shared baseline c = 100,
k = 20, N = 1000. Here N counts fit rows: the matrix-level split fits on 180
matrices, which receive about 0.9 of the generated rows, so N = 1000 is 1120
generated rows. The baseline is the 1120-row point of
`gaussian-cg20-samples.sweep.toml` and
`smoother-filtered-probes-k20-samples.sweep.toml`, assigned explicitly and
left out of the case's sweep values. Every count is at least one row per
matrix, so all fit datasets hold out the same 20 test matrices.

- `study-rank.toml`: c in `{10, 50, 100, 200, 300}`.
- `study-samples.toml`: N in `{250, 500, 1000, 2000, 4000}` fit rows
  (280, 560, 1120, 2230, 4460 generated).
- `study-depth.toml`: k in `{1, 5, 10, 20, 40}` (`gaussian-cg-depth.sweep.toml`,
  `smoother-filtered-probes-depth.sweep.toml`).

`default.toml` is not a study point: at c = 50 it fits POD-CG (k = 10) on 250
rows and POD-JP (k = 20) on 2502, through its own tracked
`gaussian-cg10-n280.toml` and `smoother-filtered-probes-k20-n2780.toml`.

A sweep file lists only the non-baseline values. The baseline point is the
tracked baseline file, assigned explicitly, so the same data is never
generated twice under two ids. Every dataset keeps one row per probe, the
state after `stop` steps, so `stop = 1` keeps the iterate after one step and
never the untouched probe.

The job entries intentionally omit `display_name`: a POD label is built from the
fitted rank, an energy fit's inner product and its fit dataset's recorded
provenance, so a static name would duplicate them. (A neural job needs a short `display_name` for its architecture;
without one it cannot be described and the comparison is rejected before it runs.)

POD rank belongs to the POD recipe, so `study-rank.toml` crosses the two baseline
datasets with one recipe per rank instead of pretending rank is a dataset axis.

## Case Anatomy

```toml
[[datasets]]
id = "train-dataset"
path = "../../datasets/train/45x15/gaussian-cg50.toml"

[[jobs]]
id = "scale-equivariant-constant-width-factorized"
path = "../../jobs/45x15/scale-equivariant-constant-width-factorized-optuna.toml"

[[comparisons]]
id = "scaled"
matrix_dataset = "train-dataset"
rhs_source = { kind = "raw_lhs", path = "${NEURALLS_RAW_DIR}/SpectralData/45x15-displacements/UaVectorsFromSpectral/ua_vector from_spectral_no_realization_0.txt", row_kind = "standard", scale = 5.0 }

[[assignments]]
dataset = "train-dataset"
job = "scale-equivariant-constant-width-factorized"
```

A case config has no experiment-name table: its training, evaluation,
comparison and report runs all go to one MLflow experiment named
`<case>/<config>` after its path (`cases/spectral-3d-field/default.toml` writes
to `spectral-3d-field/default`).

### Sweeping one dataset config across several samples/cg_iters values

A dataset family that only needs to vary in sample count or CG iterations
(no new matrix, no new strategy) doesn't need N hand-typed `[[datasets]]` +
`[[assignments]]` blocks. Two additive, optional tools cover this without
changing what a dataset config or case config *is*:

- `scripts/expand_dataset_sweep.py <name>.sweep.toml` — a `*.sweep.toml` is
  an ordinary dataset config except one `[[generation.strategy]]` field is a
  list (e.g. `samples = [1000, 2000, 5000, 10000]`); the script expands it
  into real per-value dataset configs (still "one dataset config per real
  dataset variant" — it just avoids retyping them).
- `[[dataset_sweeps]]` / `[[assignment_sweeps]]` in a case config expand, at
  load time, into ordinary `[[datasets]]` / `[[assignments]]` entries — see
  `configs/cases/rectangular-high-condition/study-samples.toml` for a worked
  example. `label` (on a `[[dataset_sweeps]]` entry) and `dataset_sweep` (on
  the matching `[[assignment_sweeps]]` entry) are case-file-local
  cross-reference keys only — never a dataset registry id; every dataset's
  real id is still read from its own file, exactly as for a hand-written
  `[[datasets]]` entry:

  ```toml
  [[dataset_sweeps]]
  label = "cg50-samples"
  path_template = "../../datasets/train/rectangular-high-condition/_generated/gaussian-cg50-{value}.toml"
  values = [1000, 5000, 10000]

  [[assignment_sweeps]]
  dataset_sweep = "cg50-samples"
  job = ["pod_rank100", "pod_rank200", "pod_rank300"]
  ```

  `job` may be a single job id (broadcast to every dataset the sweep
  produces) or a list of job ids (crossed with every dataset — e.g. testing
  every POD rank against every sample count, since rank is a fit-time
  hyperparameter independent of which dataset it's fit from).

  A `[[dataset_sweeps]]` entry may declare multiple named axes instead of a
  single `values` list — each axis value may be a scalar (fixed, broadcast to
  every generated path) or a list (varies). `cart_product` picks how 2+ list
  axes combine: `false` (default) zips them position-wise (equal length
  required); `true` takes the full cartesian product:

  ```toml
  [[dataset_sweeps]]
  label = "cg-samples"
  path_template = "../../datasets/train/<family>/_generated/gaussian-{cg}-{value}.toml"
  axes = { cg = ["cg10", "cg50"], value = [1000, 2000, 5000, 10000] }
  cart_product = true   # 2x4 = 8 paths, every {cg, value} combination
  ```

  Sweeps are for genuinely parametric axes only (e.g. training-set size);
  discrete named datasets such as `gaussian-cg10`/`cg50` are plain tracked files.

  **Generated files are gitignored, never committed**: everything
  sweep expansion writes lands in a `_generated/` subdirectory
  sibling to its `*.sweep.toml` source (`configs/datasets/train/<family>/_generated/`)
  — see `_GENERATED_SUBDIR_NAME` in the script. These files are 100%
  mechanically derivable from their tracked `*.sweep.toml`, so committing
  them would just be duplicate file content under a different name; only the
  sweep template itself is tracked. Loading a case config
  (`platform/config/loaders.py::load_case_config`) creates any missing
  `_generated/` file its `[[datasets]]` reference from the sibling
  `*.sweep.toml` automatically; `neuralls run --force`/`--force-expand` and
  `neuralls generate --force` recreate them even when present.
  `scripts/expand_dataset_sweep.py --all` remains as a manual bulk expander.

  **Why a real file, not an in-memory config**: a dataset config — swept or
  hand-written — isn't only read once at load time. `composition/assignments/
  _training_artifacts.py` copies the file verbatim into a training run's
  staged reproducibility artifacts (later uploaded to MLflow), and
  `composition/assignments/evaluation_prepare.py` re-locates that staged copy *by
  filename* at eval time to reproduce the exact run. Both depend on the
  dataset config existing as a real, stably-named file on disk; an
  in-memory-only alternative would still need to materialize one somewhere
  for these two steps, so `_generated/` isn't incidental indirection — it's
  the same requirement every hand-written `[[datasets]]` entry already has.

  **Caveat**: `[[assignment_sweeps]]` still binds one `job` to *every* entry
  a `dataset_sweep` produces — if different axis values need different jobs
  (e.g. each `cg` variant has its own POD recipe), keep that axis as
  separate `[[dataset_sweeps]]`/`[[assignment_sweeps]]` blocks per job
  rather than folding it into one multi-axis block.

  **When not to use a sweep file**: `45x15`, `45x15randomE`, `93x31`, and
  `spheres-{1000x,50x,1x}` each have `gaussian-cg10.toml`/`gaussian-cg50.toml`
  generated from one `gaussian-cg.sweep.toml` (`stop = [10, 50]` — a real
  swept axis, `id_template`/`filename_template` place the value mid-id:
  `gaussian-cg{value}-<family>`, not the default trailing-value shape). But
  `gaussian-cg0.toml` stays a separate, plain, hand-written dataset config
  in every family — it uses `gaussian_forward`, not `cg_errors`,
  so it has no `stop` field to sweep at all; folding it into the same sweep
  file isn't possible (one strategy per `*.sweep.toml`), and inventing a
  one-value sweep just for naming symmetry would only add indirection.
  More generally: a dataset's `id` also names its processed-data directory
  (`${NEURALLS_PROCESSED_DIR}/<id>`) and its MLflow `dataset_id`, so
  renaming one to fit a sweep-file naming convention risks orphaning
  already-generated data or MLflow runs on any machine that's already run
  `generate`/`train` against these families. Only introduce a sweep file
  when a real list of values is being introduced — never purely for
  authoring-style consistency.

## Thin Job Example

```toml
[run]
type = "train"
seed = 42
precision = "64"
model = "../../profiles/model/ffnn/scale-eq-full/identity-4L.toml"
data = "../../profiles/data/array-default.toml"
training = "../../profiles/training/default.toml"
```

## Search Job Example

```toml
[run]
type = "search"
seed = 42
precision = "64"
model = "../../profiles/model/ffnn/ffnn.toml"
data = "../../profiles/data/array-default.toml"
training = "../../profiles/training/default.toml"

[search]
objective = "val/loss"
space."training.optimizer.default_optimizer.lr" = { type = "log_float", low = 1e-5, high = 1e-2 }
```

Search stays coupled to jobs, not training profiles. The job is the runnable
entrypoint, so the inline `[search]` block belongs there.

## Model Profile Example

```toml
[model]
name = "ScaleEquivariantEmbeddedFactorizedFFNN"
num_layers = 1

[data]
name = "FlexibleDataset"
batch_size = 256
pin_memory = true
shuffle = true

[data.module]
name = "ArrayDataModule"
```

## Composition Boundary

`neuralls` composes the final executable DLKit workflow by combining:

1. model defaults from `configs/profiles/model` and shared data defaults from `configs/profiles/data`
2. shared optimization policy from `configs/profiles/training`
3. run-mode and search intent from `configs/jobs`
4. runtime dataset injection from the selected dataset config
5. runtime-only workspace and tracking values

DLKit remains the validator for the final workflow object.

## Eval-Only Runs

Use `neuralls eval <case.toml>` after training to score completed assignment
checkpoints on their original logged test splits:

```bash
uv run neuralls eval configs/cases/93x31/evaluate-all.toml --metric mae
```

The eval workflow reads existing `[[assignments]]`; it does not define a
separate registry. For each assignment it finds the latest FINISHED training
run, downloads its checkpoint and `splits/*.json` artifact from MLflow, and
passes that split file to DLKit via `data.splits.filepath`. Runs without split
artifacts are not evaluable until the training run is rerun or repaired.

## Practical Rules

- create one dataset config per real dataset variant — a samples/cg_iters
  sweep can be authored once and expanded with
  `scripts/expand_dataset_sweep.py` / `[[dataset_sweeps]]`+`[[assignment_sweeps]]`
  instead of hand-copied (see "Sweeping one dataset config..." above); both
  still resolve to the same real files/entries a human would otherwise
  hand-type
- keep shared training policy small and reusable
- keep jobs thin
- a job with no family-specific content (e.g. `configs/jobs/pod/pod-rank{100,200,300}.toml`
  — a POD recipe's `rank` is a hyperparameter independent of any matrix
  family) lives once under its own shared directory, referenced by every
  case that needs it, rather than duplicated per family
- a POD recipe's `[pod] rank` is a positive integer mode count (the coarse
  dimension `c`); the fit warns when the basis captures under 95% of the
  snapshot energy
- a POD recipe's `[pod] inner_product` is `"euclidean"` (default) or
  `"energy"`; the energy weight is the mean of the fit dataset's train-fold
  matrices, which the comparison computes, so the recipe names only the kind. An
  energy fit's comparison label carries `W=Ā`
- a POD recipe's `[pod] n_snapshots` is `-1` (default, all train-fold rows) or a
  positive count of the first train-fold rows the fit reads
- a `[pod]` table without `kind` (or `kind = "global"`) fits one global POD
  basis; `kind = "local_sa"` fits a learned local prolongator (POD-SA) on the
  distinct train-fold matrices instead, and takes a required `n_levels` (at
  least 2), `ritz_per_member`, `eta` in (0, 1] and `theta` in (0, 1), plus
  optional `snapshots_per_member` (64), `cg_steps` (10) and `seed` (0); it has
  no `rank`, `inner_product` or `n_snapshots`
- only special model families should define custom `data.features` / `data.targets`
- keep case configs as registries and bindings, not payload containers

## MLflow And Paths

The MLflow store is per machine: `MLFLOW_TRACKING_URI`, else the active profile's
`tracking_uri`, else a sqlite database under the profile's `output_dir`, which each
session logs as a warning. No case config names a store; jobs and model profiles must
not embed one or any other machine-specific infrastructure path. dlkit tracks only to
its job settings' `tracking.uri`, which `neuralls train` and `neuralls eval` set from the
session's store.

```bash
uv run neuralls config set tracking-uri http://localhost:5000
uv run neuralls config show
```

Machine roots still come from the active neuralls profile:

```bash
uv run neuralls config create default --raw-dir /data/raw --processed-dir /data/processed --output-dir /data/output
```
