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
- processed dataset id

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

Family configs are the input of the `family-*` stages, each of which writes one
matrix file per member seed under `[output] dir`:
`construction/member-<seed:03d>.npz` and `held-out/member-<seed:03d>.npz`.
`[family]` picks the parametric family by `kind` (`rotated_anisotropy` or
`plane_strain_discs`, see `src/neuralls/domain/generation/README.md`),
and `[members]` lists `construction_seeds` and `held_out_seeds`, which never
share a seed. Every run writes every member, replacing existing files.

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

`neuralls pipeline render` checks each held-out dataset (one whose `matrix_path`
glob matches a held-out member of a family) against its family config: its strategies'
`samples` must add up to the number of members it reads (those the glob matches, after any
`include_indices`/`exclude_indices`; `samples = -1` is refused), and a `first_n` sweep over it may select at
most that many matrices (`FamilySliceError`, `reason` `samples_not_held_out_count`
or `first_n_above_held_out_count`). For example, a family with held-out seeds
100-104 and a dataset with `samples = 6` fails to render: generation would give one
member two rows. When the compare stage runs, a `first_n` sweep over any dataset
still needs at least `n` held-out matrices (`MatrixSelectionError`).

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

- DeepONet branch/trunk inputs
- conditional or FiLM-style models with multiple feature inputs
- PCA-specific runtime transforms used by only one model family

When a model family derives only shape-driven kwargs automatically, keep the
remaining architecture kwargs explicit in the profile. DeepONet profiles are the
main example: `branch_in_features`, `trunk_dim`, and `out_features` come from
data shapes, but `basis_dim` and the branch/trunk hidden widths belong in
`[model]`.

The checked-in model profiles pin `activation = "gelu"` wherever the target
network exposes an activation kwarg. `ScaleEquivariantSiren` is the exception:
its constructor does not accept a configurable activation.

Current checked-in examples (each family's `-optuna` job references its profile, so
the architecture stays defined once):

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

### `configs/profiles/training/**/*.toml`

Training profiles are the small shared optimization-policy layer.

`conservative-plateau.toml` is the baseline. Every other profile should deviate
from it in exactly one named way — that's what the filename documents. Don't stack
multiple deviations into one profile; add a new single-deviation profile
instead.

They may contain:

- `[training.*]`

Current checked-in examples:

- `conservative-plateau.toml` — baseline: 300 epochs, AdamW (`lr=1e-3`,
  `weight_decay=1e-2`), early stopping patience 30 / min_delta 1e-4, LR plateau
  patience 10 / cooldown 5 / threshold 1e-4
- `extended-conservative-plateau.toml` — deviates by epoch count: 400 epochs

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
pairs it with a dataset; it has no train stage, `neuralls eval` skips it, and the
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
Each case runs with its own `neuralls run <case>/<config>`; no config file lists other cases.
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
`default-search.toml` case declares one Optuna search job per network variant. Those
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

`default.toml` is not a study point: at c = 100 it fits POD-CG and POD-JP at
k = 20 on 280 generated rows (the samples sweeps' 280 members) and at k = 40 on
4460 generated rows (`gaussian-cg40-n4460.toml`,
`smoother-filtered-probes-k40-n4460.toml`).

A sweep file lists only the non-baseline values. The baseline point is the
tracked baseline file, assigned explicitly, so the same data is never
generated twice under two ids. Every dataset keeps one row per probe, the
state after `stop` steps, so `stop = 1` keeps the iterate after one step and
never the untouched probe.

A job entry carries no title: a POD label is built from the
fitted rank, an energy fit's inner product and its fit dataset's recorded
provenance, so a static name would duplicate them.

POD rank belongs to the POD recipe, so `study-rank.toml` crosses the two baseline
datasets with one recipe per rank instead of pretending rank is a dataset axis.

### `configs/rhs/*.toml` and `configs/method_sets/*.toml`

A set holds what several cases would otherwise copy: right-hand-side recipes, or methods
that need no dataset. A case names it by a path relative to the case file and is read as if
it had written the set's entries itself:

```toml
# configs/rhs/gaussian-and-masked.toml
[[recipes]]
rhs_source = { kind = "gaussian" }
seed = 42

[[recipes]]
rhs_source = { kind = "gaussian", mask = { kind = "random", density = 0.1 } }

# configs/cases/<case>/<config>.toml
[comparison_baseline]
method_set = "../../method_sets/amg-dim100.toml"   # [[preconditioners]] entries

[[comparison_baseline.preconditioners]]            # the case's own, after the set's
type = "bootstrap_amg"

[[comparisons]]                                    # one comparison per recipe of the set
rhs_set = "../../rhs/gaussian-and-masked.toml"
matrix_dataset = "gaussian-cg50-45x15"

[[comparisons]]                                    # a recipe written inline
matrix_dataset = "gaussian-cg50-45x15"
rhs_source = { kind = "sinusoidal", omega = 6.283185307179586 }
```

- A recipe holds `rhs_source` and optionally `seed` and `id` (the `id_prefix` of a
  `[[comparison_sweeps]]` entry). The entry naming the set holds the rest: `matrix_dataset`,
  `rhs_count` and, in a sweep, `selector`. An entry that also sets a recipe key is refused
  (`RhsSetOverrideError`).
- Two sweeps of one `id_prefix` are refused (`RepeatedSweepPrefixError`), since the prefix names
  their systems: one set of named recipes cannot serve two sweeps of a case. Write the recipes of
  the second sweep inline, each with an `id_prefix` of its own.
- One method given twice, by the set and the case or by the set alone, is refused at render
  (`DuplicateMethodNameError`): a case that needs a variant writes its method list itself.
- A set names no other set and takes no parameters. A missing one is refused
  (`ConfigSetNotFoundError`), one that is no TOML or holds a wrong key or value
  (`InvalidConfigSetError`, naming the case and the set file), and one that no case names
  (`OrphanConfigError`).
- Rendered units hold the expanded entries, so an edit to a set reruns only the stages whose
  units it changes.
- Add a set when three or more cases repeat the same block and the set makes the configs
  shorter overall.

## Case Anatomy

```toml
[[datasets]]
path = "../../datasets/train/45x15/gaussian-cg50.toml"  # declares id = "gaussian-cg50-45x15"

[[jobs]]
id = "pod_rank100"
path = "../../jobs/pod/pod-rank100.toml"

[[comparisons]]
id = "scaled"
matrix_dataset = "gaussian-cg50-45x15"
rhs_source = { kind = "raw_lhs", path = "${NEURALLS_RAW_DIR}/SpectralData/45x15-displacements/UaVectorsFromSpectral/ua_vector from_spectral_no_realization_0.txt", row_kind = "standard", scale = 5.0 }

[[assignments]]
dataset = "gaussian-cg50-45x15"
job = "pod_rank100"
```

Every compare method is a declared `[[comparison_baseline.preconditioners]]` entry or the
method an assignment generates: a POD recipe assignment the POD method fitted on its dataset, a
`train` or `search` assignment the neural preconditioner loading the model its train stage wrote.
A declared entry holds `type` and that type's parameters and no other key, so a mistyped one
(`n_level = 7`) is refused at render. A method has no `name` key: its name, which its stage, result
directory and `reference_preconditioner` use, is made from its type and parameters.

A case config has no experiment-name table: its training, evaluation and published comparison
runs all go to one MLflow experiment named `neuralls/<case>/<config>` after its path
(`cases/spectral-3d-field/default.toml` writes to `neuralls/spectral-3d-field/default`). Its
compare methods and its report write files, which `neuralls publish` logs there: one result directory per method,
`results/<case>/<config>/compare/<method>` of the checkout, and one report directory,
`reports/<case>/<config>`.

### Sweeping one dataset config across several samples/cg_iters values

A dataset family that only needs to vary in sample count or CG iterations
(no new matrix, no new strategy) doesn't need N hand-typed dataset configs and
`[[datasets]]` + `[[assignments]]` blocks:

- A `*.sweep.toml` spec is an ordinary dataset config except one
  `[[generation.strategy]]` field is a list (e.g.
  `samples = [1000, 2000, 5000, 10000]`). Each listed value is one member: the
  spec with that field set to the value; the list holds integers, floats or
  strings, never booleans. A member's id is `<id>-<value>`, or the spec's
  `id_template` with `{value}` substituted when the value belongs mid-id
  (`id_template = "gaussian-cg{value}-n1000-<family>"`); a spec with neither a
  non-blank `id` nor an `id_template` holding `{value}` is rejected. Members are
  rendered in memory whenever they are read
  (`platform/config/sweep_expansion.py::sweep_member_raw`); no file is
  written for them.
- A `[[datasets]]` entry names one member with `sweep` and `value` instead of
  `path`, never both:

  ```toml
  [[datasets]]
  sweep = "../../datasets/train/spectral-3d-field/gaussian-cg20-samples.sweep.toml"
  value = 1120
  ```

- `[[dataset_sweeps]]` / `[[assignment_sweeps]]` in a case config expand, at
  load time, into ordinary `[[datasets]]` / `[[assignments]]` entries — see
  `configs/cases/rectangular-high-condition/study-samples.toml` for a worked
  example. A `[[dataset_sweeps]]` entry is `label`, `sweep` and `values`; every
  value must be one the spec lists, of the same TOML type (`1120` does not name
  a listed `1120.0`), or the case fails to load. `label` (on a
  `[[dataset_sweeps]]` entry) and `dataset_sweep` (on the matching
  `[[assignment_sweeps]]` entry) are case-file-local cross-reference keys only
  — never a dataset registry id; every dataset's id is the one its member
  config declares, exactly as for a `[[datasets]]` entry:

  ```toml
  [[dataset_sweeps]]
  label = "cg-samples"
  sweep = "../../datasets/train/rectangular-high-condition/gaussian-cg20.sweep.toml"
  values = [500, 2000]

  [[assignment_sweeps]]
  dataset_sweep = "cg-samples"
  job = ["pod_rank100", "pod_rank200", "pod_rank300"]
  ```

  `job` may be a single job id (broadcast to every dataset the sweep
  produces) or a list of job ids (crossed with every dataset — e.g. testing
  every POD rank against every sample count, since rank is a fit-time
  hyperparameter independent of which dataset it's fit from). It binds every
  listed job to *every* member of the sweep: when members need different jobs,
  write one `[[dataset_sweeps]]`/`[[assignment_sweeps]]` pair per job.

  Training stages the spec file itself into a run's reproducibility artifacts,
  and evaluation reads the member back from that staged spec and the value.

  **When not to use a sweep file**: sweeps are for genuinely parametric axes
  only (e.g. training-set size). Discrete named datasets such as
  `gaussian-cg0`/`gaussian-cg10`/`gaussian-cg50` stay plain hand-written
  configs. A dataset's `id` also names its processed-data directory
  (`${NEURALLS_PROCESSED_DIR}/<id>`) and its MLflow `dataset_id`, so renaming
  one to fit a sweep naming convention risks orphaning already-generated data
  or MLflow runs on any machine that has already run `generate`/`train`
  against these families. Only introduce a sweep file when a real list of
  values is being introduced — never purely for authoring-style consistency.

## Thin Job Example

```toml
[run]
type = "train"
seed = 42
precision = "64"
model = "../../profiles/model/ffnn/scale-eq-full/identity-4L.toml"
data = "../../profiles/data/array-default.toml"
training = "../../profiles/training/conservative-plateau.toml"
```

## Search Job Example

```toml
[run]
type = "search"
seed = 42
precision = "64"
model = "../../profiles/model/ffnn/ffnn.toml"
data = "../../profiles/data/array-default.toml"
training = "../../profiles/training/conservative-plateau.toml"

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

Use `neuralls eval <case.toml>` after training to score the trained assignments on the
pinned test split of their datasets:

```bash
uv run neuralls eval configs/cases/45x15/default-search.toml --metric mae
```

The eval workflow reads existing `[[assignments]]`; it does not define a
separate registry. For each assignment it reads the fit record its `train-*` stage
wrote, loads the archived checkpoint that record names, and passes the dataset's pinned
`split.json` to DLKit via `data.splits.filepath`; it looks nothing up in MLflow. A
missing checkpoint, fit record or split stops the case before any evaluation runs
(`MissingEvaluationInputsError`), and so does a model fitted on another dataset or split
than the one pinned now (`StaleFitRecordError`): rerun the assignment's `train-*` stage.

## Running An Experiment

A case config `configs/cases/<case>/<config>.toml` is the experiment `<case>/<config>`. After
editing any config, render the pipeline and commit both; then one command runs the experiment:

```bash
uv run neuralls pipeline render               # configs -> pipeline/, commit it with the configs
uv run neuralls pipeline machine              # once per machine: its data roots
uv run neuralls run ani-64k/default           # the experiment and the data it reads
```

`neuralls run` refuses a stale rendered pipeline, then starts `dvc repro`, which runs only the
stages whose inputs changed and whose exit code it returns. It needs the `pipeline` dependency group
(`uv sync --group pipeline`).

```bash
uv run neuralls run ani-64k/default --dry               # what would run
uv run neuralls run 'ani-64k/default:compare-*' -f -s   # time every method again, nothing else
uv run neuralls run 'data:dataset-*-ani-64k'            # some of the shared datasets
uv run neuralls run all                                 # every experiment
uv run neuralls run --list                              # the addresses
uv run neuralls run ani-64k/default --list              # the stages of one
```

- **`-f` on a whole experiment runs everything again.** `neuralls run ani-64k/default -f` retrains
  its networks and regenerates its families and datasets, which other experiments share and then
  have to rerun on. That takes hours. Name the stages with a glob and add `-s`, which leaves the
  stages they need alone.
- `--dry` stops with an error at a stage that reads a file an earlier stage has yet to write, so
  on a machine without the datasets it lists only the first stages.
- `-k` still runs the stages that do not need a failed one.
- `dvc repro pipeline/experiments/ani-64k/default/dvc.yaml` works too, but checks no render and
  needs `--no-run-cache`, without which DVC may restore an old timing. A bare `dvc repro` with no
  target fails: the checkout has no `dvc.yaml` at its root.

## Practical Rules

- create one dataset config per real dataset variant — a samples/cg_iters
  sweep is authored once as a `*.sweep.toml` spec and named member by member
  through `sweep`/`value` or `[[dataset_sweeps]]`+`[[assignment_sweeps]]`
  instead of hand-copied (see "Sweeping one dataset config..." above)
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
- every set, dataset config, sweep spec, job and profile under `configs/` is named by
  some case (a profile through the job that merges it); `neuralls pipeline render`
  refuses one that none names (`OrphanConfigError`), since no stage reads it and
  an edit to it would change nothing that runs
- one dataset or job id names one config in every case; the render refuses two different
  ones under one id
- a pipeline job names no file besides its `run.*` profiles; the render refuses one that does
- an entry naming a dataset or job id the case does not define fails at load
  (`UndefinedRegistryRefError`; `reason` `comparison_dataset`, `sweep_dataset`,
  `assignment_dataset` or `assignment_job`), and a `reference_preconditioner`
  that is none of the case's methods fails at render (`ReferenceNotAMethodError`)
- a POD recipe's `rank` must not exceed the train-fold rows its fit reads (all,
  or `n_snapshots`); the compare stage refuses it before the fit
  (`PODRankAboveFitRowsError`) and writes no result

## MLflow And Paths

The MLflow store is per machine: `MLFLOW_TRACKING_URI`, else the active profile's
`tracking_uri`, else a sqlite database under the profile's `output_dir`, which each
session logs as a warning. No case config names a store; jobs and model profiles must
not embed one or any other machine-specific infrastructure path. dlkit tracks only to
its job settings' `tracking.uri`, which the train stages and `neuralls eval` set from the
session's store.

```bash
uv run neuralls config set tracking-uri http://localhost:5000
uv run neuralls config show
```

Machine roots still come from the active neuralls profile:

```bash
uv run neuralls config create default --raw-dir /data/raw --processed-dir /data/processed --output-dir /data/output
```
