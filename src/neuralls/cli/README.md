# CLI Module

The CLI package defines one public executable: `neuralls`.

## Public Surface

- `neuralls config ...`: manage machine-specific profiles: data and output roots and the machine's MLflow store (`config set tracking-uri <uri>`); `config show` prints the store a session would use and its source (`MLFLOW_TRACKING_URI`, the profile, or the sqlite fallback under the output root)
- `neuralls generate <case.toml|glob>...`: build every dataset declared in one case, sweep members included, through the same function as `generate-single`. It always writes, replacing an existing dataset: deciding whether a dataset is current is DVC's job. Each dataset's generation wall time and peak memory go to `timings/datasets/<dataset id>.toml` in the git checkout holding the config (the nearest ancestor with a `.git` directory or file); a config outside any checkout is an error
- `neuralls generate-single <dataset.toml>`: build one dataset config, replacing an existing dataset, and write its timing like `generate`; it reads no case config
- `neuralls pipeline render [--check]`: render the DVC pipeline of the checkout holding the working directory from its `configs/cases/**` and `configs/families/*` configs, loaded with sentinel roots so every machine renders the same files: `dvc.yaml` (reading `pipeline/machine.yaml` as `vars`), one unit per `family-*`, `dataset-*`, `train-*`, `compare-*` and `report-*` stage under `pipeline/units/<kind>/` (one train stage per assignment dlkit trains, one compare stage per method of a case and one report stage per case config with a comparison, see `composition/pipeline/README.md`), `pipeline/code/<kind>.toml` and `pipeline/runtime-versions.toml`; unit and code files the render no longer produces are deleted. `--check` writes nothing and exits 1, listing each changed, added and stale file, when the checkout differs from a fresh render. The pre-commit hook and the Linux CI job run `--check`
- `neuralls pipeline machine [--threads N]`: write the git-ignored `pipeline/machine.yaml` of the checkout holding the working directory: `roots` (the active profile's `raw`, `processed` and `output` roots, forward slashes, a UNC share as `//host/share/...`) and `machine` (`host`, `cpu_model`, `cpu_logical_count`, `threads`, `device`). `--threads` defaults to torch's default thread count on this machine. An unset root is an error. Every machine that runs `dvc` runs it first
- `neuralls pipeline adopt`: bring a machine's family and dataset data and trained models, made before DVC ran them, into the pipeline without a rerun. It requires the profile's roots to equal `pipeline/machine.yaml`'s, renders the checkout and, for each `family-*` and `dataset-*` stage whose outs all exist under this machine's roots, writes the dataset's `timings/datasets/<id>.toml` from its `manifest.json` alone: the old `generation_duration_seconds` and `generation_peak_memory_bytes` fields, or, without them, an explicit unrecorded timing (an unavailable generation cost, never a zero); a timing already kept is left as it is. A `train-*` stage is adopted when its checkpoint and its fit record both exist and the record reads back; adopt writes no fit record, since the wall time, split and features it keeps are known only to the training that wrote the checkpoint, so a checkpoint without one is left for `dvc repro` to train again. It prints one line per stage (generated, trained, timing written or kept, or not generated with its missing outs) and the `dvc commit -f <stages>` line that records the adopted stages in `dvc.lock`; it reads no earlier identity and runs no stage
- `neuralls stage <unit>`: run one pipeline unit in this process, the command every `dvc.yaml` stage runs; the unit's kind is its directory under `pipeline/units` (`family`, `dataset`, `train`, `compare`, `report`); a train unit trains one assignment into its checkpoint and fit record, exactly as `neuralls train` trains it, and fails the stage when that training failed; a compare unit runs one method into `results/<case>/<config>/<method>`, exactly as `neuralls compare` runs it, and a report unit writes `reports/<case>/<config>` from those result directories, exactly as `neuralls report` writes it. It first checks that the profile's data roots equal `pipeline/machine.yaml`'s (an error naming each differing root otherwise, since DVC would hash one directory while the stage wrote another), then runs on `machine.threads`: torch's thread count, and on Linux and Windows the process pinned to that many of its allowed CPUs. `python -m neuralls` runs the same CLI
- `neuralls generate-family <family.toml|glob>...`: write one matrix file per member seed of each family config, `<output.dir>/construction/member-<seed:03d>.npz` and `<output.dir>/held-out/member-<seed:03d>.npz`, overwriting existing member files in place; it fails, writing nothing, when the output directory holds a file no member writes, listing those files. Family configs take the same path and glob arguments as case configs
- `neuralls train <case.toml|glob>...`: train each train unit of one case, the case rendered in memory, in case order, exactly as its `train-*` stages train them: each assignment's checkpoint `<output>/models/<case>/<config>/<assignment>/model.ckpt` and fit record `fits/<case>/<config>/<assignment>.toml` of the checkout holding the case config are rewritten (its datasets must already exist; it never generates one, skips one or reuses one). A POD recipe assignment has no train unit. Each outcome is logged as it finishes; when any assignment failed it prints `N of M assignments failed.` to stderr and exits non-zero
- `neuralls eval <case.toml|glob>...`: evaluate each trained assignment's checkpoint (the file its `train-*` stage wrote) on its dataset's pinned test split, as one session of the case's experiment; nothing is looked up in the tracking store. A missing checkpoint or split stops the case before any evaluation runs; exits non-zero when any assignment's evaluation failed
- `neuralls compare <case.toml|glob>...`: run every compare method declared in one case, one after another, after their benchmark datasets exist; each method writes its raw tables to its result directory `results/<case>/<config>/<method>` of the checkout holding the case config, emptied first, and touches no MLflow store. A method that loads a trained model (a `train`/`search` assignment, or a checkpoint ref naming one) reads the checkpoint and fit record that assignment's `train-*` stage wrote, and is refused when its fit record is of another dataset or split than the one pinned now. A case with two methods of one name is refused before any method runs. It prints each method's result directory and outcome and exits non-zero when a method failed. Compute only: it draws no figures; run `neuralls report` for them
- `neuralls report <case.toml|glob>...`: read every compare method's result directory `results/<case>/<config>/<method>` back and write the report directory `reports/<case>/<config>` of the checkout holding the case config (per-scope figures with cards and tables, `metrics.toml`, `figure_index.toml`, `splits.toml`, `methods.toml`, `run_names.toml`), emptied first and removed again if the report fails. A method without a result directory is left out with a warning; a failed method draws no figure. Each fitted or trained method is charged its share of its fit dataset's generation timing from the same checkout, and a trained one its models' recorded training wall time; a dataset without one has an unavailable generation cost. It refuses results that planned different systems or were timed on different machines, and prints the report directory. Never solves or times and touches no MLflow store
- `neuralls publish <reports/<case>/<config>>...`: log each report directory and the result directories its `methods.toml` lists into this machine's tracking store, as a session of the experiment `neuralls/<case>/<config>` with one run per method result and the report's scope runs under its report root (`composition/publishing/`). It refuses a directory that is not `reports/<case>/<config>` of its checkout, a report without its figure index, a result that changed after the report read it or holds another outcome than it lists, and a run or scope `run_names.toml` does not name, before writing anything. A report whose digest a finished session already carries is not logged again; a publish that fails once its session is open names that session's run id, marked FAILED, and the next publish starts a new session. The only command that writes comparison runs to MLflow

Every case command takes one or more case configs, as paths or glob patterns
(`uv run neuralls compare configs/cases/spectral-3d-field/study-*.toml`). Patterns are
expanded by the CLI, because cmd and PowerShell pass `*` through unexpanded. Every
argument must resolve before any case runs. Cases then run one after another, in the
given order, with matches of one pattern sorted. A failed case does not stop the rest.
With more than one case, each gets a `[i/n]` header, one summary closes the command, and
the exit code is non-zero if any case failed. A list of cases is chosen at invocation; no
config file lists other configs.

## Package Map

- `main.py`: root Typer assembler for the public command surface
- `config.py`: profile management subcommands
- `generate.py`: case-wide dataset generation
- `generate_single.py`: explicit single-dataset generation
- `generate_family.py`: parametric family member files from family configs
- `pipeline.py`: `pipeline render [--check]`, `pipeline machine`, `pipeline adopt`
- `stage.py`: one pipeline unit, dispatched by kind
- `train.py`: case-wide training, one train unit after another
- `eval.py`: case-wide checkpoint evaluation and aggregate reporting
- `compare.py`: case-wide solver benchmarking, one result directory per method (compute only)
- `report.py`: report generation from a case config's compare result directories
- `errors.py`: the shared top-level failure renderer; blocking workflow exceptions retain
  their concrete type, message, contextual exception notes, and logged traceback
- `options.py`: shared option aliases (profile, env file, case configs, family configs)
- `batch.py`: case config expansion (paths and globs) and the in-order, continue-on-failure loop every case command runs

## Printed text

Commands print the plain text of typed presentations: a training line names the model and the
dataset it trained on (`render_training_label`), and a dataset line (`composition/display.py::generation_label`) is its stamped scientific description. A compare line is a
method's result directory, which ends in the method's result identifier, and its outcome. A
command never prints a registry id as a name; MLflow run ids and file paths appear only as such. Profile subcommands print the
user's profile names, which are settings keys rather than scientific entities.

## Boundary

CLI modules parse user input, print progress, resolve runtime settings at the
boundary, and delegate immediately to `neuralls.composition`. They must not
instantiate platform adapters directly or contain workflow business logic.

CLI owns argument parsing, top-level option semantics, and user-facing error
messages. It may resolve the active settings/profile context, but it should not
contain workflow assembly, filesystem policy, or service-integration logic.
Commands render blocking failures at the CLI boundary, while lower layers
supply the detailed operation/path or workflow-phase context needed for
diagnosis. A command never catches `BaseException`, but every ordinary
`Exception` escaping a workflow is printed with its concrete type and exact
message before the command exits nonzero.
