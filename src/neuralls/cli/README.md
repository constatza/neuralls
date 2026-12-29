# CLI Module

The CLI package defines one public executable: `neuralls`.

## Public Surface

- `neuralls config ...`: manage machine-specific profiles: data and output roots, the checkpoint archive root (`--archive-dir`, `config set archive-dir <path>`, `NEURALLS_ARCHIVE_DIR`: where training keeps a write-once `<md5>.ckpt` copy of every checkpoint, needed by every pipeline stage) and the machine's MLflow store (`config set tracking-uri <uri>`); `config show` prints the store a session would use and its source (`MLFLOW_TRACKING_URI`, the profile, or the sqlite fallback under the output root)
- `neuralls pipeline render [--check]`: render the DVC pipeline of the checkout holding the working directory from its `configs/cases/**` and `configs/families/*` configs, loaded with sentinel roots so every machine renders the same files: `pipeline/data/dvc.yaml` for the `family-*` and `dataset-*` stages and one `pipeline/experiments/<case>/<config>/dvc.yaml` per experiment for its `train-*`, `compare-*`, `report` and `scaling-*` stages (each reading `pipeline/machine.yaml` as `vars`), one unit per stage under `units/` beside its `dvc.yaml` (one train stage per assignment dlkit trains, one compare stage per method of a case, one report stage per experiment with a comparison and one scaling stage per analysis of a case, see `composition/pipeline/README.md`), `pipeline/code/<operation>.toml` and `pipeline/runtime-versions.toml`; files there the render no longer produces, such as those of a deleted case, are deleted. `--check` writes nothing and exits 1, listing each changed, added and stale file, when the checkout differs from a fresh render. The pre-commit hook and the Linux CI job run `--check`
- `neuralls pipeline machine [--threads N]`: write the git-ignored `pipeline/machine.yaml` of the checkout holding the working directory: `roots` (the active profile's `raw`, `processed`, `output` and `archive` roots, forward slashes, a UNC share as `//host/share/...`) and `machine` (`host`, `cpu_model`, `cpu_logical_count`, `threads`, `device`). `--threads` defaults to torch's default thread count on this machine. An unset root is an error. Every machine that runs `dvc` runs it first
- `neuralls run <address>`: bring one experiment and the data it reads up to date: check the rendered pipeline (a stale one is refused with the files that differ), then start `dvc repro --no-run-cache` on what the address selects and exit with DVC's code. An address is `<case>/<config>`, `data` (the shared family and dataset stages) or `all`, each optionally with `:<stage glob>`; one that selects nothing is an error listing the valid choices. `--list` runs nothing and prints every address, or with an address the stages it selects. `--dry`, `-f` (`--force`), `-s` (`--single-item`) and `-k` (`--keep-going`) are `dvc repro`'s. It runs no stage itself and decides nothing about staleness or order; an environment without the `pipeline` dependency group is told to install it. How to use it: `configs/README.md`, "Running An Experiment"
- `neuralls stage <unit>`: run one pipeline unit in this process, the command every `dvc.yaml` stage runs; the unit file names its operation (`family`, `dataset`, `train`, `compare`, `report`, `scaling`), and a file naming none or an unknown one is refused; a train unit trains one assignment into its checkpoint and fit record, and fails the stage when that training failed; a compare unit runs one method into `results/<case>/<config>/compare/<method>`, a report unit writes `reports/<case>/<config>` from those result directories, and a scaling unit writes `reports/<case>/<config>/scaling/<id>` from the reports of the experiments its analysis names. It first checks that the profile's data roots equal `pipeline/machine.yaml`'s (an error naming each differing root otherwise, since DVC would hash one directory while the stage wrote another), then runs on `machine.threads`: torch's thread count, and on Linux and Windows the process pinned to that many of its allowed CPUs. `python -m neuralls` runs the same CLI
- `neuralls eval <case.toml>`: evaluate each trained assignment's checkpoint (the file its `train-*` stage wrote) on its dataset's pinned test split, as one session of the case's experiment, its metrics and figures under `<output>/evals/<assignment>/`; nothing is looked up in the tracking store. A missing checkpoint, fit record or split stops the case before any evaluation runs, and so does a fit record of another dataset or split than the one pinned now, or a checkpoint whose md5 is not the one its record names, since its test fold may hold systems the model trained on; exits non-zero when any assignment's evaluation failed
- `neuralls publish <reports/<case>/<config>>...`: log each report directory and the result directories its `methods.toml` lists into this machine's tracking store, as a session of the experiment `neuralls/<case>/<config>` with one run per method result and the report's scope runs under its report root (`composition/publishing/`). The session logs, as `dvc.lock.json`, the entries of the experiment's compare and report stages in its `dvc.lock` and of the data stages they read in `pipeline/data/dvc.lock`, and its `mlflow.source.git.commit` is the commit holding both locks when they are the commit's. It publishes only what DVC recorded: the report directory and each listed result directory must have the md5 the experiment's `dvc.lock` records for that out, so it refuses an experiment without a lock, a report or listed result its lock does not record, a recorded result that is not in the checkout, and one that differs from the recorded out (edited by hand, or written outside DVC); each message names the `neuralls run` or `dvc` command that repairs it. A report older than its inputs is skipped with a logged reason and exit code 0: by the locks, a compare stage or a dataset it depends on ran again after it, as between the second and the third command of a retiming; so is a report that lists a method the case no longer has, or lacks one it has now. A report or result replaced during the upload fails its session. No tracking store is opened, so no sqlite file is created, unless every check passes. It needs DVC, which `uv sync --group pipeline` installs. It also refuses a directory that is not `reports/<case>/<config>` of its checkout, a report without its figure index, a result that changed after the report read it or holds another outcome than it lists, and a run or scope `run_names.toml` does not name, before writing anything. A report whose digest a finished session already carries is not logged again; a publish that fails once its session is open names that session's run id, marked FAILED, and the next publish starts a new session. The only command that writes comparison runs to MLflow

Only a stage writes a stage's outs, so no command generates, trains, compares or reports outside
the pipeline: `neuralls run <address>` does, and `neuralls stage <unit>` runs one unit of it. A
quick test is a run on another profile: `NEURALLS_PROFILE=quick neuralls pipeline machine`, then
`NEURALLS_PROFILE=quick neuralls run <address>`. `neuralls eval` writes only `evals/` under the
output root, and `neuralls publish` only the tracking store.

## Package Map

- `main.py`: root Typer assembler for the public command surface
- `config.py`: profile management subcommands
- `pipeline.py`: `pipeline render [--check]`, `pipeline machine`
- `stage.py`: one pipeline unit, dispatched by kind
- `run.py`: the pipeline run of an address
- `eval.py`: checkpoint evaluation of one case and its aggregate metric plot
- `publish.py`: publication of report directories, continuing past one that fails
- `error_messages.py`: an error as one typed message (`format_cli_error`); under a stale out's it gives
  the command that replaces it, and under a scaling point's missing report
  (`MissingPointReportError`) `neuralls run <case>/<config>`, which writes it (`error_text`).
  An experiment refused as a scaling point (`ScalingPointError`) gains the command that writes
  its report again; the fact column errors carry their advice in their own message, since `cli`
  does not import the layers that raise them.
- `errors.py`: the shared top-level failure renderer; blocking workflow exceptions retain
  their concrete type, message, contextual exception notes, and logged traceback
- `options.py`: shared option aliases (profile, env file)

## Printed text

Commands print the plain text of typed presentations, or the paths a stage wrote; a compare
path is a method's result directory, which ends in the method's result identifier. A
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
