# Verify trained models

This tool checks one promise: **when `neuralls compare` finishes, its result names the trained model that really produced the numbers.** If the promise broke, a figure could credit one network with another network's results, and nothing in the report would show it.

```sh
python3 tools/verify_trained_models/check.py
```

Run it from the root of the checkout you want to check. It needs `uv`, Java 8 or later, and the network the first time.

## The problem

Training an assignment writes three files, and compare reads them:

| File | Shared by |
|---|---|
| `model.ckpt`, the latest trained network | every checkout on the machine |
| `<md5>.ckpt` in the archive, a copy that is never overwritten | every checkout on the machine |
| the fit record, `fits/<case>/<config>/<assignment>.toml`, which names the model by its md5 | one checkout |

Two git worktrees can therefore train the same assignment at once and overwrite each other's `model.ckpt`. DVC's lock does not stop this, because each checkout has its own lock. A run can also be killed at any point and leave its files half updated.

For example, suppose compare loaded `model.ckpt` directly:

1. Compare in `main` checks that `model.ckpt` is the model its fit record names.
2. A training in another worktree replaces `model.ckpt`.
3. Compare loads the new file, and its result still records the old md5.

An ordinary test only catches this if someone thinks to write that exact order of events.

## How the check works

1. **Watch the real code.** `test_code_steps.py` runs the real training finalization and the real compare on the test suite's fixtures, and notes each file operation in order. Only loading and building the network is replaced by a stand-in.
2. **Try every order.** `TrainedModels.tla` describes what each operation does to the files. TLC, a model checker for the TLA+ language, runs the operations of several trainings and compares in every possible order, killing runs at every point, and looks for one that breaks a promise.
3. **Replay on the real code.** The overlaps that would break the promises are also forced on the real code, to confirm that the model and the code agree.

The order of steps comes from the code, so moving a line in the code moves it in the model. The effect of each step is written by hand.

## What it checks

| Promise | Name in the model |
|---|---|
| A finished result records the md5 of the model it ran. | `ResultNamesTheModelItRan` |
| A fit record names the checkpoint its own training made. | `RecordNamesItsOwnTraining` |
| `<md5>.ckpt` in the archive holds the bytes of that md5. | `ArchiveHoldsWhatItsNameSays` |
| The model a fit record names is in the archive. | `RecordedModelIsArchived` |
| A checkout's own training, even killed, leaves no old record beside a new `model.ckpt`. | `OwnTrainingLeavesNoStaleRecord` |

They are checked in three situations, for one assignment in two checkouts:

- `taking-turns.cfg`: 3 trainings and 2 compares that never overlap.
- `overlapping.cfg`: 2 trainings and 1 compare that overlap across checkouts. Within one checkout, DVC's lock keeps them apart.
- `no-lock.cfg`: the same runs, overlapping inside one checkout too, because `neuralls train` and `neuralls compare` run by hand take no lock. It leaves out `OwnTrainingLeavesNoStaleRecord`, which does not hold here: a training killed after a second one started can leave the other's record beside its own `model.ckpt`. Compare and eval then refuse the model (`OTHER_CHECKPOINT`), so no result is wrong.

Four rules in the code keep overlapping runs safe:

- Training computes the md5 from its own job's checkpoint, not from `model.ckpt`.
- Training archives its own job's checkpoint.
- Each run copies into the archive under its own temporary name, then renames the copy.
- Compare loads `<md5>.ckpt` from the archive, not `model.ckpt`.

## Reading the result

| Exit code | Meaning |
|---|---|
| 0 | Every promise holds. |
| 1 | A promise broke, or the model or `CodeSteps.tla` does not match the real code. |
| 2 | The check could not run. |

A broken promise is printed as numbered steps, for example `7. training t2 in worktree opens model.ckpt for writing (now empty)`.

- **`BROKEN`**: follow the steps in the code, using the table below. If the code can do each step, it is a real bug: fix the code, not the promise. If it cannot, the model is wrong: correct that step's effect in `TrainedModels.tla`.
- **`MODEL WRONG`**: the promise holds in the model, but the replay breaks it on the real code. The model misses something the code does.
- **`TrainedModels.tla has no step for`**: the code does a file operation the model does not know. Add its effect to `TrainedModels.tla`, its name to `test_code_steps.py` and its sentence to `WORDS` in `check.py`.
- **`OUT OF DATE`**: the code's order of steps is not the one saved in `CodeSteps.tla`. Follow "Changing the code on purpose".
- **`the replay never happened`**: the code no longer does the file operation a replay waits for. Update its `Interrupt` in `test_code_steps.py`.
- **`CANNOT CHECK`**: often a renamed test fixture. They come from `tests/io/composition/test_training_checkpoint_files.py` and `tests/integration/test_compare_trained_model.py`.

## Which code it covers

Run the check after changing any of this, or the deps and outs of the `train-*` and `compare-*` stages.

| Step in the model | Code |
|---|---|
| `RemoveRecord` to `WriteRecord` | `composition/assignments/training.py::finalize_prepared_training` |
| `OpenCheckpoint`, `FillCheckpoint` | `platform/storage/trained_model.py::write_checkpoint` |
| `LookUpArchive` to `RenameArchive` | `platform/storage/trained_model.py::CheckpointArchive.keep` |
| `WriteRecord` | `platform/storage/text_files.py::write_checkout_text` |
| `ReadRecord`, `CheckCheckpoint`, `CheckArchived` | `composition/comparison/trained_methods.py::require_current_model`; `resolve_method` then reads the record again |
| `LoadArchived` | `RunnableMethod.trained_checkpoints`, then `composition/preconditioners/preloading.py::preload_checkpoints` |
| `WriteResult` | `composition/assignments/comparison_batch.py::run_compare_unit` |
| `Conflict` | DVC's stage lock, one per checkout; none for commands run by hand |

Paths are under `src/neuralls/`.

## Changing the code on purpose

1. Run `check.py`. It fails with `OUT OF DATE` when the order of steps differs from the saved one in `CodeSteps.tla`.
2. Confirm that each step's effect in `TrainedModels.tla` and the table above still describe the code.
3. Save the new order with `check.py --write-steps`.
4. Run `check.py --self-test`. It breaks the rules behind the promises one at a time, and each line must say `caught`. This shows that the check can still fail.
5. Commit the check together with the code.

## What a pass does not tell you

- It covers the three situations above, not any number of runs or checkouts, and not a method that loads several models.
- `neuralls eval` is not modelled. It passes the same `require_current_model` as compare and loads the archived copy too, which `tests/composition/test_evaluation.py` checks.
- Two runs writing `model.ckpt` at the same instant are treated as one winning, not as mixed bytes.
- A `dvc repro` killed while its stage keeps running, Windows refusing to rename an open file, power loss and hand-edited files are left out.
- It says which model ran, not that the model or the numbers are right.

## Files

| File | Role |
|---|---|
| `check.py` | The command: runs everything and explains the result. |
| `../model_check.py` | Downloads and runs TLC, and saves the steps; shared with `verify_shared_datasets`. |
| `test_code_steps.py` | Reads the steps from the real code and replays the overlaps. `check.py` runs it; the normal test suite does not. |
| `TrainedModels.tla` | The model: what each step does, and the promises. |
| `CodeSteps.tla` | The saved order of steps, written by `check.py --write-steps`. |
| `taking-turns.cfg`, `overlapping.cfg`, `no-lock.cfg` | The three situations, and the promises checked in each. |
