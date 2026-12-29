# Verify shared datasets

This tool checks one promise: **a training, compare, evaluation or report that finishes has read one whole dataset, even when another checkout generates that dataset again.** If the promise broke, a model or a figure could come from a mix of two datasets, and nothing in it would show it.

```sh
python3 tools/verify_shared_datasets/check.py
```

Run it from the root of the checkout you want to check. It takes about a minute and needs `uv`, Java 8 or later, Linux, and the network the first time.

## The problem

Every checkout of a machine reads and writes the same `<processed>/<id>`, and DVC locks only its own checkout. A build replaces the files in place, one after the other, and can be killed between any two of them.

For example, suppose a build released its lock as soon as it had marked the dataset as unfinished:

1. Build 1 marks the dataset and releases the lock.
2. Build 2 takes the lock and marks the dataset too.
3. Build 1 writes its data, split, members and final manifest: the dataset looks finished.
4. Build 2 empties `dataset.h5` and is killed. The manifest still says the dataset is finished.

An ordinary test only catches this if someone thinks to write that exact order of events.

## How the check works

1. **Watch the real code.** `test_code_steps.py` runs a real build and a real compare, whose method is fitted on another dataset, on the test suite's fixtures, and notes each lock and file operation in order.
2. **Try every order.** `SharedDatasets.tla` describes what each operation does to the files and locks. TLC, a model checker for the TLA+ language, runs two builds and one run in every possible order, killing them at every point, and looks for an order that breaks a promise.

The order of steps comes from the code, so moving a line in the code moves it in the model. The effect of each step is written by hand. `tests/io/generation/test_shared_dataset_rebuild.py` and `tests/integration/test_dataset_rebuilt_during_run.py` check the main refusals on the real code.

## What it checks

| Promise | Name in the model |
|---|---|
| A dataset whose manifest says it is finished is whole, and its data, split, members and manifest are of one build. | `FinishedDatasetIsOneBuild` |
| A run writes output only if all it read was one whole dataset. | `OutputIsOfOneDataset` |
| A build refused with `DatasetInUseError` changed nothing. | `RefusedBuildChangedNothing` |
| No build stops a run that has begun to read the data, if `dataset.h5` was there when the run started. | `NoRunWorksInVain` |

They are checked in two situations, each with 2 builds and 1 run:

- `locks.cfg`: every lock is heeded.
- `no-data-lock.cfg`: opening `dataset.h5` is never refused, as for a zarr dataset, which has no such file. `NoRunWorksInVain` is left out: a build can then replace the data during a run, and the run's own check at its end discards its output.

Six rules in the code keep the promises:

- A build holds `build.lock` from before its first change until after its last.
- A build opens `dataset.h5` for writing, without emptying it, before it marks the dataset. HDF5 empties a file it creates anew even when it then refuses to open it, so asking later would be too late.
- A build marks the dataset before it touches the data, and writes the final manifest last.
- A run holds `dataset.h5` open from before it reads anything until its output is written.
- When a run starts, it checks that the manifest was not written again while it read it.
- Before a run writes output, it checks that the manifest and split are the ones it started on, including when the manifest was written: a rebuild of an unchanged config ends with the same bytes.

## Reading the result

| Exit code | Meaning |
|---|---|
| 0 | Every promise holds. |
| 1 | A promise broke, or `CodeSteps.tla` does not match the real code. |
| 2 | The check could not run. |

- **`BROKEN`**: follow the numbered steps in the code, using the table below. If the code can do each step, it is a real bug: fix the code, not the promise. If it cannot, the model is wrong: correct that step's effect in `SharedDatasets.tla`.
- **`SharedDatasets.tla has no step for`**: the code does an operation the model does not know. Add its effect to `SharedDatasets.tla`, its name to `test_code_steps.py` and its sentence to `WORDS` in `check.py`.
- **`OUT OF DATE`**: the code's order of steps is not the one saved in `CodeSteps.tla`. Follow "Changing the code on purpose".
- **`CANNOT CHECK`**: often a renamed test fixture. They come from `tests/integration/test_dataset_rebuilt_during_run.py` and `tests/integration/test_fit_on_held_out_members.py`.

## Which code it covers

Run the check after changing any of this.

| Step in the model | Code |
|---|---|
| `TakeBuildLock`, `ReleaseBuildLock` | `platform/storage/dataset_hold.py::lock_build` |
| `ClaimData`, `ReleaseClaim` | `platform/storage/dataset_hold.py::claim_from_readers` |
| `OpenMark`, `FillMark` | `platform/storage/manifest_io.py::mark_generation_in_progress` |
| `OpenData`, `FillData` | `platform/storage/array_store.py::Hdf5ArrayStore`, with `platform/sparse_io/hdf5_store.py::Hdf5MemberSink` for CSR |
| `DigestData` to `FillManifest` | `composition/generation/dataset_builder.py::_finish_dataset` |
| `HoldData`, `ReleaseData` | `platform/storage/dataset_hold.py::hold_datasets` |
| `NoteManifest`, `NoteSplit` | `platform/storage/dataset_hold.py::_start_on` |
| `CheckManifest`, `CheckSplit` | `platform/storage/dataset_hold.py::DatasetHold.require_unchanged`; the first `CheckManifest` is in `_start_on` |
| `ReadMembers`, `CheckMembers` | `platform/storage/matrix_members.py::read_matrix_members` |
| `ReadManifest`, `ReadSplit`, `ReadData`, `WriteOutput` | `composition/assignments/compare_method.py::run_compare_unit` |

Paths are under `src/neuralls/`.

## Changing the code on purpose

1. Run `check.py`. It fails with `OUT OF DATE` when the order of steps differs from the saved one in `CodeSteps.tla`.
2. Confirm that each step's effect in `SharedDatasets.tla` and the table above still describe the code.
3. Save the new order with `check.py --write-steps`.
4. Run `check.py --self-test`. It breaks the rules behind the promises one at a time, and each line must say `caught`. This shows that the check can still fail.
5. Commit the check together with the code.

## What a pass does not tell you

- It assumes `build.lock` works. Where a file system ignores that lock, two overlapping builds can corrupt a dataset, and no check in the code notices. Try the locks on a new share before generating on it.
- The steps of a run come from a compare. Training, evaluation and the report use the same hold and the same check, which `tests/integration/test_dataset_rebuilt_during_run.py` tests, but their own order of reads is not modelled.
- That compare fits a POD basis on one dataset and solves on another, and the steps are those on the dataset it solves on. The one it fits on is held, noted and checked by the same code, but its own order of reads is not modelled. The dataset a network was trained on is not held at all: nothing here covers the compare's reads of its split, manifest and members.
- The steps of a build come from an HDF5 dataset, dense and CSR. A zarr build is assumed to take the same order.
- `CheckSplit` could be left out and every promise would still hold: a build replaces the manifest before the split, so `CheckManifest` notices first. The code keeps it for a split changed by hand. The same holds for `CheckMembers`, which the code keeps for a build by an older version that wrote no `members.json` and left an earlier one in place.
- A build killed while it has `dataset.h5` claimed leaves one byte of the file different (HDF5's mark of a file open for writing), although the model says the claim changes nothing. The manifest then still says the dataset is finished, and the file's digest no longer matches the one it names.
- The order of steps is read on Linux. On Windows the locks are assumed to refuse the same opens; only the way HDF5 words a refusal there is tested.
- Raw matrix families, power loss, a clock set back during a run and hand-edited files are left out.

## Files

| File | Role |
|---|---|
| `check.py` | The command: runs everything and explains the result. |
| `../model_check.py` | Downloads and runs TLC, and saves the steps; shared with `verify_trained_models`. |
| `test_code_steps.py` | Reads the steps from the real code. `check.py` runs it; the normal test suite does not. |
| `SharedDatasets.tla` | The model: what each step does, and the promises. |
| `CodeSteps.tla` | The saved order of steps, written by `check.py --write-steps`. |
| `locks.cfg`, `no-data-lock.cfg` | The two situations, and the promises checked in each. |
