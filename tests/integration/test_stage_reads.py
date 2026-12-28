"""Every stage reads only what its ``dvc.yaml`` entry declares, so DVC reruns it when it must.

A toy pipeline with a stage of every operation runs in this process, each stage under a log of
the files it opens. A file it opens that is no dep, no out and not on the short list below is an
input DVC does not know: a change to it would leave a stale result unmarked.

The log sees this process alone. The modules a stage imports are not checked here, since every
operation is imported before the first stage runs; ``tests/architecture/test_code_closures.py``
checks the closures its code dep holds.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest
from dlkit.infrastructure.config.environment import env as dlkit_env
from matplotlib.figure import Figure
from tests.architecture_support import REPO_ROOT
from tests.io_guard import TESTS_DIR, recorded_reads
from tests.toy_checkout_support import render_toy_checkout

from neuralls.composition.pipeline.layout import MACHINE_VARS_FILE, RUNTIME_VERSIONS_FILE
from neuralls.composition.pipeline.machine import write_machine
from neuralls.composition.pipeline.operations.registry import KINDS
from neuralls.composition.pipeline.stage_runner import run_unit
from neuralls.domain.pipeline.operation import COMPARE, TRAIN, OperationName
from neuralls.domain.pipeline.paths import DataRoot, RepoPath, RootedPath
from neuralls.domain.pipeline.stage import Stage
from neuralls.platform.config.checkout import CheckoutRoot
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.unit_file import read_unit
from neuralls.platform.reporting.result_envelope import Completed, read_outcome
from neuralls.platform.storage.trained_model import (
    CHECKPOINT_FILENAME,
    checkpoint_archive,
    checkpoint_md5,
)

pytestmark = pytest.mark.integration

MEMBERS = "${NEURALLS_RAW_DIR}/families/toy"
FINE_MEMBERS = "${NEURALLS_RAW_DIR}/families/toy-fine"
RAW_SOLUTION = "solution.txt"
RAW_RHS = "rhs.txt"
PARAMETERS_DIR = "parameters"
ARCHIVE_DIR = "solutions"
SIDE = 5
FINE_SIDE = 9
N_DOFS = (SIDE - 1) ** 2


def _dataset(
    name: str, members: str, strategy: str, test_ratio: float, family: str = MEMBERS
) -> dict[str, object]:
    return {
        "id": name,
        "source": {"problem": "Toy", "matrix_path": f"{family}/{members}/*.npz"},
        "generation": {"strategy": [{"name": strategy, "samples": 12}]},
        "split": {"test_ratio": test_ratio, "val_ratio": 0.0 if test_ratio else 0.25},
        "output": {"dataset_format": "hdf5"},
    }


NETWORK: dict[str, object] = {
    "model": {
        "class": "ScaleEquivariantFFNN",
        "module_path": "dlkit.nn",
        "hidden_size": 2,
        "num_layers": 1,
    },
    "data": {
        "class": "FlexibleDataset",
        "batch_size": 4,
        "num_workers": 0,
        "module": {"class": "ArrayDataModule"},
    },
}
"""The model and data sections of every network job."""


def _family(side: int, members: str) -> dict[str, object]:
    return {
        "family": {
            "kind": "rotated_anisotropy",
            "side": side,
            "eps": 1e-2,
            "angle_deg": [20.0, 40.0],
        },
        "members": {"construction_seeds": [0, 1, 2, 3], "held_out_seeds": list(range(100, 112))},
        "output": {"dir": members},
    }


def _gaussian_sweep(dataset: str) -> dict[str, object]:
    return {
        "id_prefix": "gaussian",
        "matrix_dataset": dataset,
        "rhs_source": {"kind": "gaussian"},
        "seed": 0,
        "selector": {"kind": "first_n", "n": 2},
    }


def _jacobi_case(dataset: str) -> dict[str, object]:
    """Jacobi alone on the held-out members of ``dataset``: one size of the scaling analysis."""
    return {
        "comparison_baseline": {"max_iterations": 20, "preconditioners": [{"type": "jacobi"}]},
        "datasets": [{"path": f"../../datasets/{dataset}.toml"}],
        "comparison_sweeps": [_gaussian_sweep(dataset)],
    }


CONFIGS: dict[str, dict[str, object]] = {
    "families/toy.toml": _family(SIDE, MEMBERS),
    "families/toy-fine.toml": _family(FINE_SIDE, FINE_MEMBERS),
    "datasets/train.toml": _dataset("train", "construction", "gaussian_forward", 0.0),
    "datasets/eval.toml": _dataset("eval", "held-out", "gaussian_forward", 1.0),
    "datasets/eval-fine.toml": _dataset(
        "eval-fine", "held-out", "gaussian_forward", 1.0, FINE_MEMBERS
    ),
    "datasets/archived.toml": {
        **_dataset("archived", "construction", "", 0.0),
        "source": {
            "problem": "Toy",
            "matrix_path": f"{MEMBERS}/construction/*.npz",
            "parameters_paths": [f"${{NEURALLS_RAW_DIR}}/{PARAMETERS_DIR}/mu_*.txt"],
        },
        "generation": {
            "strategy": [
                {
                    "name": "solution_archive",
                    "samples": -1,
                    "solutions_glob": f"${{NEURALLS_RAW_DIR}}/{ARCHIVE_DIR}/x_*.txt",
                }
            ]
        },
    },
    "jobs/net.toml": {
        "run": {
            "type": "train",
            "seed": 0,
            "precision": "64",
            "training": "../profiles/training.toml",
        },
        **NETWORK,
    },
    "jobs/search.toml": {
        "run": {
            "type": "search",
            "seed": 0,
            "precision": "64",
            "training": "../profiles/training.toml",
        },
        **NETWORK,
        "search": {
            "objective": "val/loss",
            "n_trials": 1,
            "space": {"model.num_layers": {"type": "int", "low": 1, "high": 2}},
        },
    },
    "jobs/pod.toml": {"run": {"type": "pod"}, "pod": {"rank": 2}},
    "jobs/local.toml": {
        "run": {"type": "pod"},
        "pod": {"kind": "local_sa", "n_levels": 2, "ritz_per_member": 2, "eta": 0.9, "theta": 0.08},
    },
    "profiles/training.toml": {
        "training": {
            "trainer": {
                "max_epochs": 1,
                "accelerator": "cpu",
                "callbacks": [{"name": "ModelCheckpoint", "monitor": "val/loss"}],
            },
        }
    },
    "cases/toy/audit.toml": {
        "comparison_baseline": {
            "max_iterations": 20,
            "fit_device": "cpu",
            "preconditioners": [
                {"type": "jacobi"},
                {
                    "type": "amg",
                    "coarsening": {
                        "method": "neural_pod",
                        "dataset_dir": "${NEURALLS_PROCESSED_DIR}/archived",
                        "assignment": "net-train",
                        "input_names": ["x"],
                        "rank": 3,
                    },
                },
            ],
        },
        "datasets": [
            {"path": f"../../datasets/{name}.toml"} for name in ("train", "archived", "eval")
        ],
        "jobs": [
            {"id": "net", "path": "../../jobs/net.toml", "architecture": "Tiny Net"},
            {"id": "search", "path": "../../jobs/search.toml", "architecture": "Tiny Net"},
            {"id": "pod", "path": "../../jobs/pod.toml"},
            {"id": "local", "path": "../../jobs/local.toml"},
        ],
        "assignments": [
            {"dataset": "train", "job": "net"},
            {"dataset": "train", "job": "search"},
            {"dataset": "train", "job": "pod"},
            {"dataset": "train", "job": "local"},
        ],
        "comparison_sweeps": [
            {
                "id_prefix": name,
                "matrix_dataset": "eval",
                "rhs_source": rhs_source,
                "seed": 0,
                "selector": {"kind": "first_n", "n": 2},
            }
            for name, rhs_source in (
                ("gaussian", {"kind": "gaussian"}),
                (
                    "stored",
                    {
                        "kind": "raw_lhs",
                        "path": f"${{NEURALLS_RAW_DIR}}/{RAW_SOLUTION}",
                        "row_kind": "standard",
                    },
                ),
                (
                    "measured",
                    {
                        "kind": "raw_rhs",
                        "path": f"${{NEURALLS_RAW_DIR}}/{RAW_RHS}",
                        "row_kind": "standard",
                    },
                ),
            )
        ],
    },
    "cases/toy/coarse.toml": _jacobi_case("eval"),
    "cases/toy/fine.toml": _jacobi_case("eval-fine"),
    "cases/toy/sizes.toml": {
        "analyses": [
            {
                "kind": "scaling",
                "id": "dofs",
                "points": [{"experiment": "toy/coarse"}, {"experiment": "toy/fine"}],
            }
        ]
    },
}
"""At least one stage of every operation, and each kind of input a stage opens by itself.

A family; three datasets over its members, one of them of archived solutions with parameter
arrays; a trained and a searched network, a POD basis and a local prolongator fitted on one
dataset, and a POD basis of what the network predicts from the parameters of the archived one;
their comparison with Jacobi on the third dataset, for a drawn right-hand side, a stored solution
and a stored right-hand side. Jacobi again on the held-out members of the family at two mesh
sizes, and the scaling analysis over those two reports."""


@pytest.fixture(scope="module")
def tracking_store(tmp_path_factory: pytest.TempPathFactory, mlflow_db_template: Path) -> Path:
    """The SQLite file of the machine's tracking store."""
    store = tmp_path_factory.mktemp("tracking") / "mlflow.db"
    copy2(mlflow_db_template, store)
    return store


@pytest.fixture(scope="module")
def machine(
    tmp_path_factory: pytest.TempPathFactory, tracking_store: Path
) -> Iterator[NeurallsSettings]:
    """The data roots of a machine whose dlkit and MLflow keep their files in temporary places."""
    root = tmp_path_factory.mktemp("machine")
    (root / "raw").mkdir()
    archived = np.random.default_rng(0).normal(size=(4, N_DOFS))
    np.savetxt(root / "raw" / RAW_SOLUTION, np.ones(N_DOFS))
    np.savetxt(root / "raw" / RAW_RHS, np.ones(N_DOFS))
    (root / "raw" / ARCHIVE_DIR).mkdir()
    (root / "raw" / PARAMETERS_DIR).mkdir()
    for index, solution in enumerate(archived):
        np.savetxt(root / "raw" / ARCHIVE_DIR / f"x_{index}.txt", solution)
        np.savetxt(root / "raw" / PARAMETERS_DIR / f"mu_{index}.txt", solution)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tracking_store.as_posix()}")
        patch.setattr(dlkit_env, "internal_dir", str(root / "dlkit"), raising=False)
        patch.setattr(Figure, "savefig", lambda _figure, target, **_: Path(target).touch())
        yield NeurallsSettings(
            raw_dir=root / "raw",
            processed_dir=root / "processed",
            output_dir=root / "output",
            archive_dir=root / "archive",
        )


def _of_every_stage(checkout: Path) -> tuple[Path, ...]:
    """What any stage may read besides its deps and outs, each for a reason that is not its work."""
    return (
        # The interpreter and the installed packages: the runtime versions dep pins them.
        Path(sys.prefix),
        Path(sys.base_prefix),
        # Python source: the code dep holds it, and its closures have their own test. PyTorch
        # reads the lines of its callers, this file included, for a stack trace.
        REPO_ROOT / "src",
        TESTS_DIR,
        # The kernel's view of the machine, which a timed stage's params dep records.
        Path("/proc"),
        Path("/sys"),
        # What `neuralls stage` checks before any work; a mismatch stops the stage.
        checkout.joinpath(*MACHINE_VARS_FILE.path.parts),
        checkout.joinpath(*RUNTIME_VERSIONS_FILE.path.parts),
    )


def _read_to_log_a_training(path: Path, checkout: Path, store: Path) -> bool:
    """Whether MLflow reads ``path`` to log a run, which is for viewing: no out comes from it.

    It opens its store, the repository whose commit it tags the run with, and the lock file whose
    package indexes the logged model's requirements name.
    """
    return path in (store, checkout / "uv.lock") or ".git" in path.parts


def _declared(stage: Stage, checkout: Path, machine: NeurallsSettings) -> tuple[Path, ...]:
    """The stage's deps and outs, and the archived copy of each checkpoint among them.

    The archive names a copy by the md5 of its bytes, and a stage checks both against the
    checkpoint it declares before it loads the copy.
    """
    roots = {
        DataRoot.RAW: machine.raw_dir,
        DataRoot.PROCESSED: machine.processed_dir,
        DataRoot.OUTPUT: machine.output_dir,
    }

    def absolute(path: RepoPath | RootedPath) -> Path:
        match path:
            case RepoPath():
                return checkout.joinpath(*path.path.parts)
            case RootedPath():
                return Path(str(roots[path.root])).joinpath(*path.relative.parts)

    paths = tuple(absolute(named.path) for named in (*stage.path_deps(), *stage.outs))
    archive = checkpoint_archive(machine)
    checkpoints = (path for path in paths if path.name == CHECKPOINT_FILENAME and path.is_file())
    return (*paths, *(archive.path(checkpoint_md5(path)) for path in checkpoints))


def _reads_an_out_of(stage: Stage, producer: Stage) -> bool:
    """Whether a dep of ``stage`` is an out of ``producer`` or lies inside one."""
    outs = [out.render() for out in producer.outs]
    return any(
        dep.path.render() == out or dep.path.render().startswith(f"{out}/")
        for dep in stage.path_deps()
        for out in outs
    )


def _in_dependency_order(stages: Sequence[Stage]) -> list[Stage]:
    """``stages`` with each one after every stage that writes one of its deps, as DVC runs them.

    The render orders the stages of one file and sorts the files by name, which says nothing
    about a stage that reads the out of another experiment's.
    """
    pending, ordered = list(stages), []
    while pending:
        ready = next(
            stage
            for stage in pending
            if not any(_reads_an_out_of(stage, other) for other in pending if other is not stage)
        )
        pending.remove(ready)
        ordered.append(ready)
    return ordered


@pytest.fixture(scope="module")
def undeclared_reads(
    tmp_path_factory: pytest.TempPathFactory, machine: NeurallsSettings, tracking_store: Path
) -> dict[OperationName, dict[str, list[Path]]]:
    """What each stage of the toy pipeline read without declaring it, by operation and stage."""
    checkout = tmp_path_factory.mktemp("checkout")
    (checkout / ".git").mkdir()
    rendered = render_toy_checkout(checkout, CONFIGS)
    write_machine(CheckoutRoot(checkout), machine, 1)
    found: dict[OperationName, dict[str, list[Path]]] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(checkout)
        for stage in _in_dependency_order(
            [stage for file in rendered.files for stage in file.graph.stages]
        ):
            unit = checkout / stage.cmd[-1]
            operation = read_unit(unit).operation
            with recorded_reads() as log:
                run = run_unit(unit, machine)
            if operation == COMPARE:
                # A method that fails is a result too, but one that read only part of its inputs.
                assert [read_outcome(result) for result in run.written] == [Completed()]
            assert unit in log.read
            known = (*_declared(stage, checkout, machine), *_of_every_stage(checkout))
            found.setdefault(operation, {})[stage.name.value] = [
                path
                for path in log.read
                if not any(path.is_relative_to(root) for root in known)
                and not (
                    operation == TRAIN and _read_to_log_a_training(path, checkout, tracking_store)
                )
            ]
    return found


@pytest.mark.parametrize("operation", KINDS, ids=lambda name: name.value)
def test_a_stage_reads_only_what_it_declares(
    operation: OperationName, undeclared_reads: dict[OperationName, dict[str, list[Path]]]
) -> None:
    assert operation in undeclared_reads, "give CONFIGS a stage of the new operation"
    reads = undeclared_reads[operation]
    assert reads == {stage: [] for stage in reads}
