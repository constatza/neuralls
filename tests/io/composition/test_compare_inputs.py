"""What a compare and a report stage read, from configs on disk, and the check that every compare
input exists, trained models included."""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

from neuralls.composition.assignments.compare_inputs import (
    CompareInputs,
    MissingCompareInputsError,
    compare_inputs,
    require_compare_inputs,
)
from neuralls.composition.assignments.report_inputs import (
    ReferenceNotAMethodError,
    ReportTarget,
    report_inputs,
)
from neuralls.composition.comparison.method_data_origin import (
    Checkpoints,
    InlineFit,
    NoFitData,
    TrainedModel,
)
from neuralls.composition.stale_output import ExperimentStage
from neuralls.domain.benchmarking.selection import ConfiguredReference
from neuralls.domain.pipeline.operation import TRAIN
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.loaders.case_file import load_case_config
from neuralls.platform.config.models.coarsening import NeuralPODCoarseningConfig
from neuralls.platform.config.models.experiments import ReportSettings
from neuralls.platform.config.models.preconditioner import (
    AMGPreconditionerConfig,
)
from neuralls.platform.config.settings import NeurallsSettings
from neuralls.platform.config.units import PreconditionerMethod, narrow_to_method, report_unit
from neuralls.platform.storage.trained_model import TrainedModels
from neuralls.shared.types import AssignmentId, PreconditionerName
from tests.comparison_support import write_dataset_config
from tests.presentation_support import pod_spec

_DATASET_FILES = ("dataset.h5", "split.json", "manifest.json")
_TRAINING_FILES = ("split.json", "manifest.json")
_KEY = CaseConfigKey("toy", "default")
_NET = AssignmentId("net")
_TRAIN_JOB = {
    "run": {
        "type": "train",
        "seed": 42,
        "precision": "64",
        "training": "../profiles/training.toml",
    },
    "model": {
        "class": "ScaleEquivariantFFNN",
        "module_path": "dlkit.nn",
        "hidden_size": 2,
        "num_layers": 1,
    },
    "data": {"class": "FlexibleDataset", "module": {"class": "ArrayDataModule"}},
}
"""A train job whose training section is a profile file, which dlkit merges when compare and
report load the job, so both stages read it."""


@pytest.fixture
def settings(tmp_path: Path) -> NeurallsSettings:
    return NeurallsSettings(
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed", output_dir=tmp_path / "out"
    )


@pytest.fixture
def case_path(tmp_path: Path) -> Path:
    """Jacobi, a POD-CG method fitted on ``fit`` and the network ``net`` trained on ``train``,
    solved on ``eval`` with a raw-LHS RHS."""
    configs = tmp_path / "configs"
    (configs / "datasets").mkdir(parents=True)
    (configs / "jobs").mkdir()
    (configs / "profiles").mkdir()
    (configs / "profiles" / "training.toml").write_text(
        tomli_w.dumps({"training": {"trainer": {"max_epochs": 1, "accelerator": "cpu"}}}),
        encoding="utf-8",
    )
    (configs / "cases" / "toy").mkdir(parents=True)
    write_dataset_config(configs / "datasets" / "fit.toml", "fit")
    write_dataset_config(configs / "datasets" / "eval.toml", "eval")
    write_dataset_config(configs / "datasets" / "train.toml", "train")
    (configs / "jobs" / "pod.toml").write_text(
        tomli_w.dumps({"run": {"type": "pod"}, "pod": {"rank": 2}}), encoding="utf-8"
    )
    (configs / "jobs" / "net.toml").write_text(tomli_w.dumps(_TRAIN_JOB), encoding="utf-8")
    case = configs / "cases" / "toy" / "default.toml"
    raw_lhs = {"kind": "raw_lhs", "path": "${NEURALLS_RAW_DIR}/lhs.txt", "row_kind": "standard"}
    case.write_text(
        tomli_w.dumps(
            {
                "comparison_baseline": {
                    "preconditioners": [{"type": "jacobi"}],
                },
                "datasets": [
                    {"path": "../../datasets/fit.toml"},
                    {"path": "../../datasets/eval.toml"},
                    {"path": "../../datasets/train.toml"},
                ],
                "jobs": [
                    {"id": "pod", "path": "../../jobs/pod.toml"},
                    {"id": "net", "path": "../../jobs/net.toml", "architecture": "Tiny Net"},
                ],
                "assignments": [
                    {"dataset": "fit", "job": "pod"},
                    {"id": str(_NET), "dataset": "train", "job": "net"},
                ],
                "comparisons": [
                    {"matrix_dataset": "eval", "rhs_source": {"kind": "gaussian"}},
                    {"matrix_dataset": "eval", "rhs_source": raw_lhs},
                ],
            }
        ),
        encoding="utf-8",
    )
    return case


def test_compare_inputs_name_its_datasets_trained_models_and_raw_vectors(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    case = load_case_config(case_path, settings)
    processed = tmp_path / "processed"

    models = TrainedModels(_KEY, settings.output_dir, tmp_path)

    inputs = compare_inputs(case, case_path.parent, settings, models)

    net = models.files(_NET)
    assert inputs == CompareInputs(
        dataset_dirs=(processed / "eval", processed / "fit"),
        training_dataset_dirs=(processed / "train",),
        member_dataset_dirs=(processed / "fit", processed / "eval", processed / "train"),
        trained_models=(net.checkpoint, net.fit_record),
        raw_vectors=(tmp_path / "raw" / "lhs.txt",),
    )
    with pytest.raises(MissingCompareInputsError) as raised:
        require_compare_inputs(inputs, _KEY)
    assert raised.value.missing == (
        *(processed / "eval" / file for file in _DATASET_FILES),
        *(processed / "fit" / file for file in _DATASET_FILES),
        *(processed / "train" / file for file in _TRAINING_FILES),
        *(processed / name / "members.json" for name in ("fit", "eval", "train")),
        *inputs.trained_models,
        *inputs.raw_vectors,
    )


def test_a_learned_basiss_parameter_dataset_is_held_like_a_fit_dataset(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    """Its network's checkpoint does not pin those rows, so only the dataset's version, kept
    for every held dataset, shows a result made from an earlier build of them."""
    parameters = tmp_path / "processed" / "parameters"
    case = load_case_config(case_path, settings)
    learned = AMGPreconditionerConfig(
        coarsening=NeuralPODCoarseningConfig(
            dataset_dir=parameters, input_names=("mu",), rank=2, assignment=_NET
        )
    )
    compare = case.compare.model_copy(update={"preconditioners": [learned]})
    unit = narrow_to_method(
        case.model_copy(update={"compare": compare}), PreconditionerMethod(learned.name)
    )
    models = TrainedModels(_KEY, settings.output_dir, tmp_path)

    assert compare_inputs(unit, case_path.parent, settings, models).dataset_dirs == (
        tmp_path / "processed" / "eval",
        parameters,
    )


def test_report_inputs_name_each_methods_result_the_recorded_splits_and_the_fit_timings(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    """A fitted or trained method is charged its dataset's generation, so its timing is an input;
    a trained one is charged its training wall time, so its fit record is one too."""
    unit = report_unit(load_case_config(case_path, settings))
    processed = tmp_path / "processed"

    inputs = report_inputs(
        unit,
        case_path.parent,
        settings,
        checkout=tmp_path,
        target=ReportTarget(_KEY),
    )

    pod = pod_spec(processed / "fit", 2)
    net = TrainedModel(
        _NET,
        TrainedModels(_KEY, settings.output_dir, tmp_path).files(_NET),
        processed / "train",
        ExperimentStage(CaseConfigKey("toy", "default"), TRAIN, "net"),
    )
    results = tmp_path / "results" / "toy" / "default" / "compare"
    timings = tmp_path / "timings" / "datasets"
    assert (inputs.dataset_dirs, inputs.fit_timings, inputs.fit_records) == (
        (processed / "fit", processed / "eval", processed / "train"),
        {
            processed / "fit": timings / "fit.toml",
            processed / "train": timings / "train.toml",
        },
        (net.files.fit_record,),
    )
    assert [(method.result, method.source) for method in inputs.methods] == [
        (results / "jacobi", NoFitData()),
        (results / pod.name, InlineFit(pod.coarsening)),
        (results / "neural_assignment_net", Checkpoints((net,))),
    ]


def test_a_reference_that_is_no_method_of_the_report_is_refused_before_any_stage_runs(
    tmp_path: Path, case_path: Path, settings: NeurallsSettings
) -> None:
    unit = report_unit(load_case_config(case_path, settings))
    typo = PreconditionerName("jacobbi")
    misreferenced = unit.model_copy(
        update={"report": ReportSettings(reference_preconditioner=ConfiguredReference(typo))}
    )
    pod = pod_spec(tmp_path / "processed" / "fit", 2)

    with pytest.raises(ReferenceNotAMethodError) as raised:
        report_inputs(
            misreferenced, case_path.parent, settings, checkout=tmp_path, target=ReportTarget(_KEY)
        )

    assert (raised.value.reference, raised.value.methods) == (
        typo,
        sorted(PreconditionerName(name) for name in ("jacobi", pod.name, "neural_assignment_net")),
    )
