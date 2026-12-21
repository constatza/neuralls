"""A structured-linear case config resolves its datasets, jobs and assignment matrix."""

from __future__ import annotations

from pathlib import Path

from neuralls.composition.assignments.assembler import (
    load_validated_case_config,
)
from neuralls.platform.config.registry import list_assignment_bindings
from neuralls.platform.config.settings import NeurallsSettings


def _write_master_registry(
    path: Path,
    *,
    datasets: list[tuple[str, str]],
    jobs: list[tuple[str, str]],
    experiments: list[tuple[str, str, str]],
) -> Path:
    """Write a minimal case config with explicit tables, and each dataset config its id."""
    lines: list[str] = []

    for dataset_id, dataset_path in datasets:
        dataset_file = path.parent / dataset_path
        dataset_file.parent.mkdir(parents=True, exist_ok=True)
        dataset_file.write_text(f'id = "{dataset_id}"\n', encoding="utf-8")
        lines.extend(["[[datasets]]", f'path = "{Path(dataset_path).as_posix()}"', ""])

    for job_id, job_path in jobs:
        lines.extend(
            [
                "[[jobs]]",
                f'id = "{job_id}"',
                f'path = "{Path(job_path).as_posix()}"',
                "",
            ]
        )

    for experiment_id, dataset_id, job_id in experiments:
        lines.extend(
            [
                "[[assignments]]",
                f'id = "{experiment_id}"',
                f'dataset = "{dataset_id}"',
                f'job = "{job_id}"',
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_default_structured_linear_registry_has_expected_models_and_experiments(
    tmp_path: Path,
    neuralls_settings: NeurallsSettings,
) -> None:
    """A structured-linear registry resolves the intended 3 x 3 experiment matrix."""
    config_path = _write_master_registry(
        tmp_path / "experiments.toml",
        datasets=[
            ("residuals-100", "datasets/residuals-100.toml"),
            ("eig-rhs-smallest", "datasets/eig-rhs-smallest.toml"),
            ("eig-solutions-smallest", "datasets/eig-solutions-smallest.toml"),
        ],
        jobs=[
            ("symmetric", "models/symmetric.toml"),
            ("spd", "models/spd.toml"),
            ("factorized", "models/factorized.toml"),
        ],
        experiments=[
            ("eig-rhs-smallest-symmetric", "eig-rhs-smallest", "symmetric"),
            ("eig-rhs-smallest-spd", "eig-rhs-smallest", "spd"),
            ("eig-rhs-smallest-factorized", "eig-rhs-smallest", "factorized"),
            ("eig-solutions-smallest-symmetric", "eig-solutions-smallest", "symmetric"),
            ("eig-solutions-smallest-spd", "eig-solutions-smallest", "spd"),
            ("eig-solutions-smallest-factorized", "eig-solutions-smallest", "factorized"),
            ("residuals-symmetric", "residuals-100", "symmetric"),
            ("residuals-spd", "residuals-100", "spd"),
            ("residuals-factorized", "residuals-100", "factorized"),
        ],
    )

    cfg, config_dir = load_validated_case_config(config_path, neuralls_settings)
    bindings = list_assignment_bindings(cfg, config_dir)

    assert [entry.id for entry in cfg.jobs] == ["symmetric", "spd", "factorized"]
    assert [entry.id for entry in cfg.datasets] == [
        "residuals-100",
        "eig-rhs-smallest",
        "eig-solutions-smallest",
    ]
    assert [binding.assignment_id for binding in bindings] == [
        "eig-rhs-smallest-symmetric",
        "eig-rhs-smallest-spd",
        "eig-rhs-smallest-factorized",
        "eig-solutions-smallest-symmetric",
        "eig-solutions-smallest-spd",
        "eig-solutions-smallest-factorized",
        "residuals-symmetric",
        "residuals-spd",
        "residuals-factorized",
    ]
