"""A rendered stage as plain values, for tests that compare whole stages."""

from __future__ import annotations

from neuralls.domain.pipeline.stage import Stage

LAUNCHER = ("python", "-m", "neuralls")
UNCACHED = "UncachedOut"
CACHED = "CachedOut"
RUNTIME_VERSIONS = "pipeline/runtime-versions.toml"
MACHINE_DEP = ("pipeline/machine.yaml", ("machine",))


def stage_tuple(stage: Stage) -> tuple[object, ...]:
    """Name, command, path deps, params deps and outs of ``stage``."""
    return (
        stage.name.value,
        stage.command_line(),
        tuple(dep.path.render() for dep in stage.path_deps()),
        tuple((dep.file.render(), dep.keys) for dep in stage.params_deps()),
        tuple((type(out).__name__, out.render()) for out in stage.outs),
    )


def dataset_files(dataset_id: str) -> tuple[str, ...]:
    """The files of a dataset every stage that runs on its rows reads."""
    return tuple(
        f"${{roots.processed}}/{dataset_id}/{file}"
        for file in ("dataset.h5", "split.json", "manifest.json")
    )


def dataset_outs(dataset_id: str) -> tuple[str, ...]:
    """Every file a dataset stage writes into its dataset directory, in out order."""
    return tuple(
        f"${{roots.processed}}/{dataset_id}/{file}"
        for file in ("dataset.h5", "split.json", "members.json", "manifest.json")
    )
