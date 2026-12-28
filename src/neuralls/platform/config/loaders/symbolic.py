"""Load configs as a render does: with sentinel roots, from inside the repository alone.

No stage imports this module: a stage reads its unit with the machine's own roots.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from neuralls.platform.config.context import ConfigContext, SymbolicRoots
from neuralls.platform.config.loaders.case_file import parse_case_file
from neuralls.platform.config.loaders.config_sets import config_set_files
from neuralls.platform.config.loaders.dataset import parse_data_config, read_dataset_source
from neuralls.platform.config.loaders.family import parse_family_config
from neuralls.platform.config.loaders.toml_file import load_raw_toml
from neuralls.platform.config.models.case_file import CaseFile
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import (
    DatasetSource,
    map_source_file,
    source_file,
)
from neuralls.platform.config.models.family import FamilyConfigFile


class ConfigOutsideRepositoryError(ValueError):
    """A symbolic load would read a config outside the repository.

    Configs are read from the checkout, which every machine shares: a config under a data
    root, the home directory or a machine's own directory differs per machine, and in a
    symbolic load a data root and the home are sentinels no file exists under.

    Attributes:
        path: The config's absolute path.
        repo_root: The repository it lies outside of.
    """

    def __init__(self, path: Path, repo_root: Path) -> None:
        self.path = path
        self.repo_root = repo_root
        super().__init__(
            f"The config '{path}' is outside the repository '{repo_root}'; a symbolic load "
            "reads only the case, set, dataset, sweep and family configs of the checkout."
        )


class InvalidCaseConfigError(ValueError):
    """A case config does not hold what a case holds.

    Every case is loaded in one render, so the error says which file is wrong.

    Attributes:
        case: The case config.
    """

    def __init__(self, case: Path, detail: ValidationError) -> None:
        self.case = case
        super().__init__(f"The case '{case}' is wrong: {detail}")


def read_repository_config(path: Path, roots: SymbolicRoots) -> Mapping[str, Any]:
    """`load_raw_toml` for a symbolic load: a config outside the repository is rejected unread.

    Raises:
        ConfigOutsideRepositoryError: ``path`` is not inside ``roots.repo_root`` (lexically).
    """
    if not path.is_relative_to(roots.repo_root):
        raise ConfigOutsideRepositoryError(path, roots.repo_root)
    return load_raw_toml(path)


def load_symbolic_case_file(path: Path, roots: SymbolicRoots) -> CaseFile:
    """Read and validate a whole case TOML, analyses included, with sentinel roots (`SymbolicRoots`).

    Every machine loads the same config: no profile, environment variable, env file or data
    file is read, and every config read (the case and each set, dataset config and sweep spec
    it names) lies inside ``roots.repo_root``.

    Raises:
        ConfigOutsideRepositoryError: The case (once resolved), a set, a dataset config or a
            sweep spec is outside the repository.
        InvalidCaseConfigError: The case config fails its validation.
        Every other error of `parse_case_file` and `load_raw_toml`.
    """
    ctx = ConfigContext.symbolic(path, roots)
    read = partial(read_repository_config, roots=roots)
    try:
        return parse_case_file(dict(read(ctx.config_path)), ctx, read)
    except ValidationError as error:
        raise InvalidCaseConfigError(ctx.config_path, error) from error


def symbolic_config_sets(path: Path, roots: SymbolicRoots) -> tuple[Path, ...]:
    """The set files the case config at ``path`` names; the loaded case holds only their content."""
    ctx = ConfigContext.symbolic(path, roots)
    return config_set_files(read_repository_config(ctx.config_path, roots), ctx)


def load_symbolic_data_config(source: DatasetSource, roots: SymbolicRoots) -> DataConfigFile:
    """Read and validate the dataset config ``source`` names with sentinel roots.

    The symbolic form of `load_data_config`: a sweep member is rendered in memory, and the
    dataset config or sweep spec read (once resolved) must lie inside ``roots.repo_root``.

    Raises:
        ConfigOutsideRepositoryError: The dataset config or sweep spec is outside the
            repository.
    """
    resolved = map_source_file(source, Path.resolve)
    raw = read_dataset_source(resolved, partial(read_repository_config, roots=roots))
    return parse_data_config(raw, ConfigContext.symbolic(source_file(resolved), roots))


def load_symbolic_family_config(path: Path, roots: SymbolicRoots) -> FamilyConfigFile:
    """Read and validate a family config with sentinel roots.

    Raises:
        ConfigOutsideRepositoryError: The family config (once resolved) is outside the
            repository.
    """
    ctx = ConfigContext.symbolic(path, roots)
    return parse_family_config(read_repository_config(ctx.config_path, roots), ctx)
