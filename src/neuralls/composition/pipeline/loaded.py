"""The checkout's configs as a render reads them: loaded with sentinel roots, no data read.

Every config is loaded with `SymbolicRoots`, so no path in it names a machine's directories. An
operation plans its stages from these alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.pipeline.layout import family_out
from neuralls.domain.pipeline.paths import RepoPath, RootedPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.storage.family_members import MemberRole, member_path
from neuralls.shared.types import DatasetId


@dataclass(frozen=True, slots=True)
class LoadedFamily:
    """A family config loaded with sentinel roots.

    Attributes:
        path: The config file, relative to the checkout; its stem names the family.
        config: The config.
    """

    path: RepoPath
    config: FamilyConfigFile

    @property
    def name(self) -> str:
        """The family's name: its config file's stem."""
        return self.path.path.stem

    @property
    def out(self) -> RootedPath:
        """Where a family of this name writes its members."""
        return family_out(self.name)

    @property
    def directory(self) -> Path:
        """Where its config writes its members, under a sentinel."""
        return self.config.output.dir

    @property
    def construction(self) -> tuple[Path, ...]:
        """The construction members' files."""
        return tuple(
            member_path(self.directory, MemberRole.CONSTRUCTION, seed)
            for seed in self.config.members.construction_seeds
        )

    @property
    def held_out(self) -> tuple[Path, ...]:
        """The held-out members' files."""
        return tuple(
            member_path(self.directory, MemberRole.HELD_OUT, seed)
            for seed in self.config.members.held_out_seeds
        )


@dataclass(frozen=True, slots=True)
class LoadedCase:
    """An experiment's case config loaded with sentinel roots.

    Attributes:
        path: The case config file, relative to the checkout:
            ``configs/cases/<case>/<config>.toml``.
        config: The case.
        datasets: The dataset config of each ``[[datasets]]`` entry, sweep members included,
            in entry order.
        configs: The repository configs it names: each dataset config or sweep spec, each job
            and the dlkit profiles the job merges.
    """

    path: RepoPath
    config: CaseConfig
    datasets: tuple[DataConfigFile, ...]
    configs: tuple[RepoPath, ...]

    @property
    def key(self) -> CaseConfigKey:
        """The experiment: the case directory's name and the config's stem."""
        return CaseConfigKey.of(self.path.path)

    @property
    def plans_systems(self) -> bool:
        """Whether it compares anything; a case that plans no system only trains."""
        return bool(self.config.comparisons or self.config.comparison_sweeps)

    def config_dir(self, roots: SymbolicRoots) -> Path:
        """The directory its registry paths resolve relative to."""
        return roots.repo_root.joinpath(*self.path.path.parent.parts)


class ConflictingDatasetConfigError(ValueError):
    """One dataset id with two different configs in two cases.

    Attributes:
        dataset_id: The id.
        first_case: The case whose config was seen first.
        second_case: The case with the other config.
    """

    def __init__(self, dataset_id: DatasetId, first_case: RepoPath, second_case: RepoPath) -> None:
        super().__init__(
            f"Dataset '{dataset_id}' has one config in '{first_case.render()}' and another in "
            f"'{second_case.render()}'; one id names one dataset."
        )
        self.dataset_id = dataset_id
        self.first_case = first_case
        self.second_case = second_case


@dataclass(frozen=True, slots=True)
class LoadedCheckout:
    """The data configs every experiment shares, and the roots every config was loaded with.

    Attributes:
        roots: The sentinel roots.
        families: Every family config, sorted by name.
        datasets: Every dataset config some case names, one per id, sorted by id.
    """

    roots: SymbolicRoots
    families: tuple[LoadedFamily, ...]
    datasets: tuple[DataConfigFile, ...]

    @classmethod
    def of(
        cls, cases: Sequence[LoadedCase], families: Sequence[LoadedFamily], roots: SymbolicRoots
    ) -> LoadedCheckout:
        """The families and the datasets ``cases`` name.

        Raises:
            ConflictingDatasetConfigError: Two cases name one id with different configs.
        """
        seen: dict[str, tuple[DataConfigFile, RepoPath]] = {}
        for case in cases:
            for config in case.datasets:
                first, first_case = seen.setdefault(config.id, (config, case.path))
                if first != config:
                    raise ConflictingDatasetConfigError(DatasetId(config.id), first_case, case.path)
        return cls(
            roots,
            tuple(sorted(families, key=lambda family: family.name)),
            tuple(seen[dataset_id][0] for dataset_id in sorted(seen)),
        )
