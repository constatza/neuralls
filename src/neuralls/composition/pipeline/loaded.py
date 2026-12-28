"""The checkout's configs as a render reads them: loaded with sentinel roots, no data read.

Every config is loaded with `SymbolicRoots`, so no path in it names a machine's directories. An
operation plans its stages from these alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from neuralls.composition.pipeline.layout import family_out
from neuralls.domain.pipeline.paths import RepoPath, RootedPath
from neuralls.platform.config.case_path import CaseConfigKey
from neuralls.platform.config.context import SymbolicRoots
from neuralls.platform.config.models.case_file import CaseFile
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.pipeline_files import job_unit_path
from neuralls.platform.config.unit_file import TomlValue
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
class LoadedJob:
    """A job a case names.

    Attributes:
        id: Its id, which names its unit.
        document: Its TOML mapping with every dlkit profile merged in (`read_merged_job`).
    """

    id: str
    document: Mapping[str, TomlValue]

    @property
    def unit(self) -> RepoPath:
        """The unit file every stage that loads the job reads."""
        return job_unit_path(self.id)


@dataclass(frozen=True, slots=True)
class LoadedCase:
    """An experiment's case config loaded with sentinel roots.

    Attributes:
        path: The case config file, relative to the checkout:
            ``configs/cases/<case>/<config>.toml``.
        file: The whole case file: the case and its analyses.
        datasets: The dataset config of each ``[[datasets]]`` entry, sweep members included,
            in entry order.
        jobs: The job of each ``[[jobs]]`` entry, in entry order.
        configs: The repository configs it names: each dataset config or sweep spec, each job
            and the dlkit profiles the job merges.
    """

    path: RepoPath
    file: CaseFile
    datasets: tuple[DataConfigFile, ...]
    jobs: tuple[LoadedJob, ...]
    configs: tuple[RepoPath, ...]

    @property
    def config(self) -> CaseConfig:
        """The case its train, compare and report stages are narrowed from."""
        return self.file.case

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


class ConflictingJobConfigError(ValueError):
    """One job id with two different jobs in two cases, or twice in one.

    Attributes:
        job_id: The id.
        first_case: The case whose job was seen first.
        second_case: The case with the other job.
    """

    def __init__(self, job_id: str, first_case: RepoPath, second_case: RepoPath) -> None:
        super().__init__(
            f"Job '{job_id}' is one job in '{first_case.render()}' and another in "
            f"'{second_case.render()}'; one id names one job, so rename one of them."
        )
        self.job_id = job_id
        self.first_case = first_case
        self.second_case = second_case


@dataclass(frozen=True, slots=True)
class LoadedCheckout:
    """The data configs every experiment shares, and the roots every config was loaded with.

    Attributes:
        roots: The sentinel roots.
        families: Every family config, sorted by name.
        datasets: Every dataset config some case names, one per id, sorted by id.
        jobs: Every job some case names, one per id, sorted by id.
        reported: Every experiment that has a report stage, which an analysis of another
            case may read.
    """

    roots: SymbolicRoots
    families: tuple[LoadedFamily, ...]
    datasets: tuple[DataConfigFile, ...]
    jobs: tuple[LoadedJob, ...]
    reported: frozenset[CaseConfigKey]

    @classmethod
    def of(
        cls, cases: Sequence[LoadedCase], families: Sequence[LoadedFamily], roots: SymbolicRoots
    ) -> LoadedCheckout:
        """The families, the datasets and jobs ``cases`` name, and those of them with a report.

        Raises:
            ConflictingDatasetConfigError: Two cases name one id with different configs.
            ConflictingJobConfigError: Two cases name one id with different jobs.
        """
        seen: dict[str, tuple[DataConfigFile, RepoPath]] = {}
        for case in cases:
            for config in case.datasets:
                first, first_case = seen.setdefault(config.id, (config, case.path))
                if first != config:
                    raise ConflictingDatasetConfigError(DatasetId(config.id), first_case, case.path)
        jobs: dict[str, tuple[LoadedJob, RepoPath]] = {}
        for case in cases:
            for job in case.jobs:
                first_job, first_case = jobs.setdefault(job.id, (job, case.path))
                if first_job != job:
                    raise ConflictingJobConfigError(job.id, first_case, case.path)
        return cls(
            roots,
            tuple(sorted(families, key=lambda family: family.name)),
            tuple(seen[dataset_id][0] for dataset_id in sorted(seen)),
            tuple(jobs[job_id][0] for job_id in sorted(jobs)),
            frozenset(case.key for case in cases if case.plans_systems),
        )
