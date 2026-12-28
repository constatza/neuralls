"""Write a stage unit's config back as TOML, naming no machine's directories.

`unit_file.unit_document` puts the header naming the unit's operation before it.

A unit is a config loaded with sentinel roots: a case (`units.py`, `load_symbolic_case_file`),
a dataset config (`load_symbolic_data_config`) or a family config
(`load_symbolic_family_config`). Its data-root paths lie under sentinels and every other
relative path is anchored in the repository. `case_unit_document`, `data_unit_document` and
`family_unit_document` turn it back into the mapping its file holds, through one walk over
the config model, so the written unit reads back to an equal config and is the same file on
every machine. A path under a sentinel is written as its ``${NEURALLS_*}`` placeholder, a path
in the repository relative to the unit file's directory, and any other absolute path (a home
directory, a machine's own directory) is an error, since another machine could not read it.
A path a model holds as text (a glob, or a path field typed as text) is marked by
`PATH_TEXT` in its field's metadata and written like any other path; unmarked text is written
verbatim, so whether a text is a path never depends on how the running OS parses it.

A dataset unit of a sweep member is the member's whole rendered dataset config, so the
stage that builds it reads one file.

Every field is written, defaults included: a unit states exactly what its stage reads, so
a changed source-code default shows in the unit's diff instead of silently changing a run. The
exceptions are by part, not by default: a train unit (`train_unit_document`) leaves out the
systems and the compare and report settings, a compare unit (`compare_unit_document`) the
report settings and the notation, and an analysis unit (`analysis_unit_document`) everything
but its analysis and the notation; only an analysis unit writes ``[[analyses]]``, which is no
field of the case the other units are narrowed from. What a unit leaves out loads back as its
defaults and can never rerun the stage.

A case unit names its datasets and jobs by their rendered data-level units (`dataset_unit_path`,
`job_unit_path`), never by the configs they were written from: `cited_units` lists those files,
the stage's deps. So a comment or an unused key of a config reruns nothing.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from pathlib import Path

from pydantic import BaseModel

from neuralls.domain.pipeline.paths import RepoPath
from neuralls.platform.config.context import PATH_TEXT, SymbolicRoots
from neuralls.platform.config.models.case_file import ANALYSES_TABLE, CaseFile
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.dataset_source import (
    DatasetFile,
    DatasetSource,
    DatasetUnit,
    SweepMember,
    dataset_source_to_toml,
)
from neuralls.platform.config.models.experiments import (
    COMPARISON_BASELINE_TABLE,
    CaseConfig,
    DatasetEntry,
    JobEntry,
    comparison_baseline_table,
)
from neuralls.platform.config.models.family import FamilyConfigFile
from neuralls.platform.config.models.preconditioner import iter_checkpoint_refs
from neuralls.platform.config.pipeline_files import dataset_unit_path, job_unit_path
from neuralls.platform.config.unit_file import TomlValue
from neuralls.shared.types import AssignmentId

_DATASETS_FIELD = "datasets"
_JOBS_FIELD = "jobs"
_JOB_PATH_FIELD = "path"
_COMPARE_FIELD = "compare"
_REPORT_FIELD = "report"
_PRESENTATION_FIELD = "presentation"
_CASE_FIELDS_WRITTEN_APART = frozenset(
    {
        _DATASETS_FIELD,
        _JOBS_FIELD,
        _COMPARE_FIELD,
        _REPORT_FIELD,
        _PRESENTATION_FIELD,
    }
)
"""Case fields whose TOML shape is not their model's: the ``[[datasets]]`` and ``[[jobs]]`` entries,
which name their units, and the one ``[comparison_baseline]`` table the compare, report and notation parts share."""
_TRAIN_UNIT_FIELDS_LEFT_OUT = frozenset({"comparisons", "comparison_sweeps"})
"""Case fields a train unit does not write: training reads no system."""
_DATASET_ENTRY_FIELDS_WRITTEN_APART = frozenset({"id", "source"})
"""A ``[[datasets]]`` entry writes its unit as a flat key and no ``id``: the loader reads the
id from the dataset config, and rejects an entry that sets one."""


class _Text(Enum):
    """How a field's text leaves are written: verbatim, or as paths (`PATH_TEXT`)."""

    VERBATIM = auto()
    PATH = auto()


class StrayAbsolutePathError(ValueError):
    """A unit path is under no data root and outside the repository: only one machine has it.

    Attributes:
        path: The absolute path.
        field: Where the unit holds it, as a dotted TOML location (``jobs[0].path``).
    """

    def __init__(self, path: Path, field: str) -> None:
        self.path = path
        self.field = field
        super().__init__(
            f"{field} names '{path}', which is under no data root and outside the repository; "
            "a unit names a path by a ${NEURALLS_*} root or inside the repository."
        )


class PathDumpedAsTextError(TypeError):
    """A path field's serializer dumps it as something other than a path.

    Every unit path is written by `UnitLocation.path_text`; a dump that is already text
    would be written verbatim, an absolute path of one machine included.

    Attributes:
        field: The dotted TOML location of the field.
        dumped: What its serializer returned.
    """

    def __init__(self, field: str, dumped: object) -> None:
        self.field = field
        self.dumped = dumped
        super().__init__(f"{field} holds a path its serializer dumps as {dumped!r}, not a path.")


class UnwritableNullError(TypeError):
    """A field dumps as None but holds a value other than its default.

    TOML has no null, so the field would be left out and load back as its default.

    Attributes:
        field: The dotted TOML location of the field.
    """

    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(
            f"{field} dumps as None, which TOML cannot write, and leaving it out loads its "
            "default, which it does not hold."
        )


class UnitOutsideRepositoryError(ValueError):
    """A unit file is placed outside the repository whose configs it names relative to itself."""

    def __init__(self, unit_path: Path, repo_root: Path) -> None:
        self.unit_path = unit_path
        self.repo_root = repo_root
        super().__init__(f"The unit '{unit_path}' is outside the repository '{repo_root}'.")


@dataclass(frozen=True, slots=True)
class UnitLocation:
    """Where a unit file is written: inside the repository of ``roots``.

    Attributes:
        path: The unit file, absolute since it is inside ``roots.repo_root``.
        roots: The sentinel roots the unit's config was loaded with.

    Raises:
        UnitOutsideRepositoryError: ``path`` is not inside ``roots.repo_root``.
    """

    path: Path
    roots: SymbolicRoots

    def __post_init__(self) -> None:
        """Reject a unit outside the repository: its relative paths would name no checkout."""
        if not self.path.is_relative_to(self.roots.repo_root):
            raise UnitOutsideRepositoryError(self.path, self.roots.repo_root)

    def absolute(self, path: RepoPath) -> Path:
        """``path`` in the repository of ``roots``."""
        return self.roots.repo_root.joinpath(*path.path.parts)

    def path_text(self, path: Path, field: str) -> str:
        """How the unit file writes ``path``, the value of ``field``; lexical, reads no disk.

        A path under a data root's sentinel is the root's placeholder, followed by the
        posix path below it (``${NEURALLS_PROCESSED_DIR}/pod-ds``; the root itself is the
        bare placeholder). A path in the repository is posix and relative to the unit's
        directory, climbing with ``..`` where needed.

        Raises:
            StrayAbsolutePathError: ``path`` is under no sentinel and outside the repository,
                such as one under the home sentinel.
        """
        variable = self.roots.data_root_of(path)
        if variable is not None:
            below = path.relative_to(self.roots.sentinels[variable])
            if below == Path():
                return variable.placeholder
            return f"{variable.placeholder}/{below.as_posix()}"
        if path.is_relative_to(self.roots.repo_root):
            return Path(os.path.relpath(path, self.path.parent)).as_posix()
        raise StrayAbsolutePathError(path, field)


class CheckpointJobConfigError(ValueError):
    """A checkpoint ref with its own ``config_path``, a job config of no ``[[jobs]]`` entry.

    A stage reads a job only as its rendered unit, which is written per ``[[jobs]]`` entry.

    Attributes:
        assignment: The assignment whose trained model the ref names.
        config_path: The job config.
    """

    def __init__(self, assignment: AssignmentId, config_path: Path) -> None:
        super().__init__(
            f"The checkpoint of assignment '{assignment}' names its own job config "
            f"'{config_path}', which no stage can depend on; drop its config_path."
        )
        self.assignment = assignment
        self.config_path = config_path


def cited_units(case: CaseConfig) -> tuple[RepoPath, ...]:
    """The data-level units the unit of ``case`` names: each dataset's, then each job's.

    Raises:
        CheckpointJobConfigError: A checkpoint ref names a job config by path.
    """
    for _, ref in iter_checkpoint_refs(case.compare.preconditioners):
        if ref.config_path is not None:
            raise CheckpointJobConfigError(ref.assignment, ref.config_path)
    return (
        *(dataset_unit_path(entry.id) for entry in case.datasets),
        *(job_unit_path(entry.id) for entry in case.jobs),
    )


def compare_unit_document(case: CaseConfig, location: UnitLocation) -> dict[str, TomlValue]:
    """The compare unit TOML mapping of ``case``, a unit narrowed to one method.

    The report settings and the notation, at their defaults in a compare unit, are left out:
    compare reads neither. The case of `load_symbolic_case_file` of the mapping written at
    ``location`` is ``case`` with each dataset and job named by its unit.

    Raises:
        StrayAbsolutePathError: A path of the case is under no data root and outside the
            repository.
    """
    document = _entries_document(case, location, _CASE_FIELDS_WRITTEN_APART)
    document[COMPARISON_BASELINE_TABLE] = _model_document(
        case.compare, location, COMPARISON_BASELINE_TABLE
    )
    return document


def report_unit_document(case: CaseConfig, location: UnitLocation) -> dict[str, TomlValue]:
    """The report unit TOML mapping of ``case``, a unit narrowed to what the report reads.

    The case of `load_symbolic_case_file` of the mapping written at ``location`` is ``case``
    with each dataset and job named by its unit.

    Raises:
        StrayAbsolutePathError: A path of the case is under no data root and outside the
            repository.
    """
    document = _entries_document(case, location, _CASE_FIELDS_WRITTEN_APART)
    document[COMPARISON_BASELINE_TABLE] = comparison_baseline_table(
        _model_document(case.compare, location, COMPARISON_BASELINE_TABLE),
        _model_document(case.report, location, COMPARISON_BASELINE_TABLE),
        _presentation_document(case, location),
    )
    return document


def train_unit_document(case: CaseConfig, location: UnitLocation) -> dict[str, TomlValue]:
    """The train unit TOML mapping of ``case``, a unit narrowed to one assignment.

    The case of `load_symbolic_case_file` of the mapping written at ``location`` is ``case``
    with its dataset and job named by their units (`units.narrow_to_assignment`). Only what
    training reads is written: the assignments, jobs and datasets and the notation, as
    ``[comparison_baseline.presentation]``. The systems and the compare and report settings,
    at their defaults in a train unit, are left out and load back as those defaults.

    Raises:
        StrayAbsolutePathError: A path of the case is under no data root and outside the
            repository.
    """
    document = _entries_document(
        case, location, _CASE_FIELDS_WRITTEN_APART | _TRAIN_UNIT_FIELDS_LEFT_OUT
    )
    document[COMPARISON_BASELINE_TABLE] = comparison_baseline_table(
        {}, {}, _presentation_document(case, location)
    )
    return document


def analysis_unit_document(file: CaseFile, location: UnitLocation) -> dict[str, TomlValue]:
    """The analysis unit TOML mapping of ``file``, a unit narrowed to one analysis.

    `load_symbolic_case_file` of the mapping written at ``location`` returns ``file``
    (`analysis_units.narrow_to_analysis`). Only what the analysis reads is written: its ``[[analyses]]``
    entry, which names each experiment by its ``<case>/<config>`` key and so holds no path, and
    the notation, as ``[comparison_baseline.presentation]``. Everything else, at its default
    in an analysis unit, is left out and loads back as that default.
    """
    return {
        ANALYSES_TABLE: [
            _model_document(entry, location, f"{ANALYSES_TABLE}[{index}]")
            for index, entry in enumerate(file.analyses)
        ],
        COMPARISON_BASELINE_TABLE: comparison_baseline_table(
            {}, {}, _presentation_document(file.case, location)
        ),
    }


def _entries_document(
    case: CaseConfig, location: UnitLocation, exclude: frozenset[str]
) -> dict[str, TomlValue]:
    """The case's fields but ``exclude``, then its ``[[jobs]]`` and ``[[datasets]]`` entries."""
    document = _model_document(case, location, "", exclude)
    document[_JOBS_FIELD] = [
        _job_entry_document(entry, location, f"{_JOBS_FIELD}[{index}]")
        for index, entry in enumerate(case.jobs)
    ]
    document[_DATASETS_FIELD] = [
        _dataset_entry_document(entry, location, f"{_DATASETS_FIELD}[{index}]")
        for index, entry in enumerate(case.datasets)
    ]
    return document


def _presentation_document(case: CaseConfig, location: UnitLocation) -> TomlValue:
    """The case's notation, as the ``[comparison_baseline]`` table's sub-table."""
    return _model_document(
        case.presentation, location, f"{COMPARISON_BASELINE_TABLE}.{_PRESENTATION_FIELD}"
    )


def data_unit_document(config: DataConfigFile, location: UnitLocation) -> dict[str, TomlValue]:
    """The dataset config TOML mapping that, written at ``location``, loads back to ``config``.

    ``config`` is a symbolically loaded dataset config, a sweep member's included;
    `load_symbolic_data_config` of the written file with the same roots returns a config
    equal to it.

    Raises:
        StrayAbsolutePathError: A path of the config is under no data root and outside the
            repository.
    """
    return _model_document(config, location, "")


def family_unit_document(config: FamilyConfigFile, location: UnitLocation) -> dict[str, TomlValue]:
    """The family config TOML mapping that, written at ``location``, loads back to ``config``.

    Raises:
        StrayAbsolutePathError: The output directory is under no data root and outside the
            repository.
    """
    return _model_document(config, location, "")


def _dataset_entry_document(
    entry: DatasetEntry, location: UnitLocation, field: str
) -> dict[str, TomlValue]:
    """A ``[[datasets]]`` entry: its dataset's unit beside its other fields."""
    unit = DatasetUnit(location.absolute(dataset_unit_path(entry.id)))
    return {
        **_source_document(unit, location, field),
        **_model_document(entry, location, field, _DATASET_ENTRY_FIELDS_WRITTEN_APART),
    }


def _job_entry_document(
    entry: JobEntry, location: UnitLocation, field: str
) -> dict[str, TomlValue]:
    """A ``[[jobs]]`` entry whose path is its job's unit."""
    unit = location.absolute(job_unit_path(entry.id))
    return {
        **_model_document(entry, location, field, frozenset({_JOB_PATH_FIELD})),
        _JOB_PATH_FIELD: location.path_text(unit, _member(field, _JOB_PATH_FIELD)),
    }


def _source_document(
    source: DatasetSource, location: UnitLocation, field: str
) -> dict[str, TomlValue]:
    """A dataset source in its codec form, its file path written for the unit."""
    written = dataset_source_to_toml(source, partial(location.path_text, field=field))
    return {key: value for key, value in written.items()}


def _model_document(
    model: BaseModel,
    location: UnitLocation,
    field: str,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, TomlValue]:
    """Every field of ``model`` but ``exclude``, under its TOML key, in field order."""
    return _fields_document(
        model, model.model_dump(mode="python", by_alias=True), location, field, exclude
    )


def _fields_document(
    model: BaseModel,
    dumped: dict[str, object],
    location: UnitLocation,
    field: str,
    exclude: frozenset[str],
) -> dict[str, TomlValue]:
    """The fields of ``model`` from its python-mode dump ``dumped``, an unset optional left out.

    The dump carries each field's alias and custom serializer; the model itself is walked
    beside it to find the dataset sources, whose serializer writes a path as plain text, and
    the paths, which every serializer must dump as paths. A field marked `PATH_TEXT` writes
    its text leaves as paths. The extra fields a model allows (a generation strategy's own
    options) follow its declared ones, their text verbatim.

    Raises:
        UnwritableNullError: A field dumps as None but does not hold its default.
    """
    document: dict[str, TomlValue] = {}
    for name, info in type(model).model_fields.items():
        if name in exclude:
            continue
        key = info.serialization_alias or name
        held = getattr(model, name)
        text = _Text.PATH if PATH_TEXT in info.metadata else _Text.VERBATIM
        value = _document(held, dumped[key], location, _member(field, key), text)
        if value is not None:
            document[key] = value
        elif held != info.get_default(call_default_factory=True, validated_data={}):
            raise UnwritableNullError(_member(field, key))
    extras = model.model_extra or {}
    document.update(
        _table(
            (key, _document(held, dumped[key], location, _member(field, key), _Text.VERBATIM))
            for key, held in extras.items()
        )
    )
    return document


def _document(
    value: object, dumped: object, location: UnitLocation, field: str, text: _Text
) -> TomlValue | None:
    """The TOML form of one field ``value`` whose dump is ``dumped``; None for an unset one.

    ``text`` says how the field's text leaves are written; a nested model's fields say it
    for themselves.
    """
    match value, dumped:
        case DatasetFile() | SweepMember() | DatasetUnit(), _:
            return _source_document(value, location, field)
        case Path(), Path():
            return location.path_text(dumped, field)
        case Path(), _:
            raise PathDumpedAsTextError(field, dumped)
        case BaseModel(), dict():
            return _fields_document(value, dumped, location, field, frozenset())
        case list() | tuple(), list() | tuple():
            return _array(
                [
                    _document(item, item_dumped, location, f"{field}[{index}]", text)
                    for index, (item, item_dumped) in enumerate(zip(value, dumped, strict=True))
                ],
                field,
            )
        case dict(), dict():
            return _table(
                (
                    str(key),
                    _document(item, item_dumped, location, _member(field, str(key)), text),
                )
                for (_, item), (key, item_dumped) in zip(value.items(), dumped.items(), strict=True)
            )
        case _, dict() | list() | tuple():
            # A value its serializer dumps as a container (a pydantic dataclass): the dump
            # is the whole TOML form.
            return _document(dumped, dumped, location, field, text)
        case _:
            return _scalar(dumped, location, field, text)


def _scalar(dumped: object, location: UnitLocation, field: str, text: _Text) -> TomlValue | None:
    """A dumped leaf: a path written for the unit, an enum as its value, None as unset.

    Text of a `PATH_TEXT` field is a path its validator anchored (a glob, or a path field
    typed as text), so it is written like a path.
    """
    match dumped:
        case None:
            return None
        case Path():
            return location.path_text(dumped, field)
        case Enum():
            return _scalar(dumped.value, location, field, _Text.VERBATIM)
        case str() if text is _Text.PATH:
            return location.path_text(Path(dumped), field)
        case bool() | int() | float() | str():
            return dumped
        case _:
            raise TypeError(f"{field}: {dumped!r} has no TOML form.")


def _table(entries: Iterable[tuple[str, TomlValue | None]]) -> dict[str, TomlValue]:
    """A TOML table of the set entries: TOML has no null, so an unset one is left out."""
    return {key: value for key, value in entries if value is not None}


def _array(items: list[TomlValue | None], field: str) -> list[TomlValue]:
    """A TOML array; an unset item has no TOML form."""
    written = [item for item in items if item is not None]
    if len(written) != len(items):
        raise TypeError(f"{field}: an array item is unset, which TOML cannot write.")
    return written


def _member(field: str, key: str) -> str:
    """The dotted TOML location of ``key`` inside ``field`` (the document itself is ``""``)."""
    return f"{field}.{key}" if field else key
