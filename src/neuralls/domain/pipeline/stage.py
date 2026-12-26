"""Pipeline stages, the graph that orders them and the file that declares them.

One ``Stage`` type serves every operation; an operation is an adapter in composition, not a
variant here. Deps and outs keep the order the builder gives, so a rendered ``dvc.yaml`` lists
them as the builder groups them (unit, configs, data, code) and the same inputs always render
the same file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from neuralls.domain.pipeline.paths import RepoPath, RootedPath

_STAGE_NAME_PATTERN = re.compile(r"[a-z0-9-]+")
_STAGE_NAME_SEPARATOR = "-"
_NOT_STAGE_NAME_CHARACTERS = re.compile(r"[^a-z0-9]+")

# A command token both POSIX sh and Windows cmd pass through unchanged: letters, digits and
# `_ . / -`. Every other character is special to one of the two shells or needs quoting
# whose rules differ between them (space, quotes, `\`, `$`, `%`, `&`, `|`, `<`, `>`, `^`,
# `;`, `,`, `=`, `*`, `?`, `[`, `~`, `#`, `!`, `@`, `:`, parentheses), so a token outside
# this set is rejected instead of quoted.
_SHELL_SAFE_TOKEN = re.compile(r"[A-Za-z0-9_./-]+")
_COMMAND_SEPARATOR = " "


class StageNameError(ValueError):
    """Text that is not a stage name, or free text that sanitizes to nothing.

    Attributes:
        text: The rejected text.
    """

    def __init__(self, text: str) -> None:
        super().__init__(f"Stage name {text!r} must match [a-z0-9-]+.")
        self.text = text


@dataclass(frozen=True, slots=True)
class StageName:
    """A DVC stage name: lowercase letters, digits and hyphens.

    DVC reserves ``@`` for ``foreach`` members and rejects ``/``, so a name built from config
    paths or ids goes through ``sanitize``.

    Attributes:
        value: The name.

    Raises:
        StageNameError: When ``value`` has a character outside ``[a-z0-9-]`` or is empty.
    """

    value: str

    def __post_init__(self) -> None:
        """Reject a name outside ``[a-z0-9-]+``."""
        if _STAGE_NAME_PATTERN.fullmatch(self.value) is None:
            raise StageNameError(self.value)

    @classmethod
    def sanitize(cls, text: str) -> StageName:
        """Build a name from free text.

        Lowercases, turns every run of characters outside ``[a-z0-9]`` into one hyphen and
        drops leading and trailing hyphens: ``"dataset/cg10_ANI-64k"`` gives
        ``"dataset-cg10-ani-64k"``. Distinct texts can give one name; the graph rejects the
        collision.

        Raises:
            StageNameError: When ``text`` has no letter or digit.
        """
        name = _NOT_STAGE_NAME_CHARACTERS.sub(_STAGE_NAME_SEPARATOR, text.lower()).strip(
            _STAGE_NAME_SEPARATOR
        )
        if not name:
            raise StageNameError(text)
        return cls(name)


class ParamsDepError(ValueError):
    """A params dep that names no key.

    Attributes:
        file: The params file.
    """

    def __init__(self, file: RepoPath) -> None:
        super().__init__(f"Params dep on {file.render()!r} names no key.")
        self.file = file


@dataclass(frozen=True, slots=True)
class PathDep:
    """A file or directory a stage reads.

    Attributes:
        path: Repository or data-root path.
    """

    path: RepoPath | RootedPath


@dataclass(frozen=True, slots=True)
class ParamsDep:
    """Keys of a params file a stage reads; DVC reruns the stage when one of their values changes.

    Attributes:
        file: The YAML params file.
        keys: Dotted keys inside it, at least one.

    Raises:
        ParamsDepError: When ``keys`` is empty (DVC would track the whole file).
    """

    file: RepoPath
    keys: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject a params dep with no key."""
        if not self.keys:
            raise ParamsDepError(self.file)


type Dep = PathDep | ParamsDep


@dataclass(frozen=True, slots=True)
class CachedOut:
    """A repository out that DVC caches.

    Attributes:
        path: Repository path.
    """

    path: RepoPath

    def render(self) -> str:
        """Return the out as ``dvc.yaml`` spells its path."""
        return self.path.render()

    def relative_path(self) -> PurePosixPath:
        """The path below the checkout."""
        return self.path.path


@dataclass(frozen=True, slots=True)
class UncachedOut:
    """A data-root out that DVC never caches and never deletes before a rerun.

    Data on the share is too large to cache, and deleting a file a past run opened fails on
    the share, so the stage overwrites it in place.

    Attributes:
        path: Data-root path.
    """

    path: RootedPath

    def render(self) -> str:
        """Return the out as ``dvc.yaml`` spells its path."""
        return self.path.render()

    def relative_path(self) -> PurePosixPath:
        """The path below the data root."""
        return self.path.relative


type Out = CachedOut | UncachedOut


class EmptyCommandError(ValueError):
    """A stage with no command.

    Attributes:
        stage: The stage.
    """

    def __init__(self, stage: StageName) -> None:
        super().__init__(f"Stage {stage.value!r} has no command.")
        self.stage = stage


class UnsafeCommandTokenError(ValueError):
    """A command token that POSIX sh or Windows cmd would not pass through unquoted.

    Attributes:
        stage: The stage.
        token: The rejected token.
    """

    def __init__(self, stage: StageName, token: str) -> None:
        super().__init__(
            f"Stage {stage.value!r} command token {token!r} must match [A-Za-z0-9_./-]+."
        )
        self.stage = stage
        self.token = token


class DuplicateStagePathError(ValueError):
    """A path a stage names twice, as two deps, two outs, a dep and an out, or two params files.

    Attributes:
        stage: The stage.
        path: The repeated path, as rendered.
    """

    def __init__(self, stage: StageName, path: str) -> None:
        super().__init__(f"Stage {stage.value!r} names {path!r} more than once.")
        self.stage = stage
        self.path = path


def _reject_repeats(stage: StageName, paths: list[str]) -> None:
    seen: set[str] = set()
    for path in paths:
        if path in seen:
            raise DuplicateStagePathError(stage, path)
        seen.add(path)


@dataclass(frozen=True, slots=True)
class Stage:
    """One DVC stage.

    Attributes:
        name: Stage name, unique within a graph.
        cmd: Command tokens, joined with single spaces; each matches ``[A-Za-z0-9_./-]+``.
        deps: Path and params deps, in render order.
        outs: Outs, in render order.

    Raises:
        EmptyCommandError: When ``cmd`` is empty.
        UnsafeCommandTokenError: When a token would need shell quoting.
        DuplicateStagePathError: When a path is a dep or an out twice, both a dep and an out,
            or a params file twice.
    """

    name: StageName
    cmd: tuple[str, ...]
    deps: tuple[Dep, ...]
    outs: tuple[Out, ...]

    def __post_init__(self) -> None:
        """Reject an empty or unsafe command and a path named twice."""
        if not self.cmd:
            raise EmptyCommandError(self.name)
        for token in self.cmd:
            if _SHELL_SAFE_TOKEN.fullmatch(token) is None:
                raise UnsafeCommandTokenError(self.name, token)
        paths = [dep.path.render() for dep in self.path_deps()] + [
            out.render() for out in self.outs
        ]
        params_files = [dep.file.render() for dep in self.params_deps()]
        _reject_repeats(self.name, paths)
        _reject_repeats(self.name, params_files)

    def command_line(self) -> str:
        """Return the command as one line; the tokens need no quoting in sh or cmd."""
        return _COMMAND_SEPARATOR.join(self.cmd)

    def path_deps(self) -> tuple[PathDep, ...]:
        """Return the path deps, in render order."""
        return tuple(dep for dep in self.deps if isinstance(dep, PathDep))

    def params_deps(self) -> tuple[ParamsDep, ...]:
        """Return the params deps, in render order."""
        return tuple(dep for dep in self.deps if isinstance(dep, ParamsDep))


class DuplicateStageNameError(ValueError):
    """Two stages of one graph with one name.

    Attributes:
        name: The repeated name.
    """

    def __init__(self, name: StageName) -> None:
        super().__init__(f"Stage name {name.value!r} is used by more than one stage.")
        self.name = name


@dataclass(frozen=True, slots=True)
class PipelineGraph:
    """Every stage of a pipeline, in render order.

    Attributes:
        stages: The stages; no two share a name.

    Raises:
        DuplicateStageNameError: When two stages share a name.
    """

    stages: tuple[Stage, ...]

    def __post_init__(self) -> None:
        """Reject two stages with one name."""
        seen: set[StageName] = set()
        for stage in self.stages:
            if stage.name in seen:
                raise DuplicateStageNameError(stage.name)
            seen.add(stage.name)


@dataclass(frozen=True, slots=True)
class PipelineFile:
    """One ``dvc.yaml`` of the checkout: where it lies and the stages it declares.

    Attributes:
        path: The file, relative to the checkout.
        graph: Its stages. Every path in them is relative to the checkout root, wherever the
            file lies.
    """

    path: RepoPath
    graph: PipelineGraph


@dataclass(frozen=True, slots=True)
class StageAddress:
    """One stage of the checkout: a stage name is unique only within its ``dvc.yaml``.

    Attributes:
        file: The ``dvc.yaml`` declaring it, relative to the checkout.
        name: Its name in that file.
    """

    file: RepoPath
    name: StageName

    def render(self) -> str:
        """The address as DVC's commands take it, from the checkout root: ``<file>:<name>``."""
        return f"{self.file.render()}:{self.name.value}"

    def forced_rerun(self) -> str:
        """The command that runs this one stage again even where DVC calls it up to date.

        DVC records the hash a dep has after the stage's command, so a stage whose dep was
        replaced during its run is up to date by DVC's record while its outs are of the old
        dep.
        """
        return f"dvc repro -f -s {self.render()}"
