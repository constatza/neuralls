"""A case config's identity: its absolute path, and the (case, config) key every output is named by."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePath

from neuralls.shared.constants import PROJECT_NAME

_SEPARATORS = ("/", "\\")

_RELATIVE_SEGMENTS = (".", "..")
"""Segments that name a directory relative to their place instead of one of their own."""


@dataclass(frozen=True, slots=True)
class CaseConfigKey:
    """One case config, named by its case directory and its file stem.

    It names the config's experiment (``neuralls/<case>/<config>``), its result directories
    (``results/<case>/<config>/compare/<method>``), its report (``reports/<case>/<config>``) and its
    pipeline stages, and renders as ``<case>/<config>``.

    Attributes:
        case: The case directory's name.
        config: The case config file's stem.

    Raises:
        ValueError: When either part is empty, ``.`` or ``..``, holds a path separator or
            whitespace: each would add, drop or blur a level of every path, experiment and
            stage name the key builds.
    """

    case: str
    config: str

    def __post_init__(self) -> None:
        """Require two single, non-empty path segments."""
        for part in (self.case, self.config):
            if (
                not part
                or part in _RELATIVE_SEGMENTS
                or any(separator in part for separator in _SEPARATORS)
                or any(character.isspace() for character in part)
            ):
                raise ValueError(f"a case config key part must be one path segment, got {part!r}")

    @classmethod
    def of(cls, path: PurePath) -> CaseConfigKey:
        """The key of the case config file at ``path``: its directory's name and its stem."""
        return cls(path.parent.name, path.stem)

    def __str__(self) -> str:
        """``<case>/<config>``."""
        return f"{self.case}/{self.config}"

    @property
    def experiment_name(self) -> str:
        """``neuralls/<case>/<config>``: one experiment per config, under the project namespace."""
        return f"{PROJECT_NAME}/{self}"


@dataclass(frozen=True, slots=True)
class CaseConfigPath:
    """The absolute path of one case config: the single spelling session tags and report lookups use."""

    path: Path

    def __post_init__(self) -> None:
        """Reject a relative path: a relative spelling would break report lookup."""
        if not self.path.is_absolute():
            raise ValueError(f"Case config path must be absolute, got {self.path}")

    @classmethod
    def resolve(cls, path: Path) -> CaseConfigPath:
        """Build from user input: the CLI's (and tests') one constructor."""
        return cls(path.resolve())

    @property
    def config_dir(self) -> Path:
        return self.path.parent

    @property
    def key(self) -> CaseConfigKey:
        """The config's (case, config) key, from its directory and file stem."""
        return CaseConfigKey.of(self.path)
