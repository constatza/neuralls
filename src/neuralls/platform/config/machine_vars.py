"""Read and write a machine's ``pipeline/machine.yaml``.

The file is git-ignored and written by ``neuralls pipeline machine``, so a stage reads it as
untrusted input: it is validated here and handed on only as a `MachineVars`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final

import yaml
from pydantic import BaseModel, ConfigDict, PositiveInt, StringConstraints, ValidationError

from neuralls.domain.pipeline.machine import (
    InvalidRootSpellingError,
    MachineFacts,
    MachineRoots,
    MachineVars,
    RootSpelling,
    machine_document,
)
from neuralls.shared.constants import LF_NEWLINE

MACHINE_COMMAND: Final = "neuralls pipeline machine"
"""The command that writes the file."""
_HEADER: Final = f"# Written by `{MACHINE_COMMAND}` for this machine; never committed.\n"


class MachineVarsMissingError(FileNotFoundError):
    """The checkout has no machine vars file.

    Attributes:
        path: Where the file was expected.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(f"'{path}' does not exist: run `{MACHINE_COMMAND}` on this machine first.")
        self.path = path


class InvalidMachineVarsError(ValueError):
    """A machine vars file that is not the document ``neuralls pipeline machine`` writes.

    Attributes:
        path: The file.
        detail: What is wrong with it.
    """

    def __init__(self, path: Path, detail: str) -> None:
        super().__init__(
            f"'{path}' is not a valid machine vars file ({detail}); rerun `{MACHINE_COMMAND}`."
        )
        self.path = path
        self.detail = detail


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Roots(_Model):
    raw: str
    processed: str
    output: str
    archive: str


type _Text = Annotated[str, StringConstraints(min_length=1)]


class _Facts(_Model):
    host: _Text
    cpu_model: _Text
    cpu_logical_count: PositiveInt
    threads: PositiveInt
    device: _Text


class _Document(_Model):
    roots: _Roots
    machine: _Facts


def read_machine_vars(path: Path) -> MachineVars:
    """The machine vars at ``path``.

    Raises:
        MachineVarsMissingError: There is no file at ``path``.
        InvalidMachineVarsError: The file is not YAML or not the expected document.
    """
    if not path.is_file():
        raise MachineVarsMissingError(path)
    try:
        document = _Document.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        roots = MachineRoots(
            raw=RootSpelling(document.roots.raw),
            processed=RootSpelling(document.roots.processed),
            output=RootSpelling(document.roots.output),
            archive=RootSpelling(document.roots.archive),
        )
    except (yaml.YAMLError, ValidationError, InvalidRootSpellingError) as error:
        raise InvalidMachineVarsError(path, str(error)) from error
    facts = document.machine
    return MachineVars(
        roots=roots,
        machine=MachineFacts(
            host=facts.host,
            cpu_model=facts.cpu_model,
            cpu_logical_count=facts.cpu_logical_count,
            threads=facts.threads,
            device=facts.device,
        ),
    )


def write_machine_vars(path: Path, machine_vars: MachineVars) -> None:
    """Write ``machine_vars`` to ``path`` as UTF-8 YAML with LF line endings, in place."""
    text = yaml.safe_dump(dict(machine_document(machine_vars)), sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HEADER + text, encoding="utf-8", newline=LF_NEWLINE)
