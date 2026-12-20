"""Model types the digest canonicalizer is exercised on."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel

from neuralls.shared.digest import Cosmetic, InputConfig, InputData


class CosmeticModel(BaseModel):
    """Pydantic model with one identity field and one cosmetic label."""

    value: int = 1
    label: Annotated[str, Cosmetic()] = "a"


class DefaultModel(BaseModel):
    """Pydantic model whose default value feeds identity."""

    threshold: float = 0.0


@dataclass(frozen=True)
class CosmeticDataclass:
    """Dataclass with one identity field and one cosmetic label."""

    value: int = 1
    label: Annotated[str, Cosmetic()] = "a"


class InputModel(BaseModel):
    """Pydantic model with data and config file inputs."""

    data: Annotated[Path | None, InputData()] = None
    config: Annotated[Path | None, InputConfig()] = None


class UnmarkedPathModel(BaseModel):
    """Pydantic model with an unmarked Path (must fail at digest time)."""

    path: Path


class Unknown:
    """A type the canonicalizer does not know."""
