"""Comparison-stage identity: everything that determines a comparison's result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from neuralls.domain.identity import StageIdentity
from neuralls.platform.config.models.comparison import ComparisonConfig
from neuralls.platform.config.models.preconditioner import PreconditionerConfig
from neuralls.platform.storage.comparison import COMPARISON_MATRIX_FORMAT
from neuralls.platform.storage.dataset_digest import dataset_content_digest
from neuralls.shared.constants import DATASET_MANIFEST_FILENAME, SPLIT_FILENAME
from neuralls.shared.digest import Digest, canonical_digest, content_digest, memoized


def input_digest(path: Path) -> Digest:
    """Digest a comparison input: a generated dataset by content, any other file by bytes.

    Args:
        path (Path): Dataset directory (has a manifest; its pinned split, when present,
            is part of the digest) or a raw input file/directory.

    Returns:
        Digest: Path-independent digest of what the input contains.
    """
    if path.is_dir() and (path / DATASET_MANIFEST_FILENAME).exists():
        return memoized(("dataset", path), lambda: _dataset_input_digest(path))
    return content_digest(path)


def _dataset_input_digest(path: Path) -> Digest:
    split_path = path / SPLIT_FILENAME
    if not split_path.exists():
        return dataset_content_digest(path)
    return canonical_digest(dataset_content_digest(path), content_digest(split_path))


def _digestible_params(params: Mapping[str, object] | None) -> dict[str, object] | None:
    """Replace file paths inside RHS-source params by digests of their content."""
    if params is None:
        return None
    return {
        key: input_digest(value) if isinstance(value, Path) else value
        for key, value in params.items()
    }


def comparison_identity(
    cfg: ComparisonConfig,
    specs: Sequence[PreconditionerConfig],
) -> StageIdentity:
    """Derive the identity of one comparison run.

    Args:
        cfg (ComparisonConfig): Resolved comparison config (solver params, data
            selection, RHS source).
        specs (Sequence[PreconditionerConfig]): The preconditioners that will run.

    Returns:
        StageIdentity: Changes iff solver/tolerance settings, data selection,
        RHS source, any preconditioner setting, or the matrix/RHS data changes.
    """
    data = cfg.general.data
    general = replace(
        cfg.general,
        data=replace(data, rhs_source_params=_digestible_params(data.rhs_source_params)),
    )
    return StageIdentity.build(
        "comparison",
        {
            "general": canonical_digest(general),
            "preconditioners": canonical_digest(tuple(specs)),
            "matrix": input_digest(Path(data.matrix_path)),
            "matrix_format": COMPARISON_MATRIX_FORMAT.value,
        },
    )


def preconditioner_identities(specs: Sequence[PreconditionerConfig]) -> dict[str, Digest]:
    """Identity of each preconditioner, keyed by its (display) name.

    A preconditioner's name is a readable label derived from its config; this is the key
    that decides whether two same-named preconditioners are the same: the config's
    identity digest. Equal names with different identity are different preconditioners.

    Args:
        specs (Sequence[PreconditionerConfig]): The preconditioners that will run.

    Returns:
        dict[str, Digest]: Preconditioner name -> identity digest.
    """
    return {
        spec.name: canonical_digest(
            {
                "spec": canonical_digest(spec),
                "matrix_format": COMPARISON_MATRIX_FORMAT.value,
            }
        )
        for spec in specs
    }
