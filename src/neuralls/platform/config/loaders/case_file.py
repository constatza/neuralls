"""Read and validate a whole case config file: the case and its ``[[analyses]]``.

A stage unit other than an analysis unit is read with `loaders/case.py`, which knows no
analysis, so no train, compare or report stage's code dep holds the analysis models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neuralls.platform.config.context import ConfigContext
from neuralls.platform.config.loaders.case import parse_case_config
from neuralls.platform.config.loaders.toml_file import RawConfigReader, load_raw_toml
from neuralls.platform.config.models.case_file import ANALYSES_TABLE, CaseFile
from neuralls.platform.config.models.experiments import CaseConfig
from neuralls.platform.config.settings import NeurallsSettings


def parse_case_file(
    raw: dict[str, Any],
    ctx: ConfigContext,
    read_config: RawConfigReader = load_raw_toml,
) -> CaseFile:
    """Validate an already-read case file: ``[[analyses]]`` as analyses, the rest as the case.

    The case model forbids unknown keys, so a key that is neither the case's nor
    ``analyses`` is its one error.

    Raises:
        Every error of `parse_case_config` and of `CaseFile`'s validation.
    """
    table = dict(raw)
    analyses = table.pop(ANALYSES_TABLE, ())
    case = parse_case_config(table, ctx, read_config)
    return CaseFile.model_validate({"case": case, ANALYSES_TABLE: analyses})


def load_case_config(path: Path, settings: NeurallsSettings) -> CaseConfig:
    """Read a case file with the machine's data roots and return its case.

    The file's analyses are validated with it, so a file a render accepts loads here too, and
    are not returned: a caller of this reads the case's own datasets, jobs and methods.
    """
    return parse_case_file(load_raw_toml(path), ConfigContext.for_file(path, settings)).case
