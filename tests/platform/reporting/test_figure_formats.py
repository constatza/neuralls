"""The written figure formats are defined once; the file names and the writer derive from them."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import pytest

from neuralls.platform.reporting.figure_formats import (
    FigureFormat,
    FigureTarget,
    figure_files,
    split_figure_file,
)
from neuralls.platform.reporting.figure_writer import finish_group_figure


def test_a_stem_names_one_file_per_format_and_a_file_name_splits_back_into_it() -> None:
    names = (
        "residual.v2.png",
        "residual.pdf",
        "residual.png",
        "residual.parquet",
        "residual.toml",
        "png",
        ".png",
    )

    assert figure_files("residual.v2") == ("residual.v2.png",)
    assert {name: split_figure_file(name) for name in names} == {
        "residual.v2.png": ("residual.v2", FigureFormat.PNG),
        "residual.pdf": None,
        "residual.png": ("residual", FigureFormat.PNG),
        "residual.parquet": None,
        "residual.toml": None,
        "png": None,
        ".png": None,
    }


def test_a_target_has_one_path_per_format_and_a_stem_names_a_file_not_a_path(
    tmp_path: Path,
) -> None:
    assert FigureTarget(tmp_path, "residual").paths == (tmp_path / "residual.png",)
    for stem in ("", "nested/figure"):
        with pytest.raises(ValueError):
            FigureTarget(tmp_path, stem)


def test_the_figure_writer_saves_every_format_of_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: list[object] = []

    def record(
        self: matplotlib.figure.Figure, fname: object, *args: object, **kwargs: object
    ) -> None:
        saved.append(fname)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", record)
    target = FigureTarget(tmp_path / "nested", "residual")
    fig = matplotlib.figure.Figure()

    finish_group_figure(
        fig,
        fig.subplots(),
        title="Title",
        subtitle=None,
        show_titles=True,
        target=target,
        show=False,
        saved_message="Saved",
    )

    assert saved == list(target.paths)
    assert target.directory.is_dir()
