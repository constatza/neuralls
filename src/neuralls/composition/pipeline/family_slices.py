"""The render-time check that datasets and sweeps over a family's held-out members fit them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import assert_never

from neuralls.composition.generation.dataset_inputs import dataset_inputs
from neuralls.composition.pipeline.loaded import LoadedCase, LoadedCheckout, LoadedFamily
from neuralls.domain.generation.batch_plan import ALL_SAMPLES
from neuralls.domain.generation.sample_ids import (
    FilePath,
    GlobPath,
    file_name,
    index_matched_files,
)
from neuralls.platform.config.models.data_models import DataConfigFile
from neuralls.platform.config.models.experiments import FirstNSelector, FractionSelector
from neuralls.shared.types import DatasetId


class FamilySliceReason(StrEnum):
    """How a dataset or sweep over a family's held-out members disagrees with the family."""

    SAMPLES_NOT_HELD_OUT_COUNT = "samples_not_held_out_count"
    FIRST_N_ABOVE_HELD_OUT_COUNT = "first_n_above_held_out_count"


class FamilySliceError(ValueError):
    """A held-out family slice whose declared size is not the family's held-out member count.

    A held-out dataset generates one row per member only when its ``samples`` equal the member
    count (generation allocates rows evenly over the matrices), and a ``first_n`` sweep over it
    can select at most that many matrices. Both are config facts, so the render refuses them
    before any family is generated.

    Attributes:
        reason: Which declaration disagrees.
        dataset: The held-out dataset.
        held_out: The family's members the dataset reads.
        declared: The dataset's total ``samples`` (-1 when a strategy leaves its count open),
            or the sweep's ``n``.
    """

    def __init__(
        self, reason: FamilySliceReason, dataset: DatasetId, *, held_out: int, declared: int
    ) -> None:
        self.reason = reason
        self.dataset = dataset
        self.held_out = held_out
        self.declared = declared
        super().__init__(
            f"Dataset '{dataset}' reads {held_out} family members, held-out ones among them, but "
            f"{_SLICE_DECLARATIONS[reason]} {declared}."
        )


_SLICE_DECLARATIONS: Mapping[FamilySliceReason, str] = {
    FamilySliceReason.SAMPLES_NOT_HELD_OUT_COUNT: "its strategies' samples add up to",
    FamilySliceReason.FIRST_N_ABOVE_HELD_OUT_COUNT: "a first_n sweep over it selects",
}


def _held_out_slice(config: DataConfigFile, families: Sequence[LoadedFamily]) -> int:
    """How many members ``config`` reads, 0 unless a held-out member is among them.

    The planned members its glob matches, numbered and filtered as generation does
    (`index_matched_files`). A creation or modification time orders files that do not exist
    yet, so any order stands in for it: it decides which member gets which id, not how many
    are read.

    Raises:
        ValueError: Generation would refuse the glob: two members share an id, or a listed id
            names none.
    """
    match dataset_inputs(config).matrices:
        case GlobPath(expression=expression) as glob:
            root = glob.root
        case FilePath():
            return 0
        case unreachable:
            assert_never(unreachable)
    held_out = {
        path
        for family in families
        if root.is_relative_to(family.directory)
        for path in family.held_out
        if path.full_match(expression)
    }
    if not held_out:
        return 0
    members = [
        path
        for family in families
        for path in (*family.construction, *family.held_out)
        if path.full_match(expression)
    ]
    source = config.source
    read = index_matched_files(
        expression,
        members,
        noun="matrix",
        sample_id_regex=source.sample_id_regex,
        order=None if source.enumerate_by is None else file_name,
        include_indices=source.include_indices,
        exclude_indices=source.exclude_indices,
    )
    return len(read) if held_out.intersection(read.values()) else 0


def _declared_samples(config: DataConfigFile) -> int:
    """The rows ``config`` asks for, or ``ALL_SAMPLES`` when a strategy leaves its count open."""
    samples = [strategy.samples for strategy in config.generation.strategy]
    return ALL_SAMPLES if ALL_SAMPLES in samples else sum(samples)


def _held_out_slices(
    datasets: Sequence[DataConfigFile], families: Sequence[LoadedFamily]
) -> dict[DatasetId, int]:
    """Each held-out family slice's member count, by dataset id.

    Raises:
        FamilySliceError: A slice's total ``samples`` is not its member count, or is open.
        ValueError: Every error of `_held_out_slice`.
    """
    slices: dict[DatasetId, int] = {}
    for config in datasets:
        members = _held_out_slice(config, families)
        if members == 0:
            continue
        dataset = DatasetId(config.id)
        samples = _declared_samples(config)
        if samples != members:
            raise FamilySliceError(
                FamilySliceReason.SAMPLES_NOT_HELD_OUT_COUNT,
                dataset,
                held_out=members,
                declared=samples,
            )
        slices[dataset] = members
    return slices


def _require_first_n_within_slices(case: LoadedCase, slices: Mapping[DatasetId, int]) -> None:
    """Refuse a ``first_n`` sweep over a held-out slice that selects more than its members.

    Raises:
        FamilySliceError: Such a sweep.
    """
    for sweep in case.config.comparison_sweeps:
        dataset = DatasetId(sweep.matrix_dataset)
        match sweep.selector:
            case FirstNSelector(n=n) if dataset in slices and n > slices[dataset]:
                raise FamilySliceError(
                    FamilySliceReason.FIRST_N_ABOVE_HELD_OUT_COUNT,
                    dataset,
                    held_out=slices[dataset],
                    declared=n,
                )
            case FirstNSelector() | FractionSelector():
                pass
            case unreachable:
                assert_never(unreachable)


def require_consistent_family_slices(checkout: LoadedCheckout, cases: Sequence[LoadedCase]) -> None:
    """Refuse a held-out family slice whose ``samples`` or ``first_n`` sweep disagrees with it.

    Raises:
        FamilySliceError: Such a dataset, or such a sweep of a case.
        ValueError: Generation would refuse a dataset's glob.
    """
    slices = _held_out_slices(checkout.datasets, checkout.families)
    for case in cases:
        _require_first_n_within_slices(case, slices)
