"""
File Description: Unit test for reproducible CFD case-level dataset splits.
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-28
Version: 1.0
"""


from pathlib import Path

import pytest

from czmeltbench.data.splits import (
    CaseSplit,
    load_case_split,
    make_case_split,
    save_case_split,
    validate_case_split,
)


@pytest.fixture
def doe_ids() -> list[str]:
    """Create 254 synthetic accepted DOE case identifiers."""
    return [
        f"sobol_{index:03d}"
        for index in range(254)
    ]


def test_default_split_counts(
    doe_ids: list[str],
) -> None:
    """A 90/10 split of 254 cases should yield 228/26."""
    split = make_case_split(doe_ids)

    assert len(split.train_ids) == 228
    assert len(split.val_ids) == 26
    assert len(split.test_ids) == 0
    assert split.num_cases == 254


def test_split_reproducibility(
    doe_ids: list[str],
) -> None:
    """The same seed must produce identical partitions."""
    first = make_case_split(
        doe_ids,
        seed=42,
    )

    second = make_case_split(
        doe_ids,
        seed=42,
    )

    assert first == second


def test_input_order_does_not_change_split(
    doe_ids: list[str],
) -> None:
    """Reordering the input case list must not change assignments."""
    first = make_case_split(
        doe_ids,
        seed=42,
    )

    second = make_case_split(
        list(reversed(doe_ids)),
        seed=42,
    )

    assert first == second


def test_complete_disjoint_partition(
    doe_ids: list[str],
) -> None:
    """Every accepted DOE case must appear exactly once."""
    split = make_case_split(
        doe_ids,
        train_fraction=0.8,
        val_fraction=0.1,
        test_fraction=0.1,
    )

    assert len(split.train_ids) == 203
    assert len(split.val_ids) == 26
    assert len(split.test_ids) == 25

    assert set(split.train_ids).isdisjoint(
        split.val_ids
    )
    assert set(split.train_ids).isdisjoint(
        split.test_ids
    )
    assert set(split.val_ids).isdisjoint(
        split.test_ids
    )

    validate_case_split(split, doe_ids)


def test_duplicate_case_ids_rejected() -> None:
    """Duplicate simulation identifiers must raise an error."""
    with pytest.raises(ValueError, match="duplicates"):
        make_case_split([
            "sobol_000",
            "sobol_000",
            "sobol_001",
        ])


def test_invalid_fractions_rejected(
    doe_ids: list[str],
) -> None:
    """Split fractions must be valid and sum to one."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        make_case_split(
            doe_ids,
            train_fraction=0.8,
            val_fraction=0.3,
        )

    with pytest.raises(ValueError, match="positive"):
        make_case_split(
            doe_ids,
            train_fraction=1.0,
            val_fraction=0.0,
        )


def test_holdout_overlap_rejected(
    doe_ids: list[str],
) -> None:
    """Official holdout cases must not appear in DOE splits."""
    split = make_case_split(doe_ids)

    with pytest.raises(ValueError, match="holdout"):
        validate_case_split(
            split,
            doe_ids,
            holdout_case_ids=["sobol_000"],
        )


def test_missing_expected_case_rejected(
    doe_ids: list[str],
) -> None:
    """A partial DOE manifest must not silently pass validation."""
    incomplete = make_case_split(
        doe_ids[:-1],
    )

    with pytest.raises(ValueError, match="Missing"):
        validate_case_split(
            incomplete,
            doe_ids,
        )


def test_split_json_round_trip(
    doe_ids: list[str],
    tmp_path: Path,
) -> None:
    """Saved manifests must reproduce exactly the same split."""
    original = make_case_split(
        doe_ids,
        seed=123,
    )

    path = save_case_split(
        original,
        tmp_path / "doe_split.json",
    )

    assert path.is_file()

    restored = load_case_split(path)

    assert restored == original

    validate_case_split(
        restored,
        doe_ids,
    )


def test_overlapping_partitions_rejected() -> None:
    """The dataclass itself must reject overlapping case IDs."""
    with pytest.raises(ValueError, match="overlap"):
        CaseSplit(
            train_ids=("case_000", "case_001"),
            val_ids=("case_001", "case_002"),
            test_ids=(),
            seed=42,
        )


def test_blank_case_id_rejected() -> None:
    """Blank case identifiers must never be accepted."""
    with pytest.raises(ValueError, match="non-empty"):
        make_case_split([
            "case_000",
            "   ",
            "case_002",
        ])
