"""
File Description: Reproducible simulation-level splits for CZMeltBench
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-28
Version: 1.0
"""

"""
Splits are created at the CFD level, never at the node level.

Only accepted DOE case IDs should be passed to make_case_splits.
Official holdout cases must be kept separate.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray

IntArray: TypeAlias = NDArray[np.int64]


def _validate_ids(case_ids: Sequence[str],
                  *,
                  allow_empty: bool = False,
                  ) -> tuple[str, ...]:
    """Validate unique, non-empty simulation identifiers.
    """
    ids: tuple[str, ...] = tuple(case_ids)

    if not allow_empty and not ids:
        raise ValueError("Case ID collection cannot be empty.")

    if any(
        not isinstance(case_id, str)
        or not case_id.strip() for case_id in ids
    ):
        raise ValueError("Case IDs must be nnon-empty strings.")

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Case Ids must not contain duplicates."
        )

    return ids


@dataclass(frozen=True)
class CaseSplit:
    """Immutable case-level training, validation and test-split.

    Parameters
    -----------
    train_ids : tuple[str, ...]
        Simulation IDs used for model training

    val_ids : tuple[str, ...]
        Simulation IDs used for model validation.

    test_ids : tuple[str, ...]
        Optional internal test simulation IDs.
        Does not represent the official holdout archive.

    seed : int
        Random seed used to generate teh split.


    Notes
    -----
    Each CFD simulation belongs to exactly one partition.

    The official holdout cases should not appear in any partition
    of this DOE split.
    """

    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    seed: int

    def __post_init__(self) -> None:
        """Enforce valid, disjoint partitions.
        """
        train = _validate_ids(self.train_ids)
        val = _validate_ids(self.val_ids)
        test = _validate_ids(
            self.test_ids,
            allow_empty=True,
        )

        if (
            not isinstance(self.seed, int)
            or isinstance(self.seed, bool)
            or self.seed < 0
        ):
            raise ValueError(
                "seed must be a nnon-negative integer."
            )

        all_ids = train + val + test

        if len(all_ids) != len(set(all_ids)):
            raise ValueError(
                "Train, validation and test partitions overlap."
            )


    @property
    def all_ids(self) -> tuple[str, ...]:
        """Return all simulation IDs in the split.
        """
        return (
            self.train_ids + self.val_ids + self.test_ids
        )

    @property
    def num_cases(self) -> int:
        """Return the total number of simulations.
        """
        return len(self.all_ids)



def make_case_split(case_ids: Sequence[str],
                    *,
                    train_fraction: float = 0.90,
                    val_fraction: float = 0.10,
                    test_fraction: float = 0.0,
                    seed: int = 42,
                    ) -> CaseSplit:
    """Create reproducible partitions of complete CFD cases.

    Parameters
    ----------
    case_ids : Sequence[str]
        Accepted DOE case identifiers only.
    
    train_fraction : float, default=0.90
        Training fraction

    val_fraction : float, default=0.10
        Validation set fraction.

    test_fraction : float, default=0.0
        Fraction assigned to an optional internal test set.

    seed: int, default=42
        Random seed.

    Returns
    -------
    CaseSplit
        Disjoint case-level partitions.

    Notes
    -----
    Input IDs are sorted before shuffling, so their original input 
    order does not affect the split.

    Training and internal-test counts use floor (N * fraction).
    Remaining cases are assigned to validation.

    This funnctinon does not inspect field values, mesh nodes or operating
    parameters.

    """

    ids = _validate_ids(case_ids)

    if (
        not isinstance(seed, int) 
        or isinstance(seed, bool) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer.")

    fractions: tuple[float, float, float] = (
        train_fraction, val_fraction, test_fraction
    )

    if any(
        not math.isfinite(value)
        or value < 0.0 for value in fractions
    ):
        raise ValueError("Split fractins must be finite and non-negative.")

    if train_fraction <= 0.0 or val_fraction <= 0.0:
        raise ValueError("Training and validation fractionns must be positive.")

    if not math.isclose(
        math.fsum(fractions),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("Split fractions must be sum to 1.0.")

    ordered_ids: tuple[str, ...] = tuple(sorted(ids))
    n_cases: int = len(ordered_ids)

    n_train: int = math.floor(n_cases * train_fraction)

    n_test: int = math.floor(n_cases * test_fraction)

    n_val: int = n_cases - n_train - n_test

    if n_train == 0 or n_val == 0:
        raise ValueError(
            "Not enough cases for non-empty train and validation partitions."
        )

    if test_fraction > 0.0 and n_test == 0:
        raise ValueError(
            "Not enough cases for a non-empty test partitions."
        )

    rng: np.random.Generator = np.random.default_rng(seed)

    permutation: IntArray = np.asarray(
        rng.permutation(n_cases),
        dtype=np.int64,
    )

    shuffled_ids: list[str] = [
        ordered_ids[int(index)] for index in permutation
    ]

    train_ids: tuple[str, ...] = tuple(sorted(shuffled_ids[:n_train]))
    val_ids: tuple[str, ...] = tuple(sorted(shuffled_ids[n_train:n_train + n_val]))
    test_ids: tuple[str, ...] = tuple(sorted(shuffled_ids[n_train + n_val:]))

    return CaseSplit(
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        seed=seed,
    )


def validate_case_split(split: CaseSplit,
                        expected_case_ids: Sequence[str],
                        *,
                        holdout_case_ids: Sequence[str] = (),
                        ) -> None:
    """Validate split coverage and separation from holdout cases.

    Parameters
    ----------
    split : CaseSplit
        Genrated or reloaded case_level split.

    expected_case_ids : Sequence[str]
        The complete accepted DOE case ID collection.

    holdout_case_ids : Sequence[str], optional
        Known official holdout simulation identifiers.


    """

    expected = set(_validate_ids(expected_case_ids))
    actual = set(split.all_ids)

    missing = expected - actual
    extra = actual - expected

    if missing or extra:
        raise ValueError(
            "Split does not match expected DOE cases."
            f"Missing: {sorted(missing)}; "
            f"Extra: {sorted(extra)}"
        )

    holdout = set(_validate_ids(
        holdout_case_ids,
        allow_empty=True,
    ))

    overlap = actual & holdout

    if overlap:
        raise ValueError(
            "DOE ssplit overlaps with holdout cases: "
            f"{sorted(overlap)}"
        )


def save_case_split(split: CaseSplit,
                    output_path: str | Path,
                    ) -> Path:
    """Save a split to a reproducible JSON manifest.
    """
    destination: Path = Path(output_path)

    if destination.suffix.lower() != ".json":
        raise ValueError("Split manifest must have a .json extension.")

    payload: dict[str, object] = {
        "schema_version": 1,
        "seed": split.seed,
        "train_ids": list(split.train_ids),
        "val_ids": list(split.val_ids),
        "test_ids": list(split.test_ids),
    }

    destination.parent.mkdir(parents=True, exist_ok=True,)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=2,
            sort_keys=True,
        )
        file.write("\n")

    return destination



def load_case_split(input_path: str | Path,
                    ) -> CaseSplit:
    """Load and validate a saved JSON split manifest.
    """
    source: Path = Path(input_path)

    with source.open("r", encoding="utf-8") as file:
        payload: object = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError(
            "Split manifest must contain a JSON object."
        )

    if payload.get("schema_version") != 1:
        raise ValueError(
            "Unsupported split manifest schema version."
        )

    train = payload.get("train_ids")
    val = payload.get("val_ids")
    test = payload.get("test_ids")
    seed = payload.get("seed")

    if not all(
        isinstance(value, list)
        for value in (train, val, test)
    ):
        raise ValueError(
            "Split partitions must be JSON lists."
        )

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(
            "Manifest seed must be an integer."
        )

    return CaseSplit(
        train_ids=tuple(train),
        val_ids=tuple(val),
        test_ids=tuple(test),
        seed=seed,
    )
