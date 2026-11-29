"""
File Description: Unit tests for leakeage free CZMeltBench normalizationn.
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-29
Version: 1.0
"""


from pathlib import Path
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from czmeltbench.data.normalization import CZNormalizer


FloatArray: TypeAlias = NDArray[np.float64]


class SyntheticReader:
    """Small simulation reader with unequal training mesh sizes."""

    def __init__(self) -> None:
        """Initialize data used by normalizer tests."""
        self.loaded_ids: list[str] = []

    def load_arrays(
        self,
        case_id: str,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return synthetic training or validation data."""
        self.loaded_ids.append(case_id)

        if case_id == "train_0":
            n_nodes = 2
            mu = np.array([10.0, -5.0, 1700.0])
            temperature = 100.0
        elif case_id == "train_1":
            n_nodes = 4
            mu = np.array([20.0, -5.0, 1800.0])
            temperature = 300.0
        elif case_id == "val_0":
            n_nodes = 3
            mu = np.array([999.0, 999.0, 9999.0])
            temperature = 100000.0
        else:
            raise KeyError(case_id)

        pos: FloatArray = np.column_stack((
            np.linspace(0.0, 0.3, n_nodes),
            np.zeros(n_nodes),
        ))

        y: FloatArray = np.zeros(
            (n_nodes, 5), dtype=np.float64
        )
        y[:, 0] = np.arange(n_nodes, dtype=np.float64)
        y[:, 3] = 7.0
        y[:, 4] = temperature

        return (
            pos,
            np.asarray(mu, dtype=np.float64),
            y,
        )


@pytest.fixture
def reader() -> SyntheticReader:
    """Provide a fresh synthetic reader."""
    return SyntheticReader()


@pytest.fixture
def normalizer(reader: SyntheticReader) -> CZNormalizer:
    """Fit the normalizer using training cases only."""
    return CZNormalizer.fit(
        reader,
        train_case_ids=["train_0", "train_1"],
    )


def test_training_cases_only(
    reader: SyntheticReader,
) -> None:
    """Fitting must never load the validation case."""
    normalizer = CZNormalizer.fit(
        reader,
        train_case_ids=["train_0", "train_1"],
    )

    assert reader.loaded_ids == ["train_0", "train_1"]
    assert "val_0" not in normalizer.train_case_ids


def test_equal_case_weighting(
    normalizer: CZNormalizer,
) -> None:
    """Different node counts must not change case weighting."""
    assert normalizer.field_stats.mean[4] == pytest.approx(
        200.0
    )

    assert normalizer.field_stats.std[4] == pytest.approx(
        100.0
    )

    # Parameter statistics are calculated once per case.
    assert normalizer.parameter_stats.mean[0] == pytest.approx(
        15.0
    )


def test_parameter_transform(
    normalizer: CZNormalizer,
) -> None:
    """Operating parameters should standardize correctly."""
    mu: FloatArray = np.array(
        [20.0, -5.0, 1800.0],
        dtype=np.float64,
    )

    scaled = normalizer.transform_parameters(mu)

    np.testing.assert_allclose(
        scaled,
        [1.0, 0.0, 1.0],
    )


def test_field_round_trip(
    normalizer: CZNormalizer,
    reader: SyntheticReader,
) -> None:
    """Inverse transformation must restore physical CFD fields."""
    _, _, y = reader.load_arrays("train_1")

    original = y.copy()

    y_scaled = normalizer.transform_fields(y)
    restored = normalizer.inverse_fields(y_scaled)

    np.testing.assert_allclose(
        restored,
        original,
        rtol=1e-12,
        atol=1e-12,
    )

    np.testing.assert_array_equal(y, original)


def test_constant_field_handling(
    normalizer: CZNormalizer,
) -> None:
    """Constant pressure fields must not cause division by zero."""
    assert normalizer.field_stats.std[3] == 0.0
    assert normalizer.field_stats.scale[3] == 1.0

    y: FloatArray = np.array(
        [[0.0, 0.0, 0.0, 7.0, 100.0]],
        dtype=np.float64,
    )

    scaled = normalizer.transform_fields(y)

    assert scaled[0, 3] == pytest.approx(0.0)


def test_fit_input_order_independent(
    reader: SyntheticReader,
) -> None:
    """Input case order must not alter the fitted statistics."""
    first = CZNormalizer.fit(
        reader,
        ["train_0", "train_1"],
    )

    second = CZNormalizer.fit(
        reader,
        ["train_1", "train_0"],
    )

    np.testing.assert_array_equal(
        first.field_stats.mean,
        second.field_stats.mean,
    )

    np.testing.assert_array_equal(
        first.field_stats.std,
        second.field_stats.std,
    )

    assert first.train_case_ids == second.train_case_ids


def test_manifest_round_trip(
    normalizer: CZNormalizer,
    tmp_path: Path,
) -> None:
    """Saved scaling statistics must reload unchanged."""
    path = normalizer.save(
        tmp_path / "normalizer.json"
    )

    restored = CZNormalizer.load(path)

    assert restored.train_case_ids == normalizer.train_case_ids

    np.testing.assert_array_equal(
        restored.parameter_stats.mean,
        normalizer.parameter_stats.mean,
    )

    np.testing.assert_array_equal(
        restored.field_stats.std,
        normalizer.field_stats.std,
    )

    mu: FloatArray = np.array(
        [12.0, -5.0, 1730.0],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        restored.transform_parameters(mu),
        normalizer.transform_parameters(mu),
    )


def test_invalid_inputs_rejected(
    normalizer: CZNormalizer,
    reader: SyntheticReader,
) -> None:
    """Reject malformed inputs and duplicate case identifiers."""
    with pytest.raises(ValueError, match="unique"):
        CZNormalizer.fit(
            reader,
            ["train_0", "train_0"],
        )

    with pytest.raises(ValueError, match="shape"):
        normalizer.transform_fields(
            np.zeros((4, 4), dtype=np.float64)
        )

    with pytest.raises(ValueError, match="nonfinite"):
        normalizer.transform_parameters(
            np.array([1.0, np.nan, 3.0])
        )


def test_scaling_statistics_are_read_only(
    normalizer: CZNormalizer,
) -> None:
    """Stored normalization statistics must resist direct mutation."""
    with pytest.raises(ValueError):
        normalizer.field_stats.mean[4] = 999.0
