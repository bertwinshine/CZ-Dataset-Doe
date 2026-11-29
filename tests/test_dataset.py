"""
File Description: Unit test for native-mesh CFD training dataset preparation.
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-29
Version: 1.0
"""

from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from czmeltbench.data.dataset import (
    CZCaseDataset,
    CZMeltSample,
    _build_edge_index,
)
from czmeltbench.data.normalization import CZNormalizer


FloatArray: TypeAlias = NDArray[np.float64]


class SyntheticReader:
    """Small native-grid CFD dataset with two operating conditions."""

    def load_arrays(
        self,
        case_id: str,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return a complete 3-by-3 structured CFD case."""
        if case_id not in ("case_000", "case_001"):
            raise KeyError(case_id)

        r: FloatArray = np.linspace(0.0, 0.30, 3)
        z: FloatArray = np.linspace(0.0, 0.15, 3)

        rr, zz = np.meshgrid(r, z, indexing="xy")

        pos: FloatArray = np.column_stack(
            (rr.ravel(), zz.ravel())
        )

        case_number: int = int(case_id[-1])

        mu: FloatArray = np.array(
            [
                10.0 + 10.0 * case_number,
                -5.0,
                1700.0 + 100.0 * case_number,
            ],
            dtype=np.float64,
        )

        y: FloatArray = np.column_stack(
            (
                pos[:, 0],
                pos[:, 1],
                pos[:, 0] + pos[:, 1],
                np.full(len(pos), 5.0),
                np.full(
                    len(pos),
                    1700.0 + 100.0 * case_number,
                ),
            )
        )

        return pos, mu, y


@pytest.fixture
def reader() -> SyntheticReader:
    """Provide a synthetic CFD reader."""
    return SyntheticReader()


@pytest.fixture
def normalizer(reader: SyntheticReader) -> CZNormalizer:
    """Fit training statistics from two synthetic cases."""
    return CZNormalizer.fit(
        reader,
        ["case_000", "case_001"],
    )


@pytest.fixture
def dataset(
    reader: SyntheticReader,
    normalizer: CZNormalizer,
) -> CZCaseDataset:
    """Construct a two-case training dataset."""
    return CZCaseDataset(
        reader=reader,
        case_ids=("case_000", "case_001"),
        normalizer=normalizer,
    )


def test_dataset_length_and_case_order(
    dataset: CZCaseDataset,
) -> None:
    """Dataset length and IDs must match the requested cases."""
    assert len(dataset) == 2
    assert dataset[0].case_id == "case_000"
    assert dataset[1].case_id == "case_001"


def test_sample_shapes(
    dataset: CZCaseDataset,
) -> None:
    """A sample must contain correctly shaped model-ready arrays."""
    sample: CZMeltSample = dataset[0]

    assert sample.pos.shape == (9, 2)
    assert sample.mu.shape == (3,)
    assert sample.mu_scaled.shape == (3,)
    assert sample.x.shape == (9, 5)
    assert sample.y.shape == (9, 5)
    assert sample.y_physical.shape == (9, 5)

    assert sample.cells.shape == (4, 4)
    assert sample.edge_index.shape == (2, 24)

    assert sample.volume_weights.shape == (9,)
    assert sample.interior_mask.shape == (9,)

    assert sample.num_nodes == 9
    assert sample.num_cells == 4
    assert sample.num_edges == 24


def test_original_node_order_preserved(
    reader: SyntheticReader,
    dataset: CZCaseDataset,
) -> None:
    """Dataset preparation must never permute CFD nodal arrays."""
    pos, mu, y = reader.load_arrays("case_000")
    sample = dataset[0]

    np.testing.assert_array_equal(sample.pos, pos)
    np.testing.assert_array_equal(sample.mu, mu)
    np.testing.assert_array_equal(sample.y_physical, y)

    np.testing.assert_array_equal(
        sample.x[:, :2],
        pos,
    )


def test_normalized_targets_invert(
    dataset: CZCaseDataset,
    normalizer: CZNormalizer,
) -> None:
    """Normalized targets must recover the original CFD fields."""
    sample = dataset[0]

    restored = normalizer.inverse_fields(sample.y)

    np.testing.assert_allclose(
        restored,
        sample.y_physical,
        rtol=1e-12,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        sample.x[:, 2:],
        np.broadcast_to(sample.mu_scaled, (9, 3)),
    )


def test_graph_edges_are_bidirectional(
    dataset: CZCaseDataset,
) -> None:
    """Every graph edge must have its reverse."""
    sample = dataset[0]

    edges = {
        (int(source), int(target))
        for source, target in sample.edge_index.T
    }

    assert len(edges) == sample.num_edges

    for source, target in edges:
        assert (target, source) in edges

    assert min(min(pair) for pair in edges) >= 0
    assert max(max(pair) for pair in edges) < sample.num_nodes


def test_quadrature_and_interior_mask(
    dataset: CZCaseDataset,
) -> None:
    """Quadrature must describe the axisymmetric melt volume."""
    sample = dataset[0]

    expected_volume: float = (
        np.pi * 0.30**2 * 0.15
    )

    assert np.isfinite(sample.volume_weights).all()
    assert np.all(sample.volume_weights >= 0.0)

    assert np.sum(sample.volume_weights) == pytest.approx(
        expected_volume,
        rel=1e-10,
    )

    assert sample.interior_mask.dtype == np.bool_


def test_duplicate_case_ids_rejected(
    reader: SyntheticReader,
    normalizer: CZNormalizer,
) -> None:
    """A simulation must not occur twice in one dataset partition."""
    with pytest.raises(ValueError, match="duplicates"):
        CZCaseDataset(
            reader,
            ("case_000", "case_000"),
            normalizer,
        )


def test_invalid_graph_cells_rejected() -> None:
    """Malformed quadrilateral cell arrays must be rejected."""
    with pytest.raises(ValueError, match="shape"):
        _build_edge_index(
            np.zeros((2, 3), dtype=np.int64)
        )


def test_sample_access_does_not_modify_reader(
    reader: SyntheticReader,
    dataset: CZCaseDataset,
) -> None:
    """Sample construction must not modify the source CFD arrays."""
    pos_before, mu_before, y_before = reader.load_arrays(
        "case_000"
    )

    _ = dataset[0]

    pos_after, mu_after, y_after = reader.load_arrays(
        "case_000"
    )

    np.testing.assert_array_equal(pos_after, pos_before)
    np.testing.assert_array_equal(mu_after, mu_before)
    np.testing.assert_array_equal(y_after, y_before)
