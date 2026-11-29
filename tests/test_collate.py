"""
File Description: Unit tests for PyTorch batching of CZMeltBench CFD sampoles.
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-29
Version: 1.0
"""


from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from czmeltbench.data.collate import (
    CZBatch,
    collate_cz_samples,
)
from czmeltbench.data.dataset import (
    CZMeltSample,
    _build_edge_index,
)


def make_sample(case_id: str, nr: int) -> CZMeltSample:
    """Construct a small complete quadrilateral CFD sample.

    Uses two axial levels and a configurable number of radial nodes.
    """
    r = np.linspace(0.0, 0.3, nr)
    z = np.array([0.0, 0.15])

    rr, zz = np.meshgrid(r, z, indexing="xy")
    pos = np.column_stack((rr.ravel(), zz.ravel()))

    cells = np.array(
        [
            [j, j + 1, j + 1 + nr, j + nr]
            for j in range(nr - 1)
        ],
        dtype=np.int64,
    )

    mu = np.array([10.0, -5.0, 1700.0])
    mu_scaled = np.array([0.5, -0.5, 1.0])

    x = np.column_stack((
        pos,
        np.broadcast_to(mu_scaled, (len(pos), 3)),
    ))

    y_physical = np.column_stack((
        pos[:, 0],
        pos[:, 1],
        pos[:, 0] + pos[:, 1],
        np.full(len(pos), 5.0),
        np.full(len(pos), 1700.0),
    ))

    y = y_physical / np.array([
        1.0, 1.0, 1.0, 10.0, 1000.0
    ])

    return CZMeltSample(
        case_id=case_id,
        pos=pos,
        mu=mu,
        mu_scaled=mu_scaled,
        x=x,
        y=y,
        y_physical=y_physical,
        edge_index=_build_edge_index(cells),
        cells=cells,
        volume_weights=np.full(len(pos), 1.0 / len(pos)),
        interior_mask=np.zeros(len(pos), dtype=np.bool_),
    )


@pytest.fixture
def samples() -> list[CZMeltSample]:
    """Create two different mesh sizes."""
    return [
        make_sample("case_000", nr=2),  # 4 nodes
        make_sample("case_001", nr=3),  # 6 nodes
    ]


def test_batch_shapes(
    samples: list[CZMeltSample],
) -> None:
    """Variable-size simulations should form one consistent batch."""
    batch = collate_cz_samples(samples)

    assert batch.num_cases == 2
    assert batch.num_nodes == 10

    assert batch.x.shape == (10, 5)
    assert batch.y.shape == (10, 5)
    assert batch.pos.shape == (10, 2)
    assert batch.mu.shape == (2, 3)
    assert batch.mu_scaled.shape == (2, 3)

    assert batch.edge_index.shape == (2, 22)
    assert batch.cells.shape == (3, 4)
    assert batch.volume_weights.shape == (10,)
    assert batch.interior_mask.shape == (10,)


def test_graph_indices_are_offset(
    samples: list[CZMeltSample],
) -> None:
    """Second graph must use its offset node IDs."""
    batch = collate_cz_samples(samples)

    first_edges = samples[0].edge_index.shape[1]

    np.testing.assert_array_equal(
        batch.edge_index[:, :first_edges].numpy(),
        samples[0].edge_index,
    )

    np.testing.assert_array_equal(
        batch.edge_index[:, first_edges:].numpy(),
        samples[1].edge_index + 4,
    )

    np.testing.assert_array_equal(
        batch.cells[1:].numpy(),
        samples[1].cells + 4,
    )

    assert int(batch.edge_index.max()) == 9


def test_node_partitions(
    samples: list[CZMeltSample],
) -> None:
    """Batch pointers must recover each original case exactly."""
    batch = collate_cz_samples(samples)

    assert batch.node_ptr.tolist() == [0, 4, 10]
    assert batch.node_batch.tolist() == [
        0, 0, 0, 0,
        1, 1, 1, 1, 1, 1,
    ]

    for i, sample in enumerate(samples):
        region = batch.case_slice(i)

        np.testing.assert_allclose(
            batch.x[region].numpy(),
            sample.x,
            rtol=1e-6,
            atol=1e-6,
        )

        np.testing.assert_allclose(
            batch.y_physical[region].numpy(),
            sample.y_physical,
            rtol=1e-6,
            atol=1e-6,
        )


def test_no_cross_case_graph_edges(
    samples: list[CZMeltSample],
) -> None:
    """Every graph edge must connect nodes of the same simulation."""
    batch = collate_cz_samples(samples)

    source, target = batch.edge_index

    assert torch.equal(
        batch.node_batch[source],
        batch.node_batch[target],
    )


def test_quadrature_weights_preserved(
    samples: list[CZMeltSample],
) -> None:
    """Node weights must not be renormalized by the collator."""
    batch = collate_cz_samples(samples)

    for i, sample in enumerate(samples):
        region = batch.case_slice(i)

        np.testing.assert_allclose(
            batch.volume_weights[region].numpy(),
            sample.volume_weights,
            rtol=1e-6,
            atol=1e-6,
        )


def test_float64_precision(
    samples: list[CZMeltSample],
) -> None:
    """Double precision must be available when requested."""
    batch = collate_cz_samples(
        samples,
        dtype=torch.float64,
    )

    assert batch.x.dtype == torch.float64
    assert batch.y.dtype == torch.float64
    assert batch.pos.dtype == torch.float64

    assert batch.edge_index.dtype == torch.int64
    assert batch.node_batch.dtype == torch.int64
    assert batch.interior_mask.dtype == torch.bool

    np.testing.assert_array_equal(
        batch.y.numpy()[:4],
        samples[0].y,
    )


def test_device_transfer(
    samples: list[CZMeltSample],
) -> None:
    """The entire batch should transfer consistently to a device."""
    batch = collate_cz_samples(samples)
    transferred = batch.to(torch.device("cpu"))

    assert isinstance(transferred, CZBatch)
    assert transferred.case_ids == batch.case_ids
    assert transferred.x.device.type == "cpu"

    torch.testing.assert_close(transferred.x, batch.x)
    torch.testing.assert_close(
        transferred.edge_index,
        batch.edge_index,
    )


def test_invalid_indices_rejected(
    samples: list[CZMeltSample],
) -> None:
    """Out-of-range graph node IDs must not enter a training batch."""
    invalid_edges = samples[0].edge_index.copy()
    invalid_edges[0, 0] = 999

    bad = replace(samples[0], edge_index=invalid_edges)

    with pytest.raises(ValueError, match="out-of-range"):
        collate_cz_samples([bad])


def test_duplicate_cases_rejected(
    samples: list[CZMeltSample],
) -> None:
    """A batch should not contain the same simulation twice."""
    with pytest.raises(ValueError, match="duplicate"):
        collate_cz_samples([samples[0], samples[0]])


def test_empty_batch_rejected() -> None:
    """Empty collections must not produce invalid batches."""
    with pytest.raises(ValueError, match="empty"):
        collate_cz_samples([])


def test_pytorch_dataloader(
    samples: list[CZMeltSample],
) -> None:
    """The collator must work with a standard PyTorch DataLoader."""
    loader = DataLoader(
        samples,
        batch_size=2,
        shuffle=False,
        collate_fn=collate_cz_samples,
    )

    batches = list(loader)

    assert len(batches) == 1
    assert isinstance(batches[0], CZBatch)
    assert batches[0].case_ids == ("case_000", "case_001")
    assert batches[0].num_nodes == 10
