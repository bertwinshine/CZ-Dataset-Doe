"""
File Description: Pytorch Batching of complete CZMeltBench CFD simulations
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-29
Version: 1.0

Concatenates variable-size case samples without changing node order.
Graph edges and quadrilateral cell indices receive per-case offsets.

No interpolation, padding, normalization fitting, or target modification
is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from czmeltbench.data.dataset import CZMeltSample



@dataclass(frozen=True)
class CZBatch:
    """PyTorch batch of complete CFD simulations.

    Floating tensors use the requested floating-point dtype.
    Connectivity and partition IDs use torch.int64.
    The interior mask uses torch.bool.

    The batch contains disjoint graph: no edge crosses case boundaries.
    """

    case_ids: tuple[str, ...]
    pos: torch.Tensor
    mu: torch.Tensor
    mu_scaled: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    y_physical: torch.Tensor
    edge_index: torch.Tensor
    cells: torch.Tensor
    volume_weights: torch.Tensor
    interior_mask: torch.Tensor
    node_batch: torch.Tensor
    node_ptr: torch.Tensor

    @property
    def num_cases(self) -> int:
        """NNumber of complete CFD simulations.
        """
        return len(self.case_ids)

    @property
    def num_nodes(self) -> int:
        """returnn total number of nodes in the bacth.
        """
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        """retrun total number of directed graph edges.
        """
        return int(self.edge_index.shape[1])

    def case_slice(self,
                   case_index: int,
                   ) -> slice:
        """Return the nodal slice corresponding to one simulation.
        """
        if not 0 <= case_index < self.num_cases:
            raise IndexError("Case index is out of range.")

        start: int = int(self.node_ptr[case_index].item())
        stop: int = int(self.node_ptr[case_index + 1].item())

        return slice(start, stop)

    def to(self,
           device: torch.device | str,
           ) -> CZBatch:
        """return a batch with all tensors transferred to a device.
        """
        return CZBatch(
            case_ids=self.case_ids,
            pos=self.pos.to(device),
            mu=self.mu.to(device),
            mu_scaled=self.mu_scaled.to(device),
            x=self.x.to(device),
            y=self.y.to(device),
            y_physical=self.y_physical.to(device),
            edge_index=self.edge_index.to(device),
            cells=self.cells.to(device),
            volume_weights=self.volume_weights.to(device),
            interior_mask=self.interior_mask.to(device),
            node_batch=self.node_batch.to(device),
            node_ptr=self.node_ptr.to(device),
        )


def _valida_sample(sample: CZMeltSample) -> None:
    """Check shapes and index ranges before bacthing a CFD case.
    """
    n_nodes: int = sample.num_nodes

    expected_shapes: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("pos", (n_nodes, 2)),
        ("mu", (3,)),
        ("mu_scaled", (3,)),
        ("x", (n_nodes, 5)),
        ("y", (n_nodes, 5)),
        ("y_physical", (n_nodes, 5)),
        ("volume_weights", (n_nodes,)),
        ("interior_mask", (n_nodes,)),
    )

    if n_nodes == 0:
        raise ValueError("A CFD sample must contain nodes.")

    if not isinstance(sample.case_id, str) or not sample.case_id.strip():
        raise ValueError("Sample case_id must be a nonempty string.")

    for name, shape in expected_shapes:
        array = np.asarray(getattr(sample, name))
        if array.shape != shape:
            raise ValueError(
                f"{sample.case_id}: {name} must have shape {shape}."
            )

    if (
        sample.edge_index.ndim != 2
        or sample.edge_index.shape[0] != 2
        or sample.edge_index.shape[1] == 0
    ):
        raise ValueError("edge_index must have shape (2, E).")

    if (
        sample.cells.ndim != 2 
        or sample.cells.shape[1] != 4
        or sample.cells.shape[0] == 0
    ):
        raise ValueError("cells must have shape (C, 4).")

    for name in (
        "pos", "mu", "mu_scaled", "x", "y", "y_physical", "volume_weights",
    ):
        if not np.isfinite(np.asarray(getattr(sample, name))).all():
            raise ValueError(
                f"{sample.case_id}: {name} contains non-finite values."
            )

    weights = np.asarray(sample.volume_weights)
    if np.any(weights < 0.0) or not float(weights.sum()) > 0.0:
        raise ValueError("Volume weights must be non-negative with positive sum.")

    for name in ("edge_index", "cells"):
        indices = np.asarray(getattr(sample, name))

        if indices.dtype.kind not in ("i", "u"):
            raise ValueError(f"{name} must contain integer node IDs.")

        if np.any(indices < 0) or np.any(indices >= n_nodes):
            raise ValueError(
                f"{sample.case_id}: {name} contains out-of-range node IDs."
            )

    if np.asarray(sample.interior_mask).dtype.kind != "b":
        raise ValueError("interior_mask must have Boolean dtype.")


def collate_cz_samples(samples: Sequence[CZMeltSample],
                       *,
                       dtype: torch.dtype = torch.float32,
                       ) -> CZBatch:
    """Collate complete CFD cases into a disjoint PyTorch graph batch.

    Parameters
    ----------
    samples : Sequence[CZMeltSample]
        Complete CFD samples from CZCasedataset.

    dtype : torch.dtype, default=torch.float32
        Floating-point type for model inputs, targets, and weights.
        torch.float64 is also supported for higher-precision workflows.

    Returns
    -------
    CZBatch
        Batched fields, operating parameters, connecctivity and metadata.

    NNotes
    ------
    The originnal node order of each sample is preserved.
    Edge and cell indices are offset by the cumulative node count.
    The normalizer must already have been fitted onn training cases.
    """

    if not samples:
        raise ValueError("Cannnot collate an empty sample collection.")

    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64.")

    ids: tuple[str, ...] = tuple(sample.case_id for sample in samples)

    if len(ids) != len(set(ids)):
        raise ValueError("A batch must not contain duplicates case IDs.")

    for sample in samples:
        _valida_sample(sample)

    def floating(name: str) -> torch.Tensor:
        """Concatenate nodal floating-point data.
        """
        return torch.cat(
            [
                torch.as_tensor(
                    np.asarray(getattr(sample, name), copy=True),
                    dtype=dtype,
                )
                for sample in samples
            ],
            dim=0,
        )

    def parameters(name: str) -> torch.Tensor:
        """Stack one operating-parameter vector per case.
        """
        return torch.stack(
            [
                torch.as_tensor(
                    np.array(getattr(sample, name), copy=True),
                    dtype=dtype,
                )
                for sample in samples
            ],
            dim=0,
        )

    node_counts: list[int] = [
        sample.num_nodes for sample in samples
    ]

    cumulative: list[int] = [0]

    for count in node_counts:
        cumulative.append(cumulative[-1] + count)

    edge_parts: list[torch.Tensor] = []
    cell_parts: list[torch.Tensor] = []

    for sample, offset in zip(samples, cumulative[:-1]):
        edges = torch.as_tensor(
            np.array(sample.edge_index, copy=True),
            dtype=torch.int64,
        )
        cells = torch.as_tensor(
            np.array(sample.cells, copy=True),
            dtype=torch.int64,
        )

        edge_parts.append(edges + offset)
        cell_parts.append(cells + offset)

    node_batch = torch.repeat_interleave(
        torch.arange(len(samples), dtype=torch.int64),
        torch.tensor(node_counts, dtype=torch.int64),
    )

    return CZBatch(
        case_ids=ids,
        pos=floating("pos"),
        mu=parameters("mu"),
        mu_scaled=parameters("mu_scaled"),
        x=floating("x"),
        y=floating("y"),
        y_physical=floating("y_physical"),
        edge_index=torch.cat(edge_parts, dim=1),
        cells=torch.cat(cell_parts, dim=0),
        volume_weights=floating("volume_weights"),
        interior_mask=torch.cat(
            [
                torch.as_tensor(
                    np.array(sample.interior_mask, copy=True),
                    dtype=torch.bool,
                )
                for sample in samples
            ],
            dim=0,
        ),
        node_batch=node_batch,
        node_ptr=torch.tensor(cumulative, dtype=torch.int64),
    )