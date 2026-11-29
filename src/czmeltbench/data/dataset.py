"""
File Description: Model independent per-case training dataset fro CZMeltBench
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-29
Version: 1.0

Each item contains one entire CFD simulation in original node order.

Normalized inputs and targets are supplied alongside physical data, native 
quadrilateral connnectivity, boundary masks, and quadrature weights. 
NNo innterpolation, node reordering or CFD farget replacemnt occurs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray

from czmeltbench.constants import FIELD_COLUMNS, PARAMETER_COLUMNS
from czmeltbench.data.normalization import CZNormalizer
from czmeltbench.geometry.boundaries import identify_boundaries
from czmeltbench.geometry.connectivity import build_connectivity
from czmeltbench.geometry.mesh import build_logical_mesh
from czmeltbench.geometry.quadrature import compute_mesh_quadrature


FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]


INPUT_COLUMNS: tuple[str, ...] = (
    "r",
    "z",
    *PARAMETER_COLUMNS,
)



class DatasetReader(Protocol):
    """Reader interface expected by hte case dataset.
    """

    def load_arrays(self,
                    case_id: str,
                    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return pos (N, 2), mu (3, ). and y (N, 5).
        """
        ...



@dataclass(frozen=True)
class CZMeltSample:
    """One complete CFD case prepared for ML.

    Attributes
    ----------
    case_id : str
        Unique simulation identifier.
    pos : FloatArray
        Physical coordinates (N, 2), in [m]
    mu : FloatArray
        Physical operating parameters (3,).
    mu_scaled : FloatArray
        normalized operating parameters (3,).
    x : FloatArray
        Model input features (N ,5), containing coordinates and 
        broadcast normalized operating parameters.
    y : FloatArray
        Normalized CFD targets (N, 5).
    y_physical : FloatArray
        Originnal CFD targets (N, 5), in physical units.
    edge_index : IntArray
        Directed graph connectivity (2, E).
    cells : IntArray
        Native quadrilateral cells (C, 4).
    volume_weights : FloatArray
        Axisymmetric nodal volume weights (N,).
    interior_mask : BoolArray
        True for interior mesh nodes (N,).
    """

    case_id: str
    pos: FloatArray
    mu: FloatArray
    mu_scaled: FloatArray
    x: FloatArray
    y: FloatArray
    y_physical: FloatArray
    edge_index: IntArray
    cells: IntArray
    volume_weights: FloatArray
    interior_mask: BoolArray

    @property
    def num_nodes(self) -> int:
        """Return the number of CFD mesh nodes.
        """
        return int(self.pos.shape[0])

    @property
    def num_edges(self) -> int:
        """Return the number of directed graph edges.
        """
        return int(self.edge_index.shape[1])

    @property
    def num_cells(self) -> int:
        """Return the number of quadrilateral cells.
        """
        return int(self.cells.shape[0])



def _validate_case_arrays(case_id: str,
                          pos: FloatArray,
                          mu: FloatArray,
                          y: FloatArray,
                          ) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate shapes and finite values of a CFD simulationn.
    """
    coordinates: FloatArray = np.asarray(
        pos, dtype=np.float64
    )
    parameters: FloatArray = np.asarray(
        mu, dtype=np.float64
    )
    fields: FloatArray = np.asarray(
        y, dtype=np.float64
    )

    if (
        coordinates.ndim != 2 or coordinates.shape[1] != 2
        or coordinates.shape[0] == 0
    ):
        raise ValueError(
            f"{case_id}: pos must have non-empty shape (N, 2)."
        )

    if parameters.shape != (len(PARAMETER_COLUMNS),):
        raise ValueError(
            f"{case_id}: mu must have shape "
            f"({len(PARAMETER_COLUMNS)},)."
        )

    if fields.shape != (len(coordinates), len(FIELD_COLUMNS)):
        raise ValueError(
            f"{case_id}: mu must have shape "
            f"(N, {len(FIELD_COLUMNS)})."
        )

    if not (
        np.isfinite(coordinates).all()
        and np.isfinite(parameters).all()
        and np.isfinite(fields).all()
    ):
        raise ValueError(
            f"{case_id}: coordinates, parameters and fields "
            "must contain only finite values."
        )

    return (
        coordinates.copy(),
        parameters.copy(),
        fields.copy(),
    )


def _build_edge_index(cells: IntArray) -> IntArray:
    """Construct unique bidirectional graph edges from quad cells.

    each quadrilateral contributes its four perimeter edges. Shared edges
    are deduplicated. Both directions are inncluded.

    Parameters
    ----------
    cells : IntArray
        Quadrilateral cell node IDs, shape (C, 4).

    Returns
    -------
    IntArray
        Directed edges with shape (2, E).

    Notes
    -----
    The four node IDs in each cell must follow its perimeter, as provided 
    by build_connnectivity().

    """
    quads: IntArray = np.asarray(cells, dtype=np.int64)

    if (
        quads.ndim != 2 or quads.shape[1] != 4 or quads.shape[0] == 0
    ):
        raise ValueError("cells must have non-empty shape (C, 4).")

    perimeter: IntArray = np.concatenate(
        (
            quads[:, [0, 1]],
            quads[:, [1, 2]],
            quads[:, [2, 3]],
            quads[:, [3, 0]],
        ),
        axis=0,
    )

    # Make undirected edges cannonical before deduplication.
    undirected: IntArray = np.unique(
        np.sort(perimeter, axis=1),
        axis=0,
    )

    directed: IntArray = np.concatenate(
        (
            undirected,
            undirected[:, ::-1],
        ),
        axis=0,
    )

    return np.ascontiguousarray(directed.T, dtype=np.int64)



class CZCaseDataset:
    """Read and prepare one CFD case per dataset item.

    Attributes
    ----------
    reader : DatasetReader
        Reader for teh original simulation arrays.
    case_ids : Sequence[str]
        Explicit list of IDs for this dataset partition.
    normalizer : CZNormalizer
        Already-fitted training-only normalizer.

    Notes
    -----
    Pass split.train_ids to construct the training dataset.
    Pass split.val_ids with the same normalizer for validation.

    The dataset does not refit normalization statistics.

    Each __getitem__ call loads and prepares one case.
    This avoids retaining all CFd simulations in memory.
    """

    def __init__(self,
                 reader: DatasetReader,
                 case_ids: Sequence[str],
                 normalizer: CZNormalizer,
                 ) -> None:
        """Initialize and valiate dataset configuration.
        """
        ids: tuple[str, ...] = tuple(case_ids)

        if not ids or any(
            not isinstance(case_id, str) or not case_id.strip()
            for case_id in ids
        ):
            raise ValueError(
                "case_ids must contain non-empty strings."
            )

        if len(ids) != len(set(ids)):
            raise ValueError(
                "case_ids must not contain duplicates."
            )


        self.reader: DatasetReader = reader
        self.case_ids: tuple[str, ...] = ids
        self.normalizer: CZNormalizer = normalizer


    def __len__(self) -> int:
        """Return the number of complete CFD cases.
        """
        return len(self.case_ids)

    def __getitem__(self,
                    index: int) -> CZMeltSample:
        """Load and prepare one case while preserving native node IDs.
        """
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError("Dataset index must be an integer.")

        case_id: str = self.case_ids[index]

        pos_raw, mu_raw, y_raw = self.reader.load_arrays(case_id)

        pos, mu, y_physical = _validate_case_arrays(
            case_id,
            pos_raw,
            mu_raw,
            y_raw
        )

        # Preserve original CFD node ordering
        mesh = build_logical_mesh(pos)
        connectivity = build_connectivity(mesh)

        cells: IntArray = np.asarray(
            connectivity.cells,
            dtype=np.int64,
        ).copy()

        edge_index: IntArray = _build_edge_index(cells)

        quadrature = compute_mesh_quadrature(pos, cells)

        volume_weights: FloatArray = np.asarray(
            quadrature.node_volume_weights,
            dtype=np.float64,
        ).copy()

        boundaries = identify_boundaries(pos)

        interior_mask: BoolArray = np.asarray(
            boundaries["interior"],
            dtype=np.bool_,
        ).copy()

        if volume_weights.shape != (len(pos),):
            raise ValueError(
                f"{case_id}: invalid node volume weight shape."
            )

        if (
            not np.isfinite(volume_weights).all()
            or np.any(volume_weights < 0.0)
            or float(np.sum(volume_weights)) <= 0.0
        ):
            raise ValueError(
                f"{case_id}: invalid quadrature weights."
            )

        if interior_mask.shape != (len(pos),):
            raise ValueError(
                f"{case_id}: invalid interior mask shape."
            )

        mu_scaled: FloatArray = (
            self.normalizer.transform_parameters(mu)
        )

        y_scaled: FloatArray = (
            self.normalizer.transform_fields(y_physical)
        )

        # Coordinates stay in meters; operating condition are scaled
        x: FloatArray = np.column_stack(
            (
                pos,
                np.broadcast_to(
                    mu_scaled,
                    (len(pos), len(PARAMETER_COLUMNS)),
                ),
            )
        )

        return CZMeltSample(
            case_id=case_id,
            pos=pos,
            mu=mu,
            mu_scaled=mu_scaled,
            x=x,
            y=y_scaled,
            y_physical=y_physical,
            edge_index=edge_index,
            cells=cells,
            volume_weights=volume_weights,
            interior_mask=interior_mask,
        )