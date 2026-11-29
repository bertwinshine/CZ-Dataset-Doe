# CZMeltBench

```text
CZ-Dataset-Doe/
├── pyproject.toml
├── README.md
├── src/
│   └── czmeltbench/
│       ├── __init__.py
│       ├── constants.py
│       ├── data/
│       │   ├── reader.py
│       │   ├── splits.py
│       │   ├── normalization.py
│       │   ├── dataset.py
│       │   └── collate.py                  # Implemented; tests pending confirmation
│       ├── geometry/
│       │   ├── mesh.py
│       │   ├── boundaries.py
│       │   ├── connectivity.py
│       │   └── quadrature.py
│       ├── physics/
│       │   ├── boundary_conditions.py
│       │   ├── features.py
│       │   └── quantities.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   ├── evaluator.py
│       │   └── benchmark.py
│       └── visualization/
│           ├── fields.py
│           ├── vtk.py
│           └── interactive.py
└── tests/
    ├── test_splits.py
    ├── test_normalization.py
    ├── test_dataset.py
    ├── test_collate.py                # Tests pending confirmation
    ├── test_visualization.py
    ├── test_vtk_visualization.py
    └── test_benchmark.py
```

> **Project layout:** This tree documents the CZMeltBench modules developed in the current work. It is not a complete listing of the upstream repository; additional files, tests, and dataset directories may be present. `collate.py` and its tests have been drafted, but a passing test run has not yet been reported.

## Overview

**CZMeltBench** is a Python framework for preparing, inspecting, evaluating, and eventually training machine-learning models on **axisymmetric Czochralski (CZ) silicon melt CFD** simulations. It targets reproducible comparisons of graph neural networks (GNNs), neural operators (including Transolver and DeepONet), and physics-informed neural networks (PINNs).

The central data-integrity rule is to **preserve the CFD solver's original nodal values and node ordering**. Mesh reconstruction is used for geometry, plotting, and graph connectivity; it does not reorder the stored targets, interpolate the data, impose analytical boundary values on supervised targets, or adjust the pressure gauge.

## Current status

| Area | Implemented functionality | Validation status |
| --- | --- | --- |
| Data access | Read coordinates, operating parameters, and CFD nodal fields by case | Implemented |
| Geometry | Logical mesh, boundary masks, quadrilateral connectivity, axisymmetric quadrature | Implemented |
| Physics | Boundary-condition utilities, features, and derived quantities | Implemented |
| Evaluation | Per-field metrics, case-level evaluation, multi-case aggregation | Implemented; benchmark unit tests developed |
| Visualization | Matplotlib comparisons, PyVista viewing, ParaView `.vtu` export | Visualization and VTU tests reported passing after fixes |
| Dataset splitting | Deterministic simulation-level splits and JSON manifests | Tests reported passing |
| Normalization | Training-only parameter and target standardization; JSON persistence | Tests reported passing |
| Per-case dataset | Model-independent `CZCaseDataset` and `CZMeltSample` | 9 dataset tests reported passing |
| PyTorch batching | Disjoint-graph `CZBatch` and collator for variable-size cases | Implemented in draft; tests **not yet confirmed** |
| Model training | Training loops, checkpoints, GNN/Transolver/DeepONet/PINN baselines | **Not yet implemented** |

*Validation status is based on the development test runs reported so far; a fresh full-suite run is recommended before merging.*

## CFD dataset conventions

The working dataset contains **254 accepted design-of-experiments (DOE) cases** and **38 accepted external holdout cases**. The base mesh has **8,181 nodes** (81 axial levels × 101 radial levels); additional coarse and fine meshes contain 2,091 and 32,200 nodes, respectively. Counts refer to the accepted dataset described during development, not automatically discovered repository contents.

Each case is read as:

```python
pos, mu, y = reader.load_arrays(case_id)
```

| Array | Shape | Column order | Units |
| --- | --- | --- | --- |
| `pos` | `(N, 2)` | `r`, `z` | m |
| `mu` | `(3,)` | `crystal_rpm`, `crucible_rpm`, `t_hot` | rpm, rpm, K |
| `y` | `(N, 5)` | `u_r`, `u_z`, `u_swirl`, `p`, `T` | m/s, m/s, m/s, Pa, K |

Geometry parameters for the present melt domain: crucible radius **0.30 m**, crystal radius **0.18 m**, and melt depth **0.15 m**. The full cylindrical melt-domain volume is approximately **0.0424115 m³**.

### Mesh and boundary handling

- `build_logical_mesh(pos)` reconstructs a structured view without changing the source arrays; use `mesh.reshape_field(values)` for plotting.
- `build_connectivity(mesh)` supplies quadrilateral cells in original node IDs.
- `identify_boundaries(pos)` returns boundary masks as a **dictionary**, including `boundaries["interior"]`.
- `compute_mesh_quadrature(pos, cells)` supplies nodal axisymmetric integration weights.
- Supervised targets retain the original CFD values, including averaged solver values at boundary junctions. Physics-based boundary-condition targets are handled separately.

## Installation

Work from the repository root with an activated Python environment. Install the package and development tools according to `pyproject.toml`:

```bash
python3 -m pip install -e .
python3 -m pip install pytest matplotlib pyvista torch
```

The listed packages cover the documented tests and optional visualization / batching functionality; reconcile them with the project's declared dependencies before submitting the PR. Interactive PyVista notebook rendering may additionally require `pyvista[jupyter]` and `ipywidgets`.

## Reproducible training-data preparation

### 1. Split complete simulations

Split **cases**, not individual mesh nodes. A proposed development split assigns 90% of the 254 DOE cases to training (**228 cases**) and 10% to validation (**26 cases**). The 38 external holdout cases must remain separate.

```python
from czmeltbench.data.splits import make_case_split, save_case_split

# Supply the actual accepted DOE IDs from the project's case index.
accepted_doe_ids = [...]  # e.g. loaded from accepted-case metadata

split = make_case_split(accepted_doe_ids, seed=42)
save_case_split(split, "experiments/splits/doe_seed42_90_10.json")
```

The `90/10` split is a **proposed protocol**, not an established official split. Verify accepted-case membership and operating-parameter coverage before publishing benchmark results.

### 2. Fit normalization using training cases only

```python
from czmeltbench.data.normalization import CZNormalizer

normalizer = CZNormalizer.fit(reader, split.train_ids)
normalizer.save("experiments/normalization/doe_seed42_scaler.json")
```

Operating parameters and each of the five CFD target fields are standardized independently. For fields, each case contributes equally to the fitted statistics, even if mesh sizes differ. Coordinates, boundary masks, and volume weights remain in physical units at this stage.

### 3. Prepare native-mesh samples

```python
from czmeltbench.data.dataset import CZCaseDataset

train_dataset = CZCaseDataset(reader, split.train_ids, normalizer)
val_dataset = CZCaseDataset(reader, split.val_ids, normalizer)

sample = train_dataset[0]
print(sample.case_id, sample.x.shape, sample.edge_index.shape)
```

A sample contains `pos`, physical `mu`, normalized `mu_scaled`, model features `x = [r, z, mu_scaled]`, normalized targets `y`, original `y_physical`, quadrilateral `cells`, directed `edge_index`, axisymmetric `volume_weights`, and `interior_mask`. All nodal arrays retain the original CFD row order.

### 4. Batch for PyTorch (pending validation)

```python
from torch.utils.data import DataLoader
from czmeltbench.data.collate import collate_cz_samples

train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_cz_samples,
)

batch = next(iter(train_loader))
print(batch.x.shape, batch.edge_index.shape, batch.node_ptr)
```

The collator concatenates variable-size cases and offsets graph node IDs so that there are no edges between distinct simulations. Its test suite still needs a confirmed passing run before release.

## Evaluation and visualization

Predictions must be restored to **physical units** before comparison with the CFD references:

```python
y_pred_physical = normalizer.inverse_fields(y_pred_scaled)
```

The benchmark implements per-field MAE, RMSE, and relative L2 errors, with optional volume-weighted metrics and interior-only evaluation. Matplotlib supports native-mesh field plots, case comparisons, and prediction/reference/error panels. PyVista supports native mesh inspection, while `.vtu` export makes fields available in ParaView.

The physical-coordinate alignment check is important: predictions from a shuffled node sequence are rejected rather than silently plotted or scored against the wrong nodes.

## Running tests

From the repository root:

```bash
python3 -m pytest tests/ -v
```

To run only the recently added training-data tests:

```bash
python3 -m pytest \
    tests/test_splits.py \
    tests/test_normalization.py \
    tests/test_dataset.py -v
```

To validate the pending batching module:

```bash
python3 -m pytest tests/test_collate.py -v
```

**Before opening a pull request:** run the complete test suite, review `git diff --check`, and ensure raw CFD archives, generated `.vtu` files, local environments, and model checkpoints are not unintentionally included.

## Roadmap

1. **Validate PyTorch batching:** test variable-size cases, graph-index offsets, case slicing, and quadrature preservation.
2. **Implement a supervised GNN baseline:** training loop, validation, checkpointing, and physical-unit evaluation.
3. **Add model-specific adapters:** Transolver, DeepONet, and PINN sampling/residual interfaces.
4. **Define benchmark protocols:** field-aware losses, optional axisymmetric volume weighting, random-seed control, and immutable train/validation/holdout manifests.
5. **Publish reproducible results:** model configurations, per-case predictions, aggregate metrics, and ParaView-compatible outputs.

## Contributing

Development takes place in a feature branch on a fork of [bertwinshine/CZ-Dataset-Doe](https://github.com/bertwinshine/CZ-Dataset-Doe). Open a pull request against the upstream repository with a summary of changes, relevant test results, and any limitations. Follow upstream contribution guidelines where available.

## Status note

This README records the **current development milestone**, not a claim that model-training benchmarks or full integration testing are complete. Adjust the module tree and test statuses to match the final committed branch before merging.
