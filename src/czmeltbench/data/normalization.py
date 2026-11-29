"""
File Description: leakage-free normalization
Author: Rohit Raj
Email: rajrohit403@gmail.com
Date: 2026-11-28
Version: 1.0

Normalizationn of CZMeltBench operating parameters and CFD

Statistics are filled using explicitly supplied training case IDs only.

Each training case contributes equally to target statistics, regardless of its 
number of nodes. ALl transforms preserve the original row order.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Protocol, Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray

from czmeltbench.constants import FIELD_COLUMNS, PARAMETER_COLUMNS

FloatArray: TypeAlias = NDArray[np.float64]



class NormalizationReader(Protocol):
    """Minimal reader interface required for fittinng.
    """

    def load_arrays(self,
                    case_id: str,
                    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return coordinates, operating parameters adn CFD fields
        """
        ...



def _validate_matrix(values: FloatArray,
                     width: int,
                     name: str,
                     ) -> tuple[FloatArray, bool]:
    """Validate a single vector or a batch of vectors.
    """

    array: FloatArray = np.asarray(values, dtype=np.float64)

    was_vector: bool = array.ndim == 1

    if was_vector:
        if array.shape != (width,):
            raise ValueError(f"{name} must have shape ({width},).")
        matrix: FloatArray = array.reshape(1, width)
    else:
        if array.ndim != 2 or array.shape[1] != width or array.shape[0] == 0:
            raise ValueError(
                f"{name} must have non-empty shape (N, {width})."
            )

        matrix = array

    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains nonfinite values.")

    return matrix, was_vector



@dataclass(frozen=True)
class ScalingStatistics:
    """Per-feature stanndarization statistics.

    A constant feature has standard deviationn zero and uses scale 1
    so that its transformed training values are zero.
    """
    mean: FloatArray
    std: FloatArray
    scale: FloatArray

    def __post_init__(self) -> None:
        """Validate the stored scaling vectors.
        """
        mean = np.asarray(self.mean, dtype=np.float64)
        std = np.asarray(self.std, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)

        if mean.ndim != 1 or mean.size == 0:
            raise ValueError("mean must be a non-empty vector.")

        if std.shape != mean.shape or scale.shape != mean.shape:
            raise ValueError("Scaling vectors must have matching shapes.")

        if not (
            np.isfinite(mean).all() and
            np.isfinite(std).all() and 
            np.isfinite(scale).all()
        ):
            raise ValueError("Scaling statistics must be finnninte.")

        if np.any(std < 0.0) or np.any(scale <= 0.0):
            raise ValueError("Standard deviations and scales are invalid.")

        expected_scale = np.where(std > 0.0, std, 1.0)

        if not np.array_equal(scale, expected_scale):
            raise ValueError("scale must equal std, with zeros replaced by 1.")

        # Own the arrays and prevent accidental in-place channges.
        for name, array in (
            ("mean", mean),
            ("std", std),
            ("scale", scale),
        ):
            owned = np.array(array, dtype=np.float64, copy=True)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)



@dataclass(frozen=True)
class CZNormalizer:
    """Training-only scaler for CZ operating parameters and CFD fields.

    Attributes
    ----------
    Parameter_stats : ScalingStatistics
        Statistics for [crystal_rpm, crucible_rpm, t_hot].

    field_stats : ScalingStatistics
        Statistics for [u_r, u_z, u_swirl, p, T].

    train_case_ids : tuple[str, ...]
        Exact training case identifiers used t ofit the statistics.

    Notes
    -----
    Evaluation metrics and visualization should use inverse-transformed 
    predictrions in physical units.

    PINN residuals and analytical boundary conditions must also use a 
    consistent physical-unit transformations.
    """

    parameter_stats: ScalingStatistics
    field_stats: ScalingStatistics
    train_case_ids: tuple[str, ...]


    def __post_init__(self) -> None:
        """Validate scalar shapes and training provenance.
        """
        if self.parameter_stats.mean.shape != (len(PARAMETER_COLUMNS),):
            raise ValueError("Parameter statistics must have three entries.")

        if self.field_stats.mean.shape != (len(FIELD_COLUMNS),):
            raise ValueError("Field statistics must have five entries.")

        ids = self.train_case_ids

        if not ids or any(
            not isinstance(case_id, str) or not case_id.strip()
            for case_id in ids
        ):
            raise ValueError("Training case IDs must be non-empty strings.")

        if len(ids) != len(set(ids)):
            raise ValueError("Training case IDs must be unique.")


    @classmethod
    def fit(cls,
            reader: NormalizationReader,
            train_case_ids: Sequence[str],
            ) -> CZNormalizer:
        """Fit scalars from training simulations only.

        Each operating parameter contributes once per case. Each target 
        field contributes equally per case, regardless of node count or
        mesh resolution.
        """
        ids: tuple[str, ...] = tuple(train_case_ids)

        if not ids or any(
            not isinstance(case_id, str) or not case_id.strip()
            for case_id in ids
        ):
            raise ValueError("Training case IDs must be non-empty strings.")

        if len(ids) != len(set(ids)):
            raise ValueError("Training case IDs must be unique.")

        # Sort for deterministic accumulation independent of input order.
        ids = tuple(sorted(ids))

        parameter_rows: list[FloatArray] = []
        case_means : list[FloatArray] = []
        case_variances: list[FloatArray] =[]

        for case_id in ids:
            pos, mu, y = reader.load_arrays(case_id)

            parameters, _ = _validate_matrix(
                mu, len(PARAMETER_COLUMNS), "mu",
            )

            fields, _ = _validate_matrix(
                y, len(FIELD_COLUMNS), "y",
            )

            coordinates: FloatArray = np.asarray(pos, dtype=np.float64)

            if (
                coordinates.shape != (len(fields), 2)
                or not np.isfinite(coordinates).all()
            ):
                raise ValueError(
                    f"Invalid coordinates or node counnt for {case_id}."
                )

            if parameters.shape[0] != 1:
                raise ValueError(
                    f"Expected one parameter vector for {case_id}."
                )

            parameter_rows.append(parameters[0].copy())
            case_means.append(np.mean(fields, axis=0))
            case_variances.append(np.var(fields, axis=0, ddof=0))

        parameter_matrix: FloatArray = np.stack(parameter_rows)

        parameter_mean: FloatArray = np.mean(parameter_matrix, axis=0)
        parameter_std: FloatArray = np.std(parameter_matrix, axis=0, ddof=0)

        means: FloatArray = np.stack(case_means)
        variances: FloatArray = np.stack(case_variances)

        field_mean: FloatArray = np.mean(means, axis=0)

        # law of total variace, with equal weight per case
        field_variance: FloatArray = np.mean(
            variances + (means - field_mean) ** 2,
            axis=0,
        )

        field_std: FloatArray = np.sqrt(np.maximum(field_variance, 0.0))

        return cls(
            parameter_stats=ScalingStatistics(
                mean=parameter_mean,
                std=parameter_std,
                scale=np.where(parameter_std > 0.0, parameter_std, 1.0),
            ),
            field_stats=ScalingStatistics(
                mean=field_mean,
                std=field_std,
                scale=np.where(field_std > 0.0, field_std, 1.0),
            ),
            train_case_ids=ids,
        )



    def transform_parameters(self, 
                             mu: FloatArray,
                             ) -> FloatArray:
        """Normalize one parameter vector or a batch of vectors.
        """
        matrix, was_vector = _validate_matrix(
            mu, len(PARAMETER_COLUMNS), "mu",
        )

        result: FloatArray = (
            matrix - self.parameter_stats.mean
        ) / self.parameter_stats.scale

        return result[0].copy() if was_vector else result


    def inverse_parameters(self,
                           mu_scaled: FloatArray,
                           ) -> FloatArray:
        """Restore operating parameters to original physical units.
        """
        matrix, was_vector = _validate_matrix(
            mu_scaled, len(PARAMETER_COLUMNS), "mu_scaled",
        )

        result: FloatArray = (
            matrix * self.parameter_stats.scale + self.parameter_stats.mean
        )

        return result[0].copy() if was_vector else result


    def transform_fields(self,
                         y: FloatArray,
                         ) -> FloatArray:
        """Normalize nodal CFD fields, preserving row order.
        """
        matrix, was_vector = _validate_matrix(
            y, len(FIELD_COLUMNS), "y",
        )

        result: FloatArray = (
            (matrix - self.field_stats.mean) / self.field_stats.scale
        )

        return result[0].copy() if was_vector else result


    def inverse_fields(self,
                       y_scaled: FloatArray,
                       ) -> FloatArray:
        """Restore nodal predictions to physical CFD units.
        """
        matrix, was_vector = _validate_matrix(
            y_scaled, len(FIELD_COLUMNS), "y_scaled",
        )

        result: FloatArray = (
            matrix * self.field_stats.scale + self.field_stats.mean
        )

        return result[0].copy() if was_vector else result


    def save(self,
             output_path: str | Path,
             ) -> Path:
        """Save fitted statistics and training provenance to JSON.
        """
        destination: Path = Path(output_path)

        if destination.suffix.lower() != ".json":
            raise ValueError("Normalizer filename must end in .json.")

        payload: dict[str, object] = {
            "schema_version": 1,
            "aggregation": "equal_case_unweighted_nodes",
            "parameter_columns": list(PARAMETER_COLUMNS),
            "field_columns": list(FIELD_COLUMNS),
            "train_case_ids": list(self.train_case_ids),
            "parameter_mean": self.parameter_stats.mean.tolist(),
            "parameter_std": self.parameter_stats.std.tolist(),
            "field_mean": self.field_stats.mean.tolist(),
            "field_std": self.field_stats.std.tolist(),
        }

        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, allow_nan=False)
            file.write("\n")


        return destination


    @classmethod
    def load(cls,
             input_file: str | Path,
             ) -> CZNormalizer:
        """Restore a scalar from a validate JSON manifest.
        """
        source: Path = Path(input_file)

        with source.open("r", encoding="utf-8") as file:
            payload: object = json.load(file)

        if not isinstance(payload, dict):
            raise ValueError("Normalizer manifest must be a JSON object.")

        if payload.get("schema_version") != 1:
            raise ValueError("Unsupportedd normalizer schema version.")

        if payload.get("aggregation") != "equal_case_unweighted_nodes":
            raise ValueError("Unsupported statistics aggregation method.")

        if payload.get("parameter_columns") != list(PARAMETER_COLUMNS):
            raise ValueError("Parameter column order does not match.")

        if payload.get("field_columns") != list(FIELD_COLUMNS):
            raise ValueError("CFD field column order does not match.")

        ids = payload.get("train_case_ids")

        if not isinstance(ids, list):
            raise ValueError("train_case_ids must be a JSON list.")

        def restore_stats(prefix: str) -> ScalingStatistics:
            """Restore and validate one set of statistics.
            """
            mean = np.asarray(
                payload[f"{prefix}_mean"], dtype=np.float64,
            )

            std = np.asarray(
                payload[f"{prefix}_std"], dtype=np.float64,
            )

            return ScalingStatistics(
                mean=mean,
                std=std,
                scale=np.where(std > 0.0, std, 1.0),
            )


        return cls(
            parameter_stats=restore_stats("parameter"),
            field_stats=restore_stats("field"),
            train_case_ids=tuple(ids),
        )