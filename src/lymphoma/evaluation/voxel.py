"""Métricas de vóxel por estudio: Dice, FPV y FNV en mL (T20).

Definiciones en ``docs/metodologia/metricas_voxel.md``; columnas en
``docs/contratos.md`` §5.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)
SUMMARY_COLUMNS = ("patient_id", "has_lesions", "dice", "fpv_ml", "fnv_ml")


@dataclass(frozen=True)
class VoxelMetrics:
    """Métricas de un estudio. ``dice`` es NaN si la referencia no tiene lesiones."""

    has_lesions: bool
    dice: float
    fpv_ml: float
    fnv_ml: float


def voxel_volume_ml(affine: ArrayLike) -> float:
    """Volumen físico de un vóxel en mL a partir de la matriz afín (mm)."""
    volume = abs(float(np.linalg.det(np.asarray(affine, dtype=float)[:3, :3]))) / 1000.0
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("La matriz afín no define un volumen de vóxel válido")
    return volume


def _as_binary(mask: ArrayLike, name: str) -> NDArray[np.bool_]:
    """Exige un volumen 3D con solo 0 y 1 (p. ej., rechaza probabilidades)."""
    values = np.asarray(mask)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(f"{name}: se esperaba un volumen 3D no vacío, no {values.shape}")
    binary = values == 1
    if not np.all(binary | (values == 0)):
        raise ValueError(f"{name}: la máscara debe contener solo 0 y 1")
    return binary


def _untouched_voxels(mask: NDArray[np.bool_], other: NDArray[np.bool_]) -> int:
    """Vóxeles de las componentes de ``mask`` que no comparten ninguno con ``other``."""
    labels, n_components = ndimage.label(mask, structure=CONNECTIVITY_26)
    sizes = np.bincount(labels.ravel(), minlength=n_components + 1)
    sizes[0] = 0  # fondo
    sizes[np.unique(labels[other])] = 0
    return int(sizes.sum())


def voxel_metrics(reference: ArrayLike, prediction: ArrayLike, voxel_ml: float) -> VoxelMetrics:
    """Calcula Dice, FPV y FNV de dos máscaras binarias en la misma rejilla."""
    if not np.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError("voxel_ml debe ser finito y positivo")
    ref = _as_binary(reference, "referencia")
    pred = _as_binary(prediction, "predicción")
    if ref.shape != pred.shape:
        raise ValueError(f"Formas distintas: referencia {ref.shape}, predicción {pred.shape}")

    has_lesions = bool(ref.any())
    dice = float("nan")
    if has_lesions:
        dice = 2.0 * np.count_nonzero(ref & pred) / (np.count_nonzero(ref) + np.count_nonzero(pred))
    return VoxelMetrics(
        has_lesions=has_lesions,
        dice=float(dice),
        fpv_ml=_untouched_voxels(pred, ref) * voxel_ml,
        fnv_ml=_untouched_voxels(ref, pred) * voxel_ml,
    )


def voxel_metrics_from_files(reference_path: Path, prediction_path: Path) -> VoxelMetrics:
    """Evalúa dos NIfTI tras comprobar que comparten la misma rejilla."""
    reference = nib.load(str(reference_path))
    prediction = nib.load(str(prediction_path))
    if reference.shape != prediction.shape or not np.allclose(
        reference.affine, prediction.affine, rtol=1e-5, atol=1e-3
    ):
        raise ValueError(f"{prediction_path} no está en la rejilla de {reference_path}")
    return voxel_metrics(
        np.asanyarray(reference.dataobj),
        np.asanyarray(prediction.dataobj),
        voxel_volume_ml(reference.affine),
    )


def _median_iqr(values: pd.Series, name: str) -> dict[str, float]:
    """Mediana y cuartiles; NaN si no hay valores."""
    quartiles = values.astype(float).quantile([0.5, 0.25, 0.75])
    return dict(zip((f"{name}_median", f"{name}_q1", f"{name}_q3"), quartiles.tolist()))


def summarize_voxel_metrics(metrics: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Resume los pacientes con lesiones y, aparte, los negativos.

    ``metrics`` lleva una fila por paciente con ``SUMMARY_COLUMNS``. En los
    negativos, toda predicción es un falso positivo: se informa la proporción de
    pacientes con alguno y el FPV por paciente.
    """
    missing = set(SUMMARY_COLUMNS) - set(metrics.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {', '.join(sorted(missing))}")
    if metrics["patient_id"].duplicated().any():
        raise ValueError("Se esperaba una sola fila por paciente")

    has_lesions = metrics["has_lesions"].astype(bool)
    positive, negative = metrics[has_lesions], metrics[~has_lesions]
    return {
        "positive": {
            "n_patients": len(positive),
            **_median_iqr(positive["dice"], "dice"),
            **_median_iqr(positive["fpv_ml"], "fpv_ml"),
            **_median_iqr(positive["fnv_ml"], "fnv_ml"),
        },
        "negative": {
            "n_patients": len(negative),
            "any_fp_rate": float((negative["fpv_ml"] > 0).mean()),
            "fpv_ml_mean": float(negative["fpv_ml"].mean()),
            **_median_iqr(negative["fpv_ml"], "fpv_ml"),
        },
    }
