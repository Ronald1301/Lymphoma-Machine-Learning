"""Métricas de detección por lesión (T21).

La regla de emparejamiento, incluidas las lesiones fusionadas y fragmentadas,
está en ``docs/metodologia/metricas_lesion.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)
SIZE_BINS = ("<1", "1-10", ">10")  # mL; nombres fijados en el contrato
DETECTION_IOU = 0.10  # criterio fijado en el contrato; no se ajusta con los resultados
ANY_INTERSECTION = 0.0  # variante para el análisis de sensibilidad: basta un vóxel en común


@dataclass(frozen=True)
class LesionMetrics:
    """Detección en un estudio. La posición ``i`` corresponde a la lesión ``i + 1``."""

    reference_volumes_ml: tuple[float, ...]
    detected: tuple[bool, ...]
    prediction_volumes_ml: tuple[float, ...]
    false_positive: tuple[bool, ...]

    @property
    def n_reference(self) -> int:
        return len(self.detected)

    @property
    def n_prediction(self) -> int:
        return len(self.false_positive)

    @property
    def n_detected(self) -> int:
        return sum(self.detected)

    @property
    def n_false_positive(self) -> int:
        return sum(self.false_positive)


def size_bin(volume_ml: float) -> str:
    """Grupo de tamaño: ``<1``, ``1-10`` (ambos incluidos) o ``>10`` mL."""
    volume = round(volume_ml, 6)  # evita que 125 x 0,008 mL caiga en "<1"
    if volume < 1:
        return SIZE_BINS[0]
    return SIZE_BINS[1] if volume <= 10 else SIZE_BINS[2]


def _as_binary(mask: ArrayLike, name: str) -> NDArray[np.bool_]:
    """Exige un volumen 3D con solo 0 y 1 (p. ej., rechaza probabilidades)."""
    values = np.asarray(mask)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(f"{name}: se esperaba un volumen 3D no vacío, no {values.shape}")
    binary = values == 1
    if not np.all(binary | (values == 0)):
        raise ValueError(f"{name}: la máscara debe contener solo 0 y 1")
    return binary


def _component_sizes(labels: NDArray[np.integer], count: int) -> NDArray[np.int64]:
    """Vóxeles de cada etiqueta, con el fondo en la posición 0."""
    return np.bincount(labels.ravel(), minlength=count + 1)


def lesion_metrics(
    reference: ArrayLike,
    prediction: ArrayLike,
    voxel_ml: float,
    iou_threshold: float = DETECTION_IOU,
) -> LesionMetrics:
    """Empareja lesiones de referencia con componentes predichas.

    Una lesión se detecta si se solapa con la predicción y su IoU supera
    ``iou_threshold``, ya sea con una componente o con la unión de todas las que
    la tocan (predicción fragmentada). Una componente predicha es un falso
    positivo si no toca ninguna lesión detectada. Con ``ANY_INTERSECTION`` basta
    un vóxel en común.
    """
    if not np.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError("voxel_ml debe ser finito y positivo")
    if not 0 <= iou_threshold < 1:
        raise ValueError("iou_threshold debe estar en [0, 1)")
    ref = _as_binary(reference, "referencia")
    pred = _as_binary(prediction, "predicción")
    if ref.shape != pred.shape:
        raise ValueError(f"Formas distintas: referencia {ref.shape}, predicción {pred.shape}")

    ref_labels, n_ref = ndimage.label(ref, structure=CONNECTIVITY_26)
    pred_labels, n_pred = ndimage.label(pred, structure=CONNECTIVITY_26)
    ref_sizes = _component_sizes(ref_labels, n_ref)
    pred_sizes = _component_sizes(pred_labels, n_pred)

    # Una fila por pareja (lesión, componente) que comparte algún vóxel.
    both = ref & pred
    pairs, shared = np.unique(
        np.column_stack((ref_labels[both], pred_labels[both])), axis=0, return_counts=True
    )
    ref_ids, pred_ids = pairs[:, 0], pairs[:, 1]

    best_iou = np.zeros(n_ref + 1)
    pair_iou = shared / (ref_sizes[ref_ids] + pred_sizes[pred_ids] - shared)
    np.maximum.at(best_iou, ref_ids, pair_iou)

    joint_shared = np.bincount(ref_ids, weights=shared, minlength=n_ref + 1)
    joint_size = np.bincount(ref_ids, weights=pred_sizes[pred_ids], minlength=n_ref + 1)
    ref_sizes_or_one = np.maximum(ref_sizes, 1)  # el fondo no se usa; evita dividir por 0
    joint_iou = joint_shared / (ref_sizes_or_one + joint_size - joint_shared)

    detected = np.maximum(best_iou, joint_iou) > iou_threshold
    false_positive = np.ones(n_pred + 1, dtype=bool)
    false_positive[pred_ids[detected[ref_ids]]] = False

    return LesionMetrics(
        reference_volumes_ml=tuple((ref_sizes[1:] * voxel_ml).tolist()),
        detected=tuple(detected[1:].tolist()),
        prediction_volumes_ml=tuple((pred_sizes[1:] * voxel_ml).tolist()),
        false_positive=tuple(false_positive[1:].tolist()),
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def summarize_lesion_metrics(cases: Sequence[LesionMetrics]) -> dict[str, dict[str, float]]:
    """Sensibilidad por lesión y FP por paciente, en total y por tamaño.

    ``cases`` lleva un elemento por paciente. La sensibilidad agrupa las lesiones
    de todos los pacientes; sus intervalos de confianza deben remuestrear
    pacientes, no lesiones (T33). El tamaño de un FP es el de la componente
    predicha.
    """
    lesions = [
        (size_bin(volume), found)
        for case in cases
        for volume, found in zip(case.reference_volumes_ml, case.detected, strict=True)
    ]
    false_positives = [
        size_bin(volume)
        for case in cases
        for volume, is_fp in zip(case.prediction_volumes_ml, case.false_positive, strict=True)
        if is_fp
    ]
    summary = {}
    for name in ("all", *SIZE_BINS):
        found = [hit for group, hit in lesions if name in ("all", group)]
        n_fp = sum(name in ("all", group) for group in false_positives)
        summary[name] = {
            "n_lesions": len(found),
            "n_detected": sum(found),
            "sensitivity": _ratio(sum(found), len(found)),
            "n_false_positives": n_fp,
            "fp_per_patient": _ratio(n_fp, len(cases)),
        }
    return summary
