"""Tests de las métricas por lesión (T21) con casos construidos a mano."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lymphoma.evaluation.lesion import (
    ANY_INTERSECTION,
    LesionMetrics,
    lesion_metrics,
    size_bin,
    summarize_lesion_metrics,
)

VOXEL_ML = 0.027  # 3 mm isotrópico


def _bars(*bars: tuple[int, int], row: int = 0) -> np.ndarray:
    """Volumen con barras de un vóxel de grosor: ``(inicio, fin)`` en el eje z."""
    mask = np.zeros((6, 6, 60), dtype=np.uint8)
    for start, stop in bars:
        mask[row, 0, start:stop] = 1
    return mask


def test_perfect_prediction():
    mask = _bars((0, 5), (10, 12))
    result = lesion_metrics(mask, mask, VOXEL_ML)
    assert result.detected == (True, True)
    assert result.false_positive == (False, False)
    assert result.reference_volumes_ml == pytest.approx((5 * VOXEL_ML, 2 * VOXEL_ML))


def test_counts_detected_missed_and_false_positive():
    result = lesion_metrics(_bars((0, 5), (10, 15)), _bars((1, 6), (30, 33), (40, 41)), VOXEL_ML)
    assert result.detected == (True, False)
    assert result.false_positive == (False, True, True)
    assert (result.n_reference, result.n_detected) == (2, 1)
    assert (result.n_prediction, result.n_false_positive) == (3, 2)


@pytest.mark.parametrize(("stop", "detected"), [(10, False), (9, True)])
def test_iou_must_exceed_threshold(stop: int, detected: bool):
    # Lesión de 1 vóxel dentro de una predicción de 10 (IoU = 0,10) o de 9 (0,11)
    result = lesion_metrics(_bars((0, 1)), _bars((0, stop)), VOXEL_ML)
    assert result.detected == (detected,)
    assert result.false_positive == (not detected,)


def test_any_intersection_variant_only_needs_one_voxel():
    reference, prediction = _bars((0, 20)), _bars((19, 39))  # IoU = 1/39
    strict = lesion_metrics(reference, prediction, VOXEL_ML)
    assert (strict.detected, strict.false_positive) == ((False,), (True,))
    loose = lesion_metrics(reference, prediction, VOXEL_ML, ANY_INTERSECTION)
    assert (loose.detected, loose.false_positive) == ((True,), (False,))
    # Al lado, pero sin solaparse, no cuenta en ninguna variante
    adjacent = lesion_metrics(reference, _bars((20, 25)), VOXEL_ML, ANY_INTERSECTION)
    assert (adjacent.detected, adjacent.false_positive) == ((False,), (True,))


def test_fragmented_prediction_counts_once_and_fragments_are_not_fp():
    # Cada fragmento tiene IoU 2/24; los tres juntos, 6/24
    result = lesion_metrics(_bars((0, 24)), _bars((0, 2), (10, 12), (20, 22)), VOXEL_ML)
    assert result.detected == (True,)
    assert result.false_positive == (False, False, False)


def test_second_component_does_not_spoil_a_good_match():
    # La primera componente acierta (IoU 4/6); otra enorme apenas roza la lesión
    reference = _bars((0, 6))
    prediction = _bars((0, 4))
    prediction[0, 0, 5] = 1
    prediction[1:, 1:, 6:] = 1  # unida por un vértice al vóxel anterior
    result = lesion_metrics(reference, prediction, VOXEL_ML)
    assert result.n_prediction == 2
    assert result.detected == (True,)


def test_fused_prediction_detects_lesions_of_similar_size():
    result = lesion_metrics(_bars((0, 10), (12, 22)), _bars((0, 22)), VOXEL_ML)
    assert result.detected == (True, True)
    assert result.false_positive == (False,)


def test_fused_prediction_misses_a_lesion_that_is_too_small():
    reference, prediction = _bars((0, 20), (22, 23)), _bars((0, 23))
    strict = lesion_metrics(reference, prediction, VOXEL_ML)
    assert strict.detected == (True, False)  # la pequeña tiene IoU 1/23
    assert strict.false_positive == (False,)
    assert lesion_metrics(reference, prediction, VOXEL_ML, ANY_INTERSECTION).n_detected == 2


def test_components_are_26_connected():
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[0, 0, 0] = mask[1, 1, 1] = 1  # solo se tocan por un vértice
    assert lesion_metrics(mask, mask, VOXEL_ML).n_reference == 1


def test_empty_masks():
    empty, lesion = _bars(), _bars((0, 5))
    nothing = lesion_metrics(empty, empty, VOXEL_ML)
    assert (nothing.n_reference, nothing.n_prediction) == (0, 0)
    assert lesion_metrics(lesion, empty, VOXEL_ML).detected == (False,)
    assert lesion_metrics(empty, lesion, VOXEL_ML).false_positive == (True,)


@pytest.mark.parametrize(
    ("volume", "expected"),
    [(0.999, "<1"), (1.0, "1-10"), (125 * 0.00799999999999, "1-10"), (10.0, "1-10"), (10.01, ">10")],
)
def test_size_bins(volume: float, expected: str):
    assert size_bin(volume) == expected


def test_rejects_invalid_input():
    mask = _bars((0, 2))
    with pytest.raises(ValueError, match="solo 0 y 1"):
        lesion_metrics(mask, mask * 0.7, VOXEL_ML)
    with pytest.raises(ValueError, match="Formas distintas"):
        lesion_metrics(mask, mask[:, :, :-1], VOXEL_ML)
    with pytest.raises(ValueError, match="voxel_ml"):
        lesion_metrics(mask, mask, 0.0)
    with pytest.raises(ValueError, match="iou_threshold"):
        lesion_metrics(mask, mask, VOXEL_ML, 1.0)


def test_summary_pools_lesions_and_averages_fp_by_patient():
    cases = [
        LesionMetrics((0.5, 5.0, 20.0), (False, True, True), (5.0, 20.0, 0.3), (False, False, True)),
        LesionMetrics((0.8,), (True,), (0.8, 0.2, 12.0), (False, True, True)),
        LesionMetrics((), (), (), ()),  # un paciente sin FP también cuenta en el promedio
    ]
    summary = summarize_lesion_metrics(cases)
    assert summary["all"]["n_lesions"] == 4 and summary["all"]["n_detected"] == 3
    assert summary["all"]["sensitivity"] == 0.75
    assert summary["all"]["fp_per_patient"] == 1.0
    assert [summary[name]["sensitivity"] for name in ("<1", "1-10", ">10")] == [0.5, 1.0, 1.0]
    assert [summary[name]["n_false_positives"] for name in ("<1", "1-10", ">10")] == [2, 0, 1]


def test_summary_without_lesions_is_nan():
    summary = summarize_lesion_metrics([LesionMetrics((), (), (0.5,), (True,))])
    assert math.isnan(summary["all"]["sensitivity"])
    assert summary["<1"]["fp_per_patient"] == 1.0
