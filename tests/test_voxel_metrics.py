"""Tests de las métricas de vóxel (T20) con casos construidos a mano."""

from __future__ import annotations

import math
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lymphoma.evaluation.voxel import (
    summarize_voxel_metrics,
    voxel_metrics,
    voxel_metrics_from_files,
    voxel_volume_ml,
)

VOXEL_ML = 0.027  # 3 mm isotrópico
AFFINE_3MM = np.diag([3.0, 3.0, 3.0, 1.0])


def _mask(*boxes: tuple[slice, slice, slice]) -> np.ndarray:
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    for box in boxes:
        mask[box] = 1
    return mask


def _cube(start: int, size: int) -> tuple[slice, slice, slice]:
    return (slice(start, start + size),) * 3


def test_perfect_prediction():
    mask = _mask(_cube(2, 3), _cube(10, 2))
    result = voxel_metrics(mask, mask, VOXEL_ML)
    assert (result.dice, result.fpv_ml, result.fnv_ml) == (1.0, 0.0, 0.0)


def test_partial_overlap_changes_dice_but_not_fpv_or_fnv():
    # 8 vóxeles cada una y 4 en común: Dice = 2*4 / (8+8)
    reference = _mask((slice(0, 2), slice(0, 2), slice(0, 2)))
    prediction = _mask((slice(1, 3), slice(0, 2), slice(0, 2)))
    result = voxel_metrics(reference, prediction, VOXEL_ML)
    assert result.dice == pytest.approx(0.5)
    assert result.fpv_ml == result.fnv_ml == 0.0


def test_detected_missed_and_false_lesions():
    # 27 vóxeles detectados, 8 omitidos y 64 falsos
    reference = _mask(_cube(0, 3), _cube(6, 2))
    prediction = _mask(_cube(0, 3), _cube(12, 4))
    result = voxel_metrics(reference, prediction, VOXEL_ML)
    assert result.dice == pytest.approx(2 * 27 / (35 + 91))
    assert result.fpv_ml == pytest.approx(64 * VOXEL_ML)
    assert result.fnv_ml == pytest.approx(8 * VOXEL_ML)


def test_one_shared_voxel_counts_as_touching():
    reference = _mask(_cube(0, 3))
    prediction = _mask(_cube(2, 3))  # solo comparten (2, 2, 2)
    result = voxel_metrics(reference, prediction, VOXEL_ML)
    assert result.dice == pytest.approx(2 / 54)
    assert result.fpv_ml == result.fnv_ml == 0.0


def test_adjacent_without_overlap_is_fp_and_fn():
    result = voxel_metrics(_mask(_cube(0, 2)), _mask(_cube(2, 2)), VOXEL_ML)
    assert result.dice == 0.0
    assert result.fpv_ml == result.fnv_ml == pytest.approx(8 * VOXEL_ML)


def test_components_are_26_connected():
    # Los dos cubos solo se tocan por un vértice: forman una única componente,
    # así que basta con que la predicción toque uno para que no haya FNV.
    reference = _mask(_cube(0, 2), _cube(2, 2))
    assert voxel_metrics(reference, _mask(_cube(0, 2)), VOXEL_ML).fnv_ml == 0.0


def test_empty_prediction_misses_everything():
    result = voxel_metrics(_mask(_cube(0, 3)), _mask(), VOXEL_ML)
    assert (result.dice, result.fpv_ml) == (0.0, 0.0)
    assert result.fnv_ml == pytest.approx(27 * VOXEL_ML)


@pytest.mark.parametrize(("prediction", "fpv_voxels"), [(_mask(), 0), (_mask(_cube(5, 2)), 8)])
def test_negative_reference_has_no_dice(prediction: np.ndarray, fpv_voxels: int):
    result = voxel_metrics(_mask(), prediction, VOXEL_ML)
    assert not result.has_lesions and math.isnan(result.dice)
    assert result.fpv_ml == pytest.approx(fpv_voxels * VOXEL_ML)
    assert result.fnv_ml == 0.0


def test_voxel_volume_uses_physical_spacing():
    assert voxel_volume_ml(AFFINE_3MM) == pytest.approx(0.027)
    # Anisotrópica, rotada 90° y con un eje invertido: 2 x 2 x 5 mm = 20 mm³
    rotated = np.array([[0, -2, 0, 9], [2, 0, 0, 9], [0, 0, -5, 9], [0, 0, 0, 1.0]])
    assert voxel_volume_ml(rotated) == pytest.approx(0.020)
    with pytest.raises(ValueError, match="afín"):
        voxel_volume_ml(np.zeros((4, 4)))


@pytest.mark.parametrize("bad_value", [0.7, 2.0, np.nan])
def test_rejects_non_binary_masks(bad_value: float):
    prediction = _mask(_cube(0, 2)).astype(float)
    prediction[0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="solo 0 y 1"):
        voxel_metrics(_mask(_cube(0, 2)), prediction, VOXEL_ML)


def test_rejects_different_shapes_and_bad_volume():
    with pytest.raises(ValueError, match="Formas distintas"):
        voxel_metrics(_mask(), np.zeros((20, 20, 19)), VOXEL_ML)
    with pytest.raises(ValueError, match="voxel_ml"):
        voxel_metrics(_mask(), _mask(), 0.0)


def test_from_files_uses_affine_and_checks_grid(tmp_path: Path):
    def save(name: str, mask: np.ndarray, affine: np.ndarray) -> Path:
        path = tmp_path / name
        nib.save(nib.Nifti1Image(mask, affine), path)
        return path

    reference = save("mask.nii.gz", _mask(_cube(0, 3)), AFFINE_3MM)
    prediction = save("pred.nii.gz", _mask(_cube(8, 2)), AFFINE_3MM)
    result = voxel_metrics_from_files(reference, prediction)
    assert result.fpv_ml == pytest.approx(8 * 0.027)
    assert result.fnv_ml == pytest.approx(27 * 0.027)

    shifted = AFFINE_3MM.copy()
    shifted[0, 3] = 3.0
    with pytest.raises(ValueError, match="rejilla"):
        voxel_metrics_from_files(reference, save("shifted.nii.gz", _mask(), shifted))


def _table() -> pd.DataFrame:
    nan = float("nan")
    return pd.DataFrame(
        [
            ("p1", True, 0.2, 1.0, 4.0),
            ("p2", True, 0.6, 2.0, 0.0),
            ("p3", True, 0.8, 9.0, 2.0),
            ("n1", False, nan, 0.0, 0.0),
            ("n2", False, nan, 0.0, 0.0),
            ("n3", False, nan, 6.0, 0.0),
            ("n4", False, nan, 2.0, 0.0),
        ],
        columns=["patient_id", "has_lesions", "dice", "fpv_ml", "fnv_ml"],
    )


def test_summary_reports_negatives_apart():
    summary = summarize_voxel_metrics(_table())
    positive, negative = summary["positive"], summary["negative"]
    assert positive["n_patients"] == 3
    assert (positive["dice_q1"], positive["dice_median"], positive["dice_q3"]) == pytest.approx((0.4, 0.6, 0.7))
    assert positive["fpv_ml_median"] == 2.0 and positive["fnv_ml_median"] == 2.0
    assert negative["n_patients"] == 4
    assert negative["any_fp_rate"] == 0.5
    assert negative["fpv_ml_mean"] == 2.0 and negative["fpv_ml_median"] == 1.0
    assert "dice_median" not in negative


def test_summary_without_negatives_is_nan():
    summary = summarize_voxel_metrics(_table().head(3))
    assert summary["negative"]["n_patients"] == 0
    assert math.isnan(summary["negative"]["any_fp_rate"])


def test_summary_rejects_repeated_patients_and_missing_columns():
    with pytest.raises(ValueError, match="una sola fila por paciente"):
        summarize_voxel_metrics(pd.concat([_table(), _table().head(1)]))
    with pytest.raises(ValueError, match="fnv_ml"):
        summarize_voxel_metrics(_table().drop(columns="fnv_ml"))
