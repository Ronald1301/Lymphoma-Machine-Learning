"""Hand-built tests for patient-level TMTV metrics."""

import math
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

from lymphoma.evaluation.tmtv import (
    TMTVFilePair,
    _icc_a1,
    calculate_tmtv_ml,
    merge_tmtv_metrics,
    tmtv_agreement,
    tmtv_metrics_from_files,
)

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def _save_mask(path: Path, mask: np.ndarray, affine: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), str(path))


@pytest.mark.parametrize("experiment", ["baseline_petct", "baseline_petonly"])
def test_tmtv_bootstrap_settings_are_experiment_configured(experiment: str) -> None:
    config_path = CONFIGS_DIR / f"{experiment}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["seed"] == 13  # project-wide training seed
    assert config["evaluation"] == {
        "tmtv_bootstrap_replicates": 2000,
        "tmtv_bootstrap_seed": 13,
    }


def test_calculate_tmtv_from_binary_voxels() -> None:
    mask = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)
    assert calculate_tmtv_ml(mask, voxel_volume_ml=0.027) == pytest.approx(0.054)


def test_calculate_tmtv_accepts_boolean_mask() -> None:
    mask = np.array([[[True, False], [True, True]]])
    assert calculate_tmtv_ml(mask, voxel_volume_ml=0.027) == pytest.approx(0.081)


def test_calculate_tmtv_rejects_probability_map() -> None:
    probabilities = np.full((4, 4, 4), 0.01)
    with pytest.raises(ValueError, match="binary"):
        calculate_tmtv_ml(probabilities, voxel_volume_ml=0.027)


def test_calculate_tmtv_requires_a_3d_volume() -> None:
    with pytest.raises(ValueError, match="3D"):
        calculate_tmtv_ml(np.ones((2, 2), dtype=np.uint8), voxel_volume_ml=0.027)


def test_tmtv_metrics_from_nifti_masks_and_merge_into_patient_csv(
    tmp_path: Path,
) -> None:
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    ref_a = np.zeros((4, 4, 4), dtype=np.uint8)
    ref_a[0, 0, :2] = 1
    pred_a = ref_a.copy()
    pred_a[1, 1, 1] = 1
    ref_b = np.zeros((4, 4, 4), dtype=np.uint8)
    ref_b[1, 1, 1:3] = 1
    pred_b = ref_b.copy()

    pairs = []
    for patient_id, study_id, reference, prediction in (
        ("P001", "S001", ref_a, pred_a),
        ("P002", "S002", ref_b, pred_b),
    ):
        reference_path = tmp_path / f"{study_id}_ref.nii.gz"
        prediction_path = tmp_path / f"{study_id}_pred.nii.gz"
        _save_mask(reference_path, reference, affine)
        _save_mask(prediction_path, prediction, affine)
        pairs.append(
            TMTVFilePair(patient_id, study_id, reference_path, prediction_path)
        )

    table, agreement = tmtv_metrics_from_files(
        pairs, bootstrap_replicates=20, seed=133
    )
    assert table["tmtv_ref_ml"].tolist() == pytest.approx([0.054, 0.054])
    assert table["tmtv_pred_ml"].tolist() == pytest.approx([0.081, 0.054])
    assert table["tmtv_absolute_error_ml"].tolist() == pytest.approx([0.027, 0.0])
    assert agreement.n_patients == 2

    voxel_metrics = pd.DataFrame(
        {
            "patient_id": ["P001", "P002", "P003"],
            "has_lesions": [True, True, False],
            "dice": [0.5, 1.0, float("nan")],
            "fpv_ml": [0.0, 0.0, 0.027],
            "fnv_ml": [0.027, 0.0, 0.0],
        }
    )
    merged = merge_tmtv_metrics(voxel_metrics, table)
    assert merged["patient_id"].tolist() == ["P001", "P002", "P003"]
    assert merged["study_id"].iloc[:2].tolist() == ["S001", "S002"]
    assert pd.isna(merged["study_id"].iloc[2])
    assert merged["tmtv_ref_ml"].iloc[:2].tolist() == pytest.approx([0.054, 0.054])
    assert pd.isna(merged["tmtv_ref_ml"].iloc[2])


def test_tmtv_metrics_from_files_rejects_mismatched_grids(tmp_path: Path) -> None:
    mask = np.zeros((3, 3, 3), dtype=np.uint8)
    mask[1, 1, 1] = 1
    reference_path = tmp_path / "reference.nii.gz"
    prediction_path = tmp_path / "prediction.nii.gz"
    _save_mask(reference_path, mask, np.eye(4))
    shifted_affine = np.eye(4)
    shifted_affine[0, 3] = 1.0
    _save_mask(prediction_path, mask, shifted_affine)

    with pytest.raises(ValueError, match="reference grid"):
        tmtv_metrics_from_files(
            [TMTVFilePair("P001", "S001", reference_path, prediction_path)],
            bootstrap_replicates=10,
            seed=133,
        )


def test_tmtv_metrics_from_files_requires_the_3mm_project_grid(
    tmp_path: Path,
) -> None:
    mask = np.zeros((3, 3, 3), dtype=np.uint8)
    mask[1, 1, 1] = 1
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference_path = tmp_path / "reference_2mm.nii.gz"
    prediction_path = tmp_path / "prediction_2mm.nii.gz"
    _save_mask(reference_path, mask, affine)
    _save_mask(prediction_path, mask, affine)

    with pytest.raises(ValueError, match="3 mm grid"):
        tmtv_metrics_from_files(
            [TMTVFilePair("P001", "S001", reference_path, prediction_path)],
            bootstrap_replicates=10,
            seed=133,
        )


def test_tmtv_metrics_from_files_separates_negative_reference_patients(
    tmp_path: Path,
) -> None:
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    positive = np.zeros((3, 3, 3), dtype=np.uint8)
    positive[1, 1, 1] = 1
    negative = np.zeros((3, 3, 3), dtype=np.uint8)
    false_positive = negative.copy()
    false_positive[1, 1, 1] = 1
    pairs = []
    for patient_id, study_id, reference, prediction in (
        ("P001", "S001", positive, positive),
        ("P002", "S002", positive, positive),
        ("N001", "S003", negative, false_positive),
    ):
        reference_path = tmp_path / f"{study_id}_ref.nii.gz"
        prediction_path = tmp_path / f"{study_id}_pred.nii.gz"
        _save_mask(reference_path, reference, affine)
        _save_mask(prediction_path, prediction, affine)
        pairs.append(TMTVFilePair(patient_id, study_id, reference_path, prediction_path))

    table, agreement = tmtv_metrics_from_files(
        pairs, bootstrap_replicates=20, seed=133
    )
    negative_row = table.loc[table["patient_id"] == "N001"].iloc[0]
    assert agreement.n_patients == 2
    assert not bool(negative_row["has_lesions_ref"])
    assert negative_row["tmtv_pred_ml"] == pytest.approx(0.027)
    assert pd.isna(negative_row["tmtv_relative_error"])


def test_tmtv_metrics_from_files_rejects_multiple_studies_per_patient(
    tmp_path: Path,
) -> None:
    path = tmp_path / "unused.nii.gz"
    pairs = [
        TMTVFilePair("P001", "S001", path, path),
        TMTVFilePair("P001", "S002", path, path),
    ]
    with pytest.raises(ValueError, match="one selected study per patient"):
        tmtv_metrics_from_files(pairs, bootstrap_replicates=10, seed=133)


def test_tmtv_agreement_for_identical_measurements() -> None:
    values = np.array([1.0, 2.0, 4.0, 8.0])
    result = tmtv_agreement(
        values,
        values,
        bootstrap_replicates=100,
        seed=133,
    )
    assert result.absolute_error_ml.tolist() == [0.0] * 4
    assert result.relative_error.tolist() == [0.0] * 4
    assert result.bland_altman_bias_ml == pytest.approx(0.0)
    assert result.bland_altman_lower_ml == pytest.approx(0.0)
    assert result.bland_altman_upper_ml == pytest.approx(0.0)
    assert result.icc_a1 == pytest.approx(1.0)
    assert result.icc_a1_ci95 == pytest.approx((1.0, 1.0))
    assert result.spearman_rho == pytest.approx(1.0)
    assert result.n_patients == 4


def test_errors_and_bland_altman_match_hand_calculation() -> None:
    # Differences [2, -1, 3, 0] have bias 1.0 and deviations [1, -2, 2, -1].
    # give a sum of squares of 10, so SD(ddof=1) = sqrt(10/3)
    result = tmtv_agreement(
        [10.0, 20.0, 30.0, 40.0],
        [12.0, 19.0, 33.0, 40.0],
        bootstrap_replicates=50,
        seed=13,
    )
    half_width = 1.96 * math.sqrt(10 / 3)
    assert result.absolute_error_ml.tolist() == [2.0, 1.0, 3.0, 0.0]
    assert result.relative_error == pytest.approx([0.2, -0.05, 0.1, 0.0])
    assert result.mean_ml.tolist() == [11.0, 19.5, 31.5, 40.0]
    assert result.bland_altman_bias_ml == pytest.approx(1.0)
    assert result.bland_altman_lower_ml == pytest.approx(1.0 - half_width)
    assert result.bland_altman_upper_ml == pytest.approx(1.0 + half_width)


def test_icc_a1_penalises_a_constant_offset() -> None:
    # Subject MS = 500, rater MS = 250, error MS = 0 -> 500 / (500 + 2 * 250 / 5) = 5/6.
    reference = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert _icc_a1(reference, reference + 10.0) == pytest.approx(5 / 6)


def test_icc_a1_matches_variance_components() -> None:
    reference = np.array([5.0, 12.0, 20.0, 31.0, 44.0, 60.0])
    prediction = np.array([7.0, 10.0, 24.0, 28.0, 49.0, 55.0])
    values = np.column_stack((reference, prediction))
    subjects, raters = values.shape
    grand = values.mean()
    subject_ms = raters * ((values.mean(axis=1) - grand) ** 2).sum() / (subjects - 1)
    rater_ms = subjects * ((values.mean(axis=0) - grand) ** 2).sum() / (raters - 1)
    residual = (
        values
        - values.mean(axis=1)[:, None]
        - values.mean(axis=0)[None, :]
        + grand
    )
    error_ms = (residual**2).sum() / ((subjects - 1) * (raters - 1))
    subject_var = (subject_ms - error_ms) / raters
    rater_var = (rater_ms - error_ms) / subjects
    expected = subject_var / (subject_var + rater_var + error_ms)
    assert _icc_a1(reference, prediction) == pytest.approx(expected)


def test_spearman_is_a_rank_complement() -> None:
    reference = [1.0, 2.0, 3.0, 4.0]
    monotone = tmtv_agreement(
        reference, [10.0, 20.0, 30.0, 41.0], bootstrap_replicates=20, seed=13
    )
    reversed_rank = tmtv_agreement(
        reference, [4.0, 3.0, 2.0, 1.0], bootstrap_replicates=20, seed=13
    )
    constant = tmtv_agreement(
        reference, [5.0, 5.0, 5.0, 5.0], bootstrap_replicates=20, seed=13
    )
    assert monotone.spearman_rho == pytest.approx(1.0)
    assert reversed_rank.spearman_rho == pytest.approx(-1.0)
    assert math.isnan(constant.spearman_rho)


def test_bootstrap_ci_is_reproducible_and_reports_dropped_replicates() -> None:
    reference = [1.0, 2.0]
    prediction = [1.0, 2.0]
    first = tmtv_agreement(reference, prediction, bootstrap_replicates=200, seed=133)
    second = tmtv_agreement(reference, prediction, bootstrap_replicates=200, seed=133)
    assert first.icc_a1_ci95 == second.icc_a1_ci95
    # With two patients, any replicate that draws the same patient twice has no ICC.
    assert first.icc_a1_dropped_replicates > 0


def test_tmtv_agreement_rejects_zero_reference_and_names_the_patient() -> None:
    with pytest.raises(ValueError, match="zero reference") as error:
        tmtv_agreement(
            [0.0, 1.0],
            [0.2, 1.1],
            bootstrap_replicates=20,
            seed=133,
            patient_ids=["neg-01", "lym-07"],
        )
    assert "neg-01" in str(error.value)


def test_zero_reference_gives_nan_relative_error_when_requested() -> None:
    result = tmtv_agreement(
        [0.0, 10.0, 20.0],
        [0.4, 11.0, 18.0],
        bootstrap_replicates=20,
        seed=133,
        on_zero_reference="nan",
    )
    assert math.isnan(result.relative_error[0])
    assert result.relative_error[1:] == pytest.approx([0.1, -0.1])
    assert result.absolute_error_ml == pytest.approx([0.4, 1.0, 2.0])


def test_tmtv_agreement_requires_paired_patient_vectors() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        tmtv_agreement([1.0, 2.0], [1.0], bootstrap_replicates=20, seed=133)


def test_tmtv_agreement_rejects_duplicate_patient_ids() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        tmtv_agreement(
            [1.0, 2.0],
            [1.0, 2.0],
            bootstrap_replicates=20,
            seed=133,
            patient_ids=["P001", "P001"],
        )


def test_tmtv_agreement_rejects_unknown_zero_reference_policy() -> None:
    with pytest.raises(ValueError, match="on_zero_reference"):
        tmtv_agreement(
            [1.0, 2.0],
            [1.0, 2.0],
            bootstrap_replicates=20,
            seed=133,
            on_zero_reference="ignore",  # type: ignore[arg-type]
        )
