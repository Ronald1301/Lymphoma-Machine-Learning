"""Hand-built tests for patient-level TMTV metrics."""

import math

import numpy as np
import pytest

from lymphoma.evaluation.tmtv import _icc_a1, calculate_tmtv_ml, tmtv_agreement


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


def test_tmtv_agreement_for_identical_measurements() -> None:
    values = np.array([1.0, 2.0, 4.0, 8.0])
    result = tmtv_agreement(
        values,
        values,
        bootstrap_replicates=100,
        seed=42,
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
    # differences prediction - reference: [2, -1, 3, 0] -> bias 1.0; deviations [1, -2, 2, -1]
    # give a sum of squares of 10, so SD(ddof=1) = sqrt(10/3)
    result = tmtv_agreement(
        [10.0, 20.0, 30.0, 40.0],
        [12.0, 19.0, 33.0, 40.0],
        bootstrap_replicates=50,
        seed=1,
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
    residual = values - values.mean(axis=1)[:, None] - values.mean(axis=0)[None, :] + grand
    error_ms = (residual**2).sum() / ((subjects - 1) * (raters - 1))
    subject_var = (subject_ms - error_ms) / raters
    rater_var = (rater_ms - error_ms) / subjects
    expected = subject_var / (subject_var + rater_var + error_ms)
    assert _icc_a1(reference, prediction) == pytest.approx(expected)


def test_spearman_is_a_rank_complement() -> None:
    reference = [1.0, 2.0, 3.0, 4.0]
    monotone = tmtv_agreement(reference, [10.0, 20.0, 30.0, 41.0], bootstrap_replicates=20, seed=1)
    reversed_rank = tmtv_agreement(reference, [4.0, 3.0, 2.0, 1.0], bootstrap_replicates=20, seed=1)
    constant = tmtv_agreement(reference, [5.0, 5.0, 5.0, 5.0], bootstrap_replicates=20, seed=1)
    assert monotone.spearman_rho == pytest.approx(1.0)
    assert reversed_rank.spearman_rho == pytest.approx(-1.0)
    assert math.isnan(constant.spearman_rho)


def test_bootstrap_ci_is_reproducible_and_reports_dropped_replicates() -> None:
    reference = [1.0, 2.0]
    prediction = [1.0, 2.0]
    first = tmtv_agreement(reference, prediction, bootstrap_replicates=200, seed=42)
    second = tmtv_agreement(reference, prediction, bootstrap_replicates=200, seed=42)
    assert first.icc_a1_ci95 == second.icc_a1_ci95
    # With two patients, any replicate that draws the same patient twice has no ICC.
    assert first.icc_a1_dropped_replicates > 0


def test_tmtv_agreement_rejects_zero_reference_and_names_the_patient() -> None:
    with pytest.raises(ValueError, match="zero reference") as error:
        tmtv_agreement(
            [0.0, 1.0],
            [0.2, 1.1],
            bootstrap_replicates=20,
            seed=42,
            patient_ids=["neg-01", "lym-07"],
        )
    assert "neg-01" in str(error.value)


def test_zero_reference_gives_nan_relative_error_when_requested() -> None:
    result = tmtv_agreement(
        [0.0, 10.0, 20.0],
        [0.4, 11.0, 18.0],
        bootstrap_replicates=20,
        seed=42,
        on_zero_reference="nan",
    )
    assert math.isnan(result.relative_error[0])
    assert result.relative_error[1:] == pytest.approx([0.1, -0.1])
    assert result.absolute_error_ml == pytest.approx([0.4, 1.0, 2.0])


def test_tmtv_agreement_requires_paired_patient_vectors() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        tmtv_agreement([1.0, 2.0], [1.0], bootstrap_replicates=20, seed=42)


def test_tmtv_agreement_rejects_unknown_zero_reference_policy() -> None:
    with pytest.raises(ValueError, match="on_zero_reference"):
        tmtv_agreement(
            [1.0, 2.0],
            [1.0, 2.0],
            bootstrap_replicates=20,
            seed=42,
            on_zero_reference="ignore",  # type: ignore[arg-type]
        )
