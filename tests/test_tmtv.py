"""Hand-built tests for patient-level TMTV metrics."""

import numpy as np
import pytest

from lymphoma.evaluation.tmtv import calculate_tmtv_ml, tmtv_agreement


def test_calculate_tmtv_from_binary_voxels() -> None:
    mask = np.array([[[0, 1], [1, 0]]], dtype=np.uint8)
    assert calculate_tmtv_ml(mask, voxel_volume_ml=0.027) == pytest.approx(0.054)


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


def test_tmtv_agreement_rejects_zero_reference_for_relative_error() -> None:
    with pytest.raises(ValueError, match="zero reference"):
        tmtv_agreement([0.0, 1.0], [0.2, 1.1], bootstrap_replicates=20, seed=42)


def test_tmtv_agreement_requires_paired_patient_vectors() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        tmtv_agreement([1.0, 2.0], [1.0], bootstrap_replicates=20, seed=42)
