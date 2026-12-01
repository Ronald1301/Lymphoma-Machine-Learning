"""Patient-level TMTV agreement metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TMTVAgreement:
    """Paired TMTV errors and agreement estimates in millilitres."""

    absolute_error_ml: NDArray[np.float64]
    relative_error: NDArray[np.float64]
    bland_altman_bias_ml: float
    bland_altman_lower_ml: float
    bland_altman_upper_ml: float
    icc_a1: float
    icc_a1_ci95: tuple[float, float]


def calculate_tmtv_ml(mask: ArrayLike, voxel_volume_ml: float) -> float:
    """Return binary mask volume using physical voxel volume in millilitres."""
    if not np.isfinite(voxel_volume_ml) or voxel_volume_ml <= 0:
        raise ValueError("voxel_volume_ml must be finite and positive.")
    values = np.asarray(mask)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("mask must be a non-empty finite array.")
    return float(np.count_nonzero(values > 0) * voxel_volume_ml)


def _icc_a1(reference: NDArray[np.float64], prediction: NDArray[np.float64]) -> float:
    """Compute two-way random-effects absolute-agreement single-measure ICC."""
    values = np.column_stack((reference, prediction))
    subject_count, rater_count = values.shape
    if subject_count < 2:
        return float("nan")

    grand_mean = values.mean()
    subject_means = values.mean(axis=1)
    rater_means = values.mean(axis=0)
    subject_ms = rater_count * np.square(subject_means - grand_mean).sum() / (
        subject_count - 1
    )
    rater_ms = subject_count * np.square(rater_means - grand_mean).sum() / (
        rater_count - 1
    )
    residual = values - subject_means[:, None] - rater_means[None, :] + grand_mean
    error_ms = np.square(residual).sum() / ((subject_count - 1) * (rater_count - 1))
    denominator = (
        subject_ms
        + (rater_count - 1) * error_ms
        + rater_count * (rater_ms - error_ms) / subject_count
    )
    if np.isclose(denominator, 0):
        return float("nan")
    return float((subject_ms - error_ms) / denominator)


def tmtv_agreement(
    reference_ml: ArrayLike,
    prediction_ml: ArrayLike,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> TMTVAgreement:
    """Calculate paired errors, Bland-Altman limits and ICC(A,1) bootstrap CI."""
    reference = np.asarray(reference_ml, dtype=np.float64)
    prediction = np.asarray(prediction_ml, dtype=np.float64)
    if reference.ndim != 1 or prediction.ndim != 1 or reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must be equal-length 1D arrays.")
    if reference.size < 2 or not np.all(np.isfinite(reference)) or not np.all(
        np.isfinite(prediction)
    ):
        raise ValueError("At least two finite paired patient values are required.")
    if np.any(reference < 0) or np.any(prediction < 0):
        raise ValueError("TMTV values cannot be negative.")
    if np.any(reference == 0):
        raise ValueError("Relative error is undefined for zero reference TMTV.")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive.")

    difference = prediction - reference
    means = (prediction + reference) / 2
    bias = float(difference.mean())
    limits = difference.std(ddof=1) * 1.96
    point_icc = _icc_a1(reference, prediction)

    rng = np.random.default_rng(seed)
    estimates = np.empty(bootstrap_replicates, dtype=np.float64)
    for replicate in range(bootstrap_replicates):
        indices = rng.integers(0, reference.size, size=reference.size)
        estimates[replicate] = _icc_a1(reference[indices], prediction[indices])
    valid_estimates = estimates[np.isfinite(estimates)]
    if valid_estimates.size == 0:
        interval = (float("nan"), float("nan"))
    else:
        interval = tuple(np.percentile(valid_estimates, [2.5, 97.5]).tolist())

    return TMTVAgreement(
        absolute_error_ml=np.abs(difference),
        relative_error=difference / reference,
        bland_altman_bias_ml=bias,
        bland_altman_lower_ml=float(bias - limits),
        bland_altman_upper_ml=float(bias + limits),
        icc_a1=point_icc,
        icc_a1_ci95=(float(interval[0]), float(interval[1])),
    )
