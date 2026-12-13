"""Patient-level TMTV agreement metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats


@dataclass(frozen=True)
class TMTVAgreement:
    """Paired TMTV errors and agreement estimates in millilitres.

    ``relative_error`` is signed, ``(prediction - reference) / reference``, and is
    NaN for patients whose reference TMTV is zero when ``on_zero_reference="nan"``.
    ``mean_ml`` is the x axis of the Bland-Altman plot. Spearman's rho is a
    complement to the ICC and is NaN when it is undefined (fewer than three
    patients or a constant series).
    """

    absolute_error_ml: NDArray[np.float64]
    relative_error: NDArray[np.float64]
    mean_ml: NDArray[np.float64]
    bland_altman_bias_ml: float
    bland_altman_lower_ml: float
    bland_altman_upper_ml: float
    icc_a1: float
    icc_a1_ci95: tuple[float, float]
    icc_a1_dropped_replicates: int
    spearman_rho: float
    spearman_p: float
    n_patients: int


def calculate_tmtv_ml(mask: ArrayLike, voxel_volume_ml: float) -> float:
    """Return the volume of a binary mask in millilitres.

    The mask must be boolean or contain only 0 and 1. A probability map is
    rejected on purpose: threshold it first so that the TMTV is never computed
    from every voxel with a probability above zero.
    """
    if not np.isfinite(voxel_volume_ml) or voxel_volume_ml <= 0:
        raise ValueError("voxel_volume_ml must be finite and positive.")
    values = np.asarray(mask)
    if values.size == 0:
        raise ValueError("mask must be a non-empty array.")
    if values.dtype != np.bool_ and not np.isin(values, (0, 1)).all():
        raise ValueError(
            "mask must be binary (bool or 0/1); threshold probability maps first."
        )
    return float(np.count_nonzero(values) * voxel_volume_ml)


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


def _spearman(
    reference: NDArray[np.float64], prediction: NDArray[np.float64]
) -> tuple[float, float]:
    """Return Spearman's rho and p-value, or NaN when they are undefined."""
    if reference.size < 3 or np.ptp(reference) == 0 or np.ptp(prediction) == 0:
        return float("nan"), float("nan")
    result = stats.spearmanr(reference, prediction)
    return float(result.statistic), float(result.pvalue)


def tmtv_agreement(
    reference_ml: ArrayLike,
    prediction_ml: ArrayLike,
    *,
    bootstrap_replicates: int,
    seed: int,
    on_zero_reference: Literal["raise", "nan"] = "raise",
    patient_ids: Sequence[str] | None = None,
) -> TMTVAgreement:
    """Calculate paired errors, Bland-Altman limits, ICC(A,1) and Spearman's rho.

    The ICC confidence interval is a patient-level percentile bootstrap.
    Replicates whose ICC is undefined are discarded and counted in
    ``icc_a1_dropped_replicates``.

    Patients with a zero reference TMTV (studies without disease) make the
    relative error undefined. By default this raises, naming the patients. Pass
    ``on_zero_reference="nan"`` to get NaN for those patients only, or leave
    negative studies out and report them separately.
    """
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
    if on_zero_reference not in ("raise", "nan"):
        raise ValueError("on_zero_reference must be 'raise' or 'nan'.")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive.")
    if patient_ids is not None and len(patient_ids) != reference.size:
        raise ValueError("patient_ids must have one entry per patient.")

    zero_reference = reference == 0
    if zero_reference.any() and on_zero_reference == "raise":
        positions = np.flatnonzero(zero_reference)
        labels = (
            [str(patient_ids[i]) for i in positions]
            if patient_ids is not None
            else [f"index {i}" for i in positions]
        )
        raise ValueError(
            "Relative error is undefined for zero reference TMTV in patients: "
            f"{', '.join(labels)}. Report negative studies separately or pass "
            "on_zero_reference='nan'."
        )

    difference = prediction - reference
    relative_error = np.full(reference.shape, np.nan)
    np.divide(difference, reference, out=relative_error, where=~zero_reference)

    bias = float(difference.mean())
    limits = difference.std(ddof=1) * 1.96
    point_icc = _icc_a1(reference, prediction)
    rho, rho_p = _spearman(reference, prediction)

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
        relative_error=relative_error,
        mean_ml=(prediction + reference) / 2,
        bland_altman_bias_ml=bias,
        bland_altman_lower_ml=float(bias - limits),
        bland_altman_upper_ml=float(bias + limits),
        icc_a1=point_icc,
        icc_a1_ci95=(float(interval[0]), float(interval[1])),
        icc_a1_dropped_replicates=int(bootstrap_replicates - valid_estimates.size),
        spearman_rho=rho,
        spearman_p=rho_p,
        n_patients=int(reference.size),
    )
