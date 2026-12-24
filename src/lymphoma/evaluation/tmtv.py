"""Patient-level TMTV agreement metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
import pandas as pd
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


@dataclass(frozen=True)
class TMTVFilePair:
    """Reference and prediction masks for one selected study per patient."""

    patient_id: str
    study_id: str
    reference_path: Path
    prediction_path: Path


def calculate_tmtv_ml(mask: ArrayLike, voxel_volume_ml: float) -> float:
    """Return the volume of a binary mask in millilitres.

    The mask must be boolean or contain only 0 and 1. A probability map is
    rejected on purpose: threshold it first so that the TMTV is never computed
    from every voxel with a probability above zero.
    """
    if not np.isfinite(voxel_volume_ml) or voxel_volume_ml <= 0:
        raise ValueError("voxel_volume_ml must be finite and positive.")
    values = np.asarray(mask)
    if values.ndim != 3 or values.size == 0:
        raise ValueError("mask must be a non-empty 3D volume.")
    if values.dtype != np.bool_ and not np.isin(values, (0, 1)).all():
        raise ValueError(
            "mask must be binary (bool or 0/1); threshold probability maps first."
        )
    return float(np.count_nonzero(values) * voxel_volume_ml)


def _voxel_volume_ml(affine: ArrayLike) -> float:
    """Return the physical voxel volume for the project's 3 mm grid."""
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("NIfTI affine must be a finite 4x4 matrix.")
    spacing_mm = np.linalg.norm(matrix[:3, :3], axis=0)
    if not np.allclose(spacing_mm, 3.0, rtol=1e-5, atol=1e-3):
        raise ValueError("T22 masks must use the project's isotropic 3 mm grid.")
    volume_ml = abs(float(np.linalg.det(matrix[:3, :3]))) / 1000.0
    if not np.isfinite(volume_ml) or volume_ml <= 0:
        raise ValueError("NIfTI affine must define a positive voxel volume.")
    if not np.isclose(volume_ml, 0.027, rtol=1e-5, atol=1e-6):
        raise ValueError("T22 masks must have a 0.027 mL voxel volume (3 mm isotropic).")
    return volume_ml


def tmtv_metrics_from_files(
    pairs: Sequence[TMTVFilePair],
    *,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, TMTVAgreement]:
    """Calculate per-study TMTV values and patient-level agreement from NIfTI masks.

    ``pairs`` must contain one selected study per patient. Reference and predicted
    masks must be binary and share shape and affine. This project evaluates on
    the processed 3 mm isotropic grid; the function validates but does not
    resample the supplied masks.
    """
    if not pairs:
        raise ValueError("At least one reference/prediction pair is required.")
    patient_ids = [pair.patient_id for pair in pairs]
    study_ids = [pair.study_id for pair in pairs]
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("pairs must contain only one selected study per patient.")
    if len(set(study_ids)) != len(study_ids):
        raise ValueError("study_id values must be unique.")
    if any(
        not patient_id or not study_id
        for patient_id, study_id in zip(patient_ids, study_ids)
    ):
        raise ValueError("patient_id and study_id must be non-empty.")

    reference_values: list[float] = []
    prediction_values: list[float] = []
    for pair in pairs:
        reference = nib.load(str(pair.reference_path))
        prediction = nib.load(str(pair.prediction_path))
        if reference.shape != prediction.shape or not np.allclose(
            reference.affine, prediction.affine, rtol=1e-5, atol=1e-3
        ):
            raise ValueError(
                f"{pair.prediction_path} does not share the reference grid "
                f"for study {pair.study_id}."
            )
        voxel_ml = _voxel_volume_ml(reference.affine)
        reference_values.append(
            calculate_tmtv_ml(np.asanyarray(reference.dataobj), voxel_ml)
        )
        prediction_values.append(
            calculate_tmtv_ml(np.asanyarray(prediction.dataobj), voxel_ml)
        )

    positive_indices = [
        index for index, value in enumerate(reference_values) if value > 0
    ]
    agreement = tmtv_agreement(
        [reference_values[index] for index in positive_indices],
        [prediction_values[index] for index in positive_indices],
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
        patient_ids=[patient_ids[index] for index in positive_indices],
    )
    differences = np.asarray(prediction_values) - np.asarray(reference_values)
    relative_errors = np.full(len(pairs), np.nan, dtype=np.float64)
    np.divide(
        differences,
        reference_values,
        out=relative_errors,
        where=np.asarray(reference_values) > 0,
    )
    table = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "study_id": study_ids,
            "has_lesions_ref": [value > 0 for value in reference_values],
            "tmtv_ref_ml": reference_values,
            "tmtv_pred_ml": prediction_values,
            "tmtv_absolute_error_ml": np.abs(differences),
            "tmtv_relative_error": relative_errors,
        }
    )
    return table, agreement


def merge_tmtv_metrics(
    metrics: pd.DataFrame, tmtv_metrics: pd.DataFrame
) -> pd.DataFrame:
    """Add TMTV values to the one-row-per-patient metrics table."""
    required_metrics = {"patient_id"}
    required_tmtv = {
        "patient_id",
        "study_id",
        "tmtv_ref_ml",
        "tmtv_pred_ml",
        "tmtv_absolute_error_ml",
        "tmtv_relative_error",
    }
    missing_metrics = required_metrics - set(metrics.columns)
    missing_tmtv = required_tmtv - set(tmtv_metrics.columns)
    if missing_metrics or missing_tmtv:
        missing = sorted(missing_metrics | missing_tmtv)
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if metrics["patient_id"].duplicated().any():
        raise ValueError("metrics must contain one row per patient_id.")
    if tmtv_metrics["patient_id"].duplicated().any():
        raise ValueError("tmtv_metrics must contain one row per patient_id.")

    tmtv_columns = [
        "study_id",
        "tmtv_ref_ml",
        "tmtv_pred_ml",
        "tmtv_absolute_error_ml",
        "tmtv_relative_error",
    ]
    base = metrics.drop(columns=["study_id", *tmtv_columns], errors="ignore")
    return base.merge(
        tmtv_metrics[["patient_id", *tmtv_columns]],
        on="patient_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )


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
    if (
        reference.ndim != 1
        or prediction.ndim != 1
        or reference.shape != prediction.shape
    ):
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
    if patient_ids is not None and len(set(patient_ids)) != len(patient_ids):
        raise ValueError("patient_ids must be unique for patient-level agreement.")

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
