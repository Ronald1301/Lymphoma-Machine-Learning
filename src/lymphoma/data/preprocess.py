"""PET/CT preprocessing, resampling, and body cropping.

T12: PET SUV conversion and robust intensity preprocessing.
T13: CT HU clipping/scaling, isotropic resampling, and body crop.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
FLUORINE_18_HALF_LIFE_SECONDS = 6586.2


def _validated_volume(data: NDArray[np.generic], name: str) -> FloatArray:
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"{name} must be 3D; got {values.ndim} dimensions.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values


def _validated_pet_data(pet_data: NDArray[np.generic]) -> FloatArray:
    return _validated_volume(pet_data, "PET data")


def convert_to_suv(
    pet_data: NDArray[np.generic],
    patient_weight_kg: float,
    injected_dose_bq: float,
    *,
    elapsed_seconds: float = 0.0,
    half_life_seconds: float = FLUORINE_18_HALF_LIFE_SECONDS,
) -> FloatArray:
    """Convert Bq/mL to body-weight SUV using dose decayed to scan time.

    The input activity concentration is assumed to be referenced to scan time;
    injected dose is assumed to be recorded at injection time.
    """
    data = _validated_pet_data(pet_data)
    if np.any(data < 0):
        raise ValueError("Raw PET activity must be non-negative.")
    if not np.isfinite(patient_weight_kg) or patient_weight_kg <= 0:
        raise ValueError("Patient weight must be a positive finite value in kg.")
    if not np.isfinite(injected_dose_bq) or injected_dose_bq <= 0:
        raise ValueError("Injected dose must be a positive finite value in Bq.")
    if not np.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("Elapsed time must be a non-negative finite value in seconds.")
    if not np.isfinite(half_life_seconds) or half_life_seconds <= 0:
        raise ValueError("Half-life must be a positive finite value in seconds.")

    dose_at_scan = injected_dose_bq * np.exp(
        -np.log(2) * elapsed_seconds / half_life_seconds
    )
    if not np.isfinite(dose_at_scan) or dose_at_scan <= 0:
        raise ValueError("Injected dose decayed to an invalid value at scan time.")
    weight_grams = patient_weight_kg * 1000
    with np.errstate(over="ignore", invalid="ignore"):
        suv_data = data * weight_grams / dose_at_scan
    if not np.all(np.isfinite(suv_data)):
        raise ValueError("SUV conversion produced non-finite values.")
    return suv_data


def apply_log1p(suv_data: NDArray[np.generic]) -> FloatArray:
    """Apply log1p to finite, non-negative SUV values."""
    data = _validated_pet_data(suv_data)
    if np.any(data < 0):
        raise ValueError("SUV values must be non-negative for log1p preprocessing.")
    return np.log1p(data)


def robust_scale(
    data: NDArray[np.generic],
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> FloatArray:
    """Clip data to percentile bounds and scale it to [0, 1]."""
    values = _validated_pet_data(data)
    if (
        not np.isfinite(lower_percentile)
        or not np.isfinite(upper_percentile)
        or lower_percentile < 0
        or upper_percentile > 100
        or lower_percentile >= upper_percentile
    ):
        raise ValueError("Percentiles must satisfy 0 <= lower < upper <= 100.")

    lower, upper = np.percentile(values, [lower_percentile, upper_percentile])
    if upper <= lower:
        return np.zeros_like(values)
    clipped = np.clip(values, lower, upper)
    return (clipped - lower) / (upper - lower)


def _load_nifti(input_path: Path):
    try:
        import nibabel as nib
    except ImportError as error:
        raise ImportError("PET NIfTI preprocessing requires nibabel.") from error
    image = nib.load(str(input_path))
    data = np.asanyarray(image.dataobj)
    return nib, image, data


def _save_nifti(data: FloatArray, reference_image, output_path: Path) -> None:
    import nibabel as nib

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_image.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(
        data.astype(np.float32),
        affine=reference_image.affine,
        header=header,
    )
    nib.save(image, str(output_path))


def preprocess_pet(
    input_path: Path,
    pet_output_path: Path,
    suv_output_path: Path,
    *,
    is_suv: bool,
    patient_weight_kg: float | None = None,
    injected_dose_bq: float | None = None,
    elapsed_seconds: float = 0.0,
    half_life_seconds: float = FLUORINE_18_HALF_LIFE_SECONDS,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> tuple[Path, Path]:
    """Save original SUV and log1p/robust-scaled PET NIfTI volumes."""
    input_path = Path(input_path)
    nib, source_image, source_data = _load_nifti(input_path)
    source_data = _validated_pet_data(source_data)

    if is_suv:
        suv_data = source_data
    else:
        if patient_weight_kg is None or injected_dose_bq is None:
            raise ValueError(
                "Raw PET conversion requires patient_weight_kg and injected_dose_bq."
            )
        suv_data = convert_to_suv(
            source_data,
            patient_weight_kg,
            injected_dose_bq,
            elapsed_seconds=elapsed_seconds,
            half_life_seconds=half_life_seconds,
        )

    pet_data = robust_scale(
        apply_log1p(suv_data),
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )
    pet_output_path = Path(pet_output_path)
    suv_output_path = Path(suv_output_path)
    _save_nifti(suv_data, source_image, suv_output_path)
    _save_nifti(pet_data, source_image, pet_output_path)
    return pet_output_path, suv_output_path


# --- T13: CT normalization, resampling, and body crop ---


def clip_and_scale_ct(
    ct_data: NDArray[np.generic],
    hu_min: float = -1000.0,
    hu_max: float = 1000.0,
) -> FloatArray:
    """Clip CT Hounsfield units and scale linearly to [-1, 1]."""
    data = _validated_volume(ct_data, "CT data")
    if not np.isfinite(hu_min) or not np.isfinite(hu_max) or hu_min >= hu_max:
        raise ValueError("HU bounds must be finite and satisfy hu_min < hu_max.")
    clipped = np.clip(data, hu_min, hu_max)
    scaled = 2.0 * (clipped - hu_min) / (hu_max - hu_min) - 1.0
    return np.asarray(scaled, dtype=np.float64)


def _as_xyz(value: float | tuple[float, float, float], name: str) -> tuple[float, float, float]:
    if isinstance(value, (int, float, np.floating)):
        items = (float(value), float(value), float(value))
    else:
        try:
            raw = tuple(float(v) for v in value)  # type: ignore[arg-type]
        except TypeError as error:
            raise ValueError(f"{name} must be a float or a 3-tuple of floats.") from error
        if len(raw) != 3:
            raise ValueError(f"{name} must have exactly 3 values.")
        items = raw
    if not all(np.isfinite(v) and v > 0 for v in items):
        raise ValueError(f"{name} values must be positive and finite.")
    return items


PREPROCESS_DEFAULTS: dict[str, Any] = {
    "target_spacing_mm": 3.0,
    "body_threshold_hu": -300.0,
    "margin_voxels": 4,
    "pet_lower_percentile": 1.0,
    "pet_upper_percentile": 99.0,
}


def load_preprocess_config(path: Path) -> dict[str, Any]:
    """Load T13 preprocessing parameters from a YAML file.

    The YAML can be flat or nest the values under a ``preprocessing`` key. Missing
    keys fall back to :data:`PREPROCESS_DEFAULTS`.
    """
    import yaml

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    section = loaded.get("preprocessing", loaded)
    if not isinstance(section, dict):
        raise ValueError("'preprocessing' must be a YAML mapping.")
    unknown = set(section) - set(PREPROCESS_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown preprocessing keys: {sorted(unknown)}")

    config = {**PREPROCESS_DEFAULTS, **section}
    _as_xyz(config["target_spacing_mm"], "target_spacing_mm")
    for key in ("body_threshold_hu", "pet_lower_percentile", "pet_upper_percentile"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a finite number.")
        if not np.isfinite(value):
            raise ValueError(f"{key} must be a finite number.")
    margin = config["margin_voxels"]
    if isinstance(margin, bool) or not isinstance(margin, int) or margin < 0:
        raise ValueError("margin_voxels must be a non-negative integer.")
    return config


def resample_image_to_spacing(
    image: Any,
    target_spacing_mm: float | tuple[float, float, float] = 3.0,
    *,
    is_label: bool = False,
) -> Any:
    """Resample a NIfTI image onto an isotropic physical grid.

    Uses ``nibabel.processing.resample_to_output`` so the output affine and the
    sampled coordinates describe the same physical grid. ``scipy.ndimage.zoom``
    is avoided on purpose: with its default ``grid_mode=False`` the corner-to-corner
    extent is preserved, so the effective spacing does not match the affine we write.
    Linear interpolation is used for continuous volumes and nearest-neighbor for
    labels.
    """
    import nibabel as nib
    from nibabel.processing import resample_to_output

    target = _as_xyz(target_spacing_mm, "target_spacing_mm")
    order = 0 if is_label else 1
    resampled = resample_to_output(
        image, voxel_sizes=target, order=order, mode="nearest"
    )
    if is_label:
        data = (np.asanyarray(resampled.dataobj) > 0.5).astype(np.float64)
        resampled = nib.Nifti1Image(data, resampled.affine, resampled.header)
    return resampled


def resample_image_to_reference(
    image: Any,
    reference: Any,
    *,
    is_label: bool = False,
) -> Any:
    """Resample a NIfTI image onto the grid (shape + affine) of ``reference``."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    order = 0 if is_label else 1
    resampled = resample_from_to(
        image,
        (reference.shape, reference.affine),
        order=order,
        mode="nearest",
    )
    if is_label:
        data = (np.asanyarray(resampled.dataobj) > 0.5).astype(np.float64)
        resampled = nib.Nifti1Image(data, resampled.affine, resampled.header)
    return resampled


def compute_body_crop_box(
    ct_data: NDArray[np.generic],
    *,
    threshold_hu: float = -300.0,
    margin_voxels: int = 4,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute an axis-aligned crop box covering the body on CT.

    Voxels with HU greater than `threshold_hu` are considered body/foreground.
    Returns ((x0,x1),(y0,y1),(z0,z1)) as half-open slices in NIfTI array order.
    """
    data = _validated_volume(ct_data, "CT data")
    if not np.isfinite(threshold_hu):
        raise ValueError("threshold_hu must be finite.")
    if not isinstance(margin_voxels, int) or margin_voxels < 0:
        raise ValueError("margin_voxels must be a non-negative integer.")

    mask = data > threshold_hu
    if not np.any(mask):
        # Fallback: keep the whole volume rather than failing on edge cases.
        return tuple((0, int(size)) for size in data.shape)  # type: ignore[return-value]

    coords = np.argwhere(mask)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    mins = np.maximum(mins - margin_voxels, 0)
    maxs = np.minimum(maxs + margin_voxels, np.array(data.shape, dtype=int))
    return tuple((int(lo), int(hi)) for lo, hi in zip(mins, maxs))  # type: ignore[return-value]


def crop_to_box(
    data: NDArray[np.generic],
    box: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> FloatArray:
    """Crop a 3D volume to a box returned by `compute_body_crop_box`."""
    values = np.asarray(data)
    if values.ndim != 3:
        raise ValueError(f"Volume must be 3D; got {values.ndim} dimensions.")
    (x0, x1), (y0, y1), (z0, z1) = box
    shape = values.shape
    for axis, (lo, hi) in enumerate(box):
        if not (0 <= lo < hi <= shape[axis]):
            raise ValueError(f"Invalid crop box {box} for shape {shape}.")
    cropped = values[x0:x1, y0:y1, z0:z1]
    return np.asarray(cropped, dtype=np.float64)


def crop_affine(
    affine: NDArray[np.generic],
    box: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> np.ndarray:
    """Shift a NIfTI affine so it matches a cropped volume."""
    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4):
        raise ValueError("affine must be a 4x4 matrix.")
    origin_shift = np.array([box[0][0], box[1][0], box[2][0], 1.0], dtype=np.float64)
    new_affine = aff.copy()
    new_affine[:3, 3] = (aff @ origin_shift)[:3]
    return new_affine


def preprocess_study(
    ct_path: Path,
    pet_path: Path,
    mask_path: Path,
    output_dir: Path,
    *,
    target_spacing_mm: float | tuple[float, float, float] = 3.0,
    body_threshold_hu: float = -300.0,
    margin_voxels: int = 4,
    pet_lower_percentile: float = 1.0,
    pet_upper_percentile: float = 99.0,
) -> dict[str, Path]:
    """Preprocess a PET/CT/mask study into the contract layout.

    Inputs are expected to be on the same grid (e.g. CTres/SUV/SEG from the dataset).
    Outputs (in `output_dir`): `ct.nii.gz`, `pet.nii.gz`, `mask.nii.gz`, `suv.nii.gz`.

    Geometry/CT (T13): resample PET/CT/mask to isotropic spacing, body-crop on CT,
    then clip/scale CT to [-1, 1]. PET intensity normalization (T12) is applied to the
    resampled/cropped SUV so `pet.nii.gz` is model-ready while `suv.nii.gz` preserves
    the original SUV values for metrics.
    """
    try:
        import nibabel as nib
    except ImportError as error:
        raise ImportError("Study preprocessing requires nibabel.") from error

    ct_path = Path(ct_path)
    pet_path = Path(pet_path)
    mask_path = Path(mask_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ct_img = nib.as_closest_canonical(nib.load(str(ct_path)))
    pet_img = nib.as_closest_canonical(nib.load(str(pet_path)))
    mask_img = nib.as_closest_canonical(nib.load(str(mask_path)))

    ct = _validated_volume(np.asanyarray(ct_img.dataobj), "CT")
    pet = _validated_volume(np.asanyarray(pet_img.dataobj), "PET/SUV")
    mask = np.asarray(np.asanyarray(mask_img.dataobj))
    if mask.ndim != 3:
        raise ValueError(f"Mask must be 3D; got {mask.ndim} dimensions.")
    if not (ct.shape == pet.shape == mask.shape):
        raise ValueError(
            f"PET/CT/mask shapes must match; got ct={ct.shape}, pet={pet.shape}, mask={mask.shape}."
        )
    if not (
        np.allclose(ct_img.affine, pet_img.affine, atol=1e-3)
        and np.allclose(ct_img.affine, mask_img.affine, atol=1e-3)
    ):
        raise ValueError("PET/CT/mask affines must match (same grid).")

    target = _as_xyz(target_spacing_mm, "target_spacing_mm")

    # 1) Resample CT onto an explicit isotropic physical grid, then align PET/mask.
    ct_ref = resample_image_to_spacing(ct_img, target, is_label=False)
    pet_ref = resample_image_to_reference(pet_img, ct_ref, is_label=False)
    mask_ref = resample_image_to_reference(mask_img, ct_ref, is_label=True)
    ct_r = _validated_volume(np.asanyarray(ct_ref.dataobj), "CT")
    pet_r = _validated_volume(np.asanyarray(pet_ref.dataobj), "PET/SUV")
    mask_r = np.asanyarray(mask_ref.dataobj)

    # 2) Body crop based on resampled CT (before scaling, HU range).
    box = compute_body_crop_box(ct_r, threshold_hu=body_threshold_hu, margin_voxels=margin_voxels)
    ct_c = crop_to_box(ct_r, box)
    suv_c = crop_to_box(pet_r, box)
    mask_c = (crop_to_box(mask_r, box) > 0.5).astype(np.float64)
    affine_c = crop_affine(ct_ref.affine, box)

    # 3) CT HU clip + scale; PET log1p + robust scaling (SUV preserved separately).
    ct_out = clip_and_scale_ct(ct_c)
    pet_out = robust_scale(
        apply_log1p(suv_c),
        lower_percentile=pet_lower_percentile,
        upper_percentile=pet_upper_percentile,
    )

    out: dict[str, Path] = {}
    outputs = {
        "ct.nii.gz": (ct_out, np.float32),
        "pet.nii.gz": (pet_out, np.float32),
        "suv.nii.gz": (suv_c, np.float32),
        "mask.nii.gz": (mask_c.astype(np.uint8), np.uint8),
    }
    for name, (arr, dtype) in outputs.items():
        path = output_dir / name
        img = nib.Nifti1Image(np.asarray(arr, dtype=dtype), affine_c)
        img.header.set_zooms(target)
        img.set_data_dtype(dtype)
        nib.save(img, str(path))
        out[name] = path
    return out


def main() -> None:
    """Run PET preprocessing from the command line or demonstrate it on dummy data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Input PET NIfTI path")
    parser.add_argument("--pet-output", type=Path, help="Output normalized PET NIfTI")
    parser.add_argument("--suv-output", type=Path, help="Output original SUV NIfTI")
    parser.add_argument(
        "--is-suv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Declare input already in SUV units (default: true)",
    )
    parser.add_argument("--patient-weight-kg", type=float)
    parser.add_argument("--injected-dose-bq", type=float)
    parser.add_argument("--elapsed-seconds", type=float, default=0.0)
    parser.add_argument(
        "--half-life-seconds",
        type=float,
        default=FLUORINE_18_HALF_LIFE_SECONDS,
    )
    args = parser.parse_args()

    if args.input is None:
        import nibabel as nib

        with tempfile.TemporaryDirectory() as temp_dir:
            demo_dir = Path(temp_dir)
            input_path = demo_dir / "dummy_pet.nii.gz"
            nib.save(
                nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)),
                str(input_path),
            )
            outputs = preprocess_pet(
                input_path,
                demo_dir / "pet.nii.gz",
                demo_dir / "suv.nii.gz",
                is_suv=True,
            )
            print(f"Dummy outputs: {outputs[0]} and {outputs[1]}")
        return

    if args.pet_output is None or args.suv_output is None:
        parser.error("--pet-output and --suv-output are required when input is provided.")
    outputs = preprocess_pet(
        args.input,
        args.pet_output,
        args.suv_output,
        is_suv=args.is_suv,
        patient_weight_kg=args.patient_weight_kg,
        injected_dose_bq=args.injected_dose_bq,
        elapsed_seconds=args.elapsed_seconds,
        half_life_seconds=args.half_life_seconds,
    )
    print(f"Preprocessed PET: {outputs[0]}")
    print(f"Original SUV: {outputs[1]}")


if __name__ == "__main__":
    main()
