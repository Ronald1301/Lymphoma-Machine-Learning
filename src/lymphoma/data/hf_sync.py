"""Resume and validation helpers for the T07 Hugging Face upload.

The Kaggle notebook downloads/converts/uploads the sample in resumable batches.
All the logic that decides *which* patients are done, and whether a converted
study/manifest is usable, lives here so it can be tested without network access.

Completeness rules:
- A patient is uploaded only when at least one study directory under
  ``raw/<patient_id>/`` contains PET (``SUV.nii.gz`` or ``PET.nii.gz``), CT
  (``CTres.nii.gz``) and mask (``SEG.nii.gz``).
- A row of ``data/manifest.csv`` is **not** proof of a finished upload. The
  manifest is only a metrics source; resume decisions use the file listing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

PET_FILENAMES = ("SUV.nii.gz", "PET.nii.gz")
CT_FILENAMES = ("CTres.nii.gz",)
MASK_FILENAMES = ("SEG.nii.gz",)
MANIFEST_PATH_COLUMNS = ("pet_path", "ct_path", "mask_path")
HF_RAW_PREFIX = "raw/"
MANIFEST_RAW_PREFIX = "data/raw/"


def _raw_study_parts(path: str) -> tuple[str, str, str] | None:
    """Split ``raw/<patient>/<study>/<file>`` into its identifiers."""
    parts = [part for part in str(path).replace("\\", "/").split("/") if part]
    if len(parts) < 4 or parts[0] != "raw":
        return None
    return parts[1], parts[2], parts[-1]


def _contains_any(names: set[str], candidates: Sequence[str]) -> bool:
    return any(name in names for name in candidates)


def patients_with_complete_uploads(files: Iterable[str]) -> set[str]:
    """Return the patient IDs with at least one complete study in ``files``.

    ``files`` is a Hugging Face repository listing (paths such as
    ``raw/P001/STUDY/SUV.nii.gz``). Partial uploads (for example SEG but no PET)
    do not count as complete.
    """
    per_patient: dict[str, dict[str, set[str]]] = {}
    for path in files:
        parsed = _raw_study_parts(path)
        if parsed is None:
            continue
        patient_id, study_id, filename = parsed
        per_patient.setdefault(patient_id, {}).setdefault(study_id, set()).add(filename)

    complete: set[str] = set()
    for patient_id, studies in per_patient.items():
        for filenames in studies.values():
            if (
                _contains_any(filenames, PET_FILENAMES)
                and _contains_any(filenames, CT_FILENAMES)
                and _contains_any(filenames, MASK_FILENAMES)
            ):
                complete.add(patient_id)
                break
    return complete


def pending_patients(
    sample_patient_ids: Iterable[str],
    files: Iterable[str],
) -> list[str]:
    """Return the sample patients that still need to be downloaded.

    A patient is pending unless the repository listing proves a complete upload.
    A row in ``manifest.csv`` never counts as proof of completeness.
    """
    complete = patients_with_complete_uploads(files)
    return [str(pid) for pid in sample_patient_ids if str(pid) not in complete]


def _first_existing(study_dir: Path, filenames: Sequence[str], label: str) -> Path:
    for filename in filenames:
        candidate = study_dir / filename
        if candidate.is_file():
            return candidate
    expected = " o ".join(filenames)
    raise FileNotFoundError(f"{study_dir}: falta {label} ({expected})")


def validate_study_dir(study_dir: Path) -> dict[str, Path]:
    """Validate one converted study directory and return its three volumes.

    Checks that PET (SUV or PET), CT and SEG exist, load with nibabel, share the
    same shape and that the mask is integer-valued.
    """
    import nibabel as nib

    study_dir = Path(study_dir)
    paths = {
        "pet": _first_existing(study_dir, PET_FILENAMES, "PET"),
        "ct": _first_existing(study_dir, CT_FILENAMES, "CT"),
        "mask": _first_existing(study_dir, MASK_FILENAMES, "máscara"),
    }

    shapes: dict[str, tuple[int, ...]] = {}
    for label, path in paths.items():
        image = nib.load(str(path))
        shapes[label] = tuple(int(size) for size in image.shape)
        if label == "mask":
            data = np.asanyarray(image.dataobj)
            if not np.allclose(data, np.rint(data), atol=1e-6):
                raise ValueError(f"{path}: la máscara debe ser entera")

    if len(set(shapes.values())) != 1:
        detail = ", ".join(f"{label}={shape}" for label, shape in shapes.items())
        raise ValueError(f"{study_dir}: PET/CT/máscara no comparten forma ({detail})")
    return paths


def validate_converted_batch(
    raw_dir: Path,
    patient_ids: Iterable[str],
) -> dict[str, Path]:
    """Validate every converted patient in a batch.

    Returns ``{patient_id: study_dir}``. Raises ``ValueError`` listing every
    problem so a partial conversion is never uploaded silently.
    """
    raw_dir = Path(raw_dir)
    valid: dict[str, Path] = {}
    problems: list[str] = []

    for patient_id in patient_ids:
        patient_id = str(patient_id)
        patient_dir = raw_dir / patient_id
        studies = (
            sorted(path for path in patient_dir.glob("*") if path.is_dir())
            if patient_dir.is_dir()
            else []
        )
        if not studies:
            problems.append(f"{patient_id}: sin carpeta de estudio")
            continue
        for study_dir in studies:
            try:
                validate_study_dir(study_dir)
            except (FileNotFoundError, ValueError) as error:
                problems.append(f"{patient_id}/{study_dir.name}: {error}")
            else:
                valid[patient_id] = study_dir

    if problems:
        raise ValueError("Estudios convertidos inválidos:\n" + "\n".join(problems))
    return valid


def manifest_path_to_hf(path: str) -> str:
    """Map a manifest path (``data/raw/...``) to a repo path (``raw/...``)."""
    text = str(path).strip().replace("\\", "/")
    if text.startswith(MANIFEST_RAW_PREFIX):
        return text[len("data/") :]
    return text


def validate_manifest(
    manifest: Mapping[str, object] | object,
    files: Iterable[str],
) -> None:
    """Check that PET, CT and mask paths are set and present in the repo.

    ``manifest`` is a pandas DataFrame (or any object exposing ``columns`` and
    ``iterrows``). ``files`` is the HF repository listing.
    """
    available = {str(path) for path in files}
    columns = set(getattr(manifest, "columns", []))
    required = {"study_id", *MANIFEST_PATH_COLUMNS}
    missing_columns = required - columns
    if missing_columns:
        raise ValueError(f"Manifiesto sin columnas: {sorted(missing_columns)}")

    problems: list[str] = []
    for _, row in manifest.iterrows():  # type: ignore[attr-defined]
        study_id = str(row["study_id"])
        for column in MANIFEST_PATH_COLUMNS:
            value = row[column]
            text = "" if value is None else str(value).strip()
            if text == "" or text.lower() == "nan":
                problems.append(f"{study_id}: {column} vacío")
                continue
            hf_path = manifest_path_to_hf(text)
            if hf_path not in available:
                problems.append(f"{study_id}: {column}={text} no está en HF ({hf_path})")
        if len(problems) >= 50:
            problems.append("... (más problemas omitidos)")
            break

    if problems:
        raise ValueError("Manifiesto inválido:\n" + "\n".join(problems))
