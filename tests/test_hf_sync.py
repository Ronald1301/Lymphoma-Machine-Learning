from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lymphoma.data.hf_sync import (
    manifest_path_to_hf,
    patients_with_complete_uploads,
    pending_patients,
    validate_converted_batch,
    validate_manifest,
    validate_study_dir,
)


def _save(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(data), np.diag([3.0, 3.0, 3.0, 1.0]))
    nib.save(image, str(path))


def _study_files(patient: str, study: str, *, pet="SUV", ct=True, mask=True) -> list[str]:
    files = []
    if pet:
        files.append(f"raw/{patient}/{study}/{pet}.nii.gz")
    if ct:
        files.append(f"raw/{patient}/{study}/CTres.nii.gz")
    if mask:
        files.append(f"raw/{patient}/{study}/SEG.nii.gz")
    return files


def test_complete_upload_requires_pet_ct_and_mask():
    files = [
        *_study_files("P001", "S1"),
        *_study_files("P002", "S1", mask=False),
        *_study_files("P003", "S1", ct=False),
        *_study_files("P004", "S1", pet=None),
        *_study_files("P005", "S1", pet="PET"),
    ]

    assert patients_with_complete_uploads(files) == {"P001", "P005"}


def test_complete_upload_ignores_non_raw_paths_and_deep_study_dirs():
    files = [
        "manifests/P001.csv",
        "sample_ids.csv",
        "raw/P001/S1/SUV.nii.gz",
        "raw/P001/S1/CTres.nii.gz",
        "raw/P001/S1/SEG.nii.gz",
        "raw/P002/S1/preview.png",
    ]

    assert patients_with_complete_uploads(files) == {"P001"}


def test_partial_upload_is_not_complete_even_if_one_study_is_complete():
    files = [
        *_study_files("P001", "S1"),
        *_study_files("P002", "S1", mask=False),
    ]

    assert patients_with_complete_uploads(files) == {"P001"}


def test_pending_patients_keeps_partial_uploads_as_pending():
    files = _study_files("P001", "S1", mask=False)

    pending = pending_patients(["P001", "P002"], files)

    assert pending == ["P001", "P002"]


def test_pending_patients_excludes_only_complete_uploads():
    files = _study_files("P002", "S1")

    assert pending_patients(["P001", "P002", "P003"], files) == ["P001", "P003"]


def test_validate_study_dir_accepts_aligned_integer_mask(tmp_path: Path):
    study = tmp_path / "raw" / "P001" / "S1"
    shape = (4, 5, 6)
    _save(study / "SUV.nii.gz", np.ones(shape, dtype=np.float32))
    _save(study / "CTres.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(study / "SEG.nii.gz", np.zeros(shape, dtype=np.uint8))

    paths = validate_study_dir(study)

    assert paths["pet"].name == "SUV.nii.gz"
    assert paths["ct"].name == "CTres.nii.gz"
    assert paths["mask"].name == "SEG.nii.gz"


def test_validate_study_dir_accepts_pet_variant(tmp_path: Path):
    study = tmp_path / "raw" / "P001" / "S1"
    shape = (2, 2, 2)
    _save(study / "PET.nii.gz", np.ones(shape, dtype=np.float32))
    _save(study / "CTres.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(study / "SEG.nii.gz", np.zeros(shape, dtype=np.uint8))

    assert validate_study_dir(study)["pet"].name == "PET.nii.gz"


def test_validate_study_dir_rejects_missing_pet(tmp_path: Path):
    study = tmp_path / "raw" / "P001" / "S1"
    shape = (2, 2, 2)
    _save(study / "CTres.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(study / "SEG.nii.gz", np.zeros(shape, dtype=np.uint8))

    with pytest.raises(FileNotFoundError, match="PET"):
        validate_study_dir(study)


def test_validate_study_dir_rejects_mismatched_shapes(tmp_path: Path):
    study = tmp_path / "raw" / "P001" / "S1"
    _save(study / "SUV.nii.gz", np.ones((4, 4, 4), dtype=np.float32))
    _save(study / "CTres.nii.gz", np.zeros((4, 4, 5), dtype=np.float32))
    _save(study / "SEG.nii.gz", np.zeros((4, 4, 4), dtype=np.uint8))

    with pytest.raises(ValueError, match="no comparten forma"):
        validate_study_dir(study)


def test_validate_study_dir_rejects_non_integer_mask(tmp_path: Path):
    study = tmp_path / "raw" / "P001" / "S1"
    shape = (2, 2, 2)
    mask = np.zeros(shape, dtype=np.float32)
    mask[0, 0, 0] = 0.5
    _save(study / "SUV.nii.gz", np.ones(shape, dtype=np.float32))
    _save(study / "CTres.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(study / "SEG.nii.gz", mask)

    with pytest.raises(ValueError, match="entera"):
        validate_study_dir(study)


def test_validate_converted_batch_reports_every_problem(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    shape = (2, 2, 2)

    good = raw_dir / "P001" / "S1"
    _save(good / "SUV.nii.gz", np.ones(shape, dtype=np.float32))
    _save(good / "CTres.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(good / "SEG.nii.gz", np.zeros(shape, dtype=np.uint8))

    partial = raw_dir / "P002" / "S1"
    _save(partial / "SEG.nii.gz", np.zeros(shape, dtype=np.uint8))

    with pytest.raises(ValueError) as excinfo:
        validate_converted_batch(raw_dir, ["P001", "P002", "P003"])

    message = str(excinfo.value)
    assert "P002" in message
    assert "P003" in message
    assert "P001" not in message


def test_validate_converted_batch_returns_valid_patients(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    shape = (2, 2, 2)
    study = raw_dir / "P001" / "S1"
    _save(study / "SUV.nii.gz", np.ones(shape, dtype=np.float32))
    _save(study / "CTres.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(study / "SEG.nii.gz", np.zeros(shape, dtype=np.uint8))

    validated = validate_converted_batch(raw_dir, ["P001"])

    assert validated == {"P001": study}


def test_manifest_path_to_hf_maps_data_raw_prefix():
    assert manifest_path_to_hf("data/raw/P001/S1/SUV.nii.gz") == "raw/P001/S1/SUV.nii.gz"
    assert manifest_path_to_hf("raw/P001/S1/SUV.nii.gz") == "raw/P001/S1/SUV.nii.gz"


def _manifest_frame(rows: list[dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["patient_id", "study_id", "pet_path", "ct_path", "mask_path"],
    )


def test_validate_manifest_accepts_present_paths():
    files = set(_study_files("P001", "S1"))
    manifest = _manifest_frame(
        [
            {
                "patient_id": "P001",
                "study_id": "S1",
                "pet_path": "data/raw/P001/S1/SUV.nii.gz",
                "ct_path": "data/raw/P001/S1/CTres.nii.gz",
                "mask_path": "data/raw/P001/S1/SEG.nii.gz",
            }
        ]
    )

    validate_manifest(manifest, files)


def test_validate_manifest_rejects_empty_and_missing_paths():
    files = set(_study_files("P001", "S1"))
    manifest = _manifest_frame(
        [
            {
                "patient_id": "P001",
                "study_id": "S1",
                "pet_path": "",
                "ct_path": "data/raw/P001/S1/CTres.nii.gz",
                "mask_path": "data/raw/P001/S1/SEG.nii.gz",
            },
            {
                "patient_id": "P002",
                "study_id": "S2",
                "pet_path": "data/raw/P002/S2/SUV.nii.gz",
                "ct_path": "data/raw/P002/S2/CTres.nii.gz",
                "mask_path": "data/raw/P002/S2/SEG.nii.gz",
            },
        ]
    )

    with pytest.raises(ValueError) as excinfo:
        validate_manifest(manifest, files)

    message = str(excinfo.value)
    assert "S1: pet_path vacío" in message
    assert "S2: pet_path" in message


def test_validate_manifest_requires_columns():
    manifest = pd.DataFrame([{"study_id": "S1"}])

    with pytest.raises(ValueError, match="sin columnas"):
        validate_manifest(manifest, [])
