import csv
import json

import nibabel as nib
import numpy as np

from lymphoma.data.make_cache import make_cache


def _save_nifti(path, data, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def test_cache_uses_full_preprocessing_and_contract_layout(tmp_path):
    shape = (16, 16, 16)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    mask = np.zeros(shape, dtype=np.uint8)
    mask[5:11, 5:11, 5:11] = 1
    pet = np.full(shape, 0.5, dtype=np.float32)
    pet[mask > 0] = 10.0
    ct = np.full(shape, -500.0, dtype=np.float32)
    ct[4:12, 4:12, 4:12] = 100.0

    pet_path = tmp_path / "input" / "pet.nii.gz"
    ct_path = tmp_path / "input" / "ct.nii.gz"
    mask_path = tmp_path / "input" / "mask.nii.gz"
    _save_nifti(pet_path, pet, affine)
    _save_nifti(ct_path, ct, affine)
    _save_nifti(mask_path, mask, affine)
    config_path = tmp_path / "preprocess.yaml"
    config_path.write_text(
        "preprocessing:\n  target_spacing_mm: 3.0\n  body_threshold_hu: -300.0\n  margin_voxels: 4\n  pet_lower_percentile: 1.0\n  pet_upper_percentile: 99.0\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("patient_id", "study_id", "pet_path", "ct_path", "mask_path", "suv_available", "include"))
        writer.writeheader()
        writer.writerow({
            "patient_id": "P001", "study_id": "S001", "pet_path": str(pet_path),
            "ct_path": str(ct_path), "mask_path": str(mask_path), "suv_available": "true", "include": "true",
        })

    output_dir = tmp_path / "cache"
    counts = make_cache(manifest_path, output_dir, config_path)
    study_dir = output_dir / "S001"
    assert counts == {"created": 1, "cached": 0, "skipped": 0, "excluded": 0}
    assert {path.name for path in study_dir.iterdir()} == {"pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json"}

    images = {name: nib.load(str(study_dir / f"{name}.nii.gz")) for name in ("pet", "ct", "mask", "suv")}
    reference = images["pet"]
    for image in images.values():
        assert image.shape == reference.shape
        assert np.allclose(image.affine, reference.affine)
        assert np.allclose(image.header.get_zooms()[:3], (3.0, 3.0, 3.0))
    cached_mask = np.asanyarray(images["mask"].dataobj) > 0
    pet_data = np.asanyarray(images["pet"].dataobj)
    suv_data = np.asanyarray(images["suv"].dataobj)
    assert cached_mask.any()
    assert float(pet_data[cached_mask].mean()) > float(pet_data[~cached_mask].mean())
    assert float(suv_data[cached_mask].mean()) > float(suv_data[~cached_mask].mean())
    metadata = json.loads((study_dir / "meta.json").read_text(encoding="utf-8"))
    assert metadata["patient_id"] == "P001" and metadata["study_id"] == "S001"
    assert metadata["spacing_mm"] == [3.0, 3.0, 3.0]
    assert len(metadata["preprocessing_config_sha256"]) == 64

    assert make_cache(manifest_path, output_dir, config_path)["cached"] == 1
