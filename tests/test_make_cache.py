import csv

import nibabel as nib
import numpy as np

from lymphoma.data.make_cache import make_cache


def _save_nifti(path, data, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def test_cache_pet_has_signal_inside_segmentation(tmp_path):
    shape = (16, 16, 16)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    mask = np.zeros(shape, dtype=np.uint8)
    mask[5:11, 5:11, 5:11] = 1
    pet = np.full(shape, 0.5, dtype=np.float32)
    pet[mask > 0] = 10.0
    ct = np.full(shape, -500.0, dtype=np.float32)

    pet_path = tmp_path / "input" / "pet.nii.gz"
    ct_path = tmp_path / "input" / "ct.nii.gz"
    mask_path = tmp_path / "input" / "mask.nii.gz"
    _save_nifti(pet_path, pet, affine)
    _save_nifti(ct_path, ct, affine)
    _save_nifti(mask_path, mask, affine)

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "subject_id",
                "study_id",
                "pet_path",
                "ct_path",
                "mask_path",
                "suv_available",
                "include",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "subject_id": "P001",
                "study_id": "S001",
                "pet_path": str(pet_path),
                "ct_path": str(ct_path),
                "mask_path": str(mask_path),
                "suv_available": "true",
                "include": "true",
            }
        )

    output_dir = tmp_path / "cache"
    counts = make_cache(manifest_path, output_dir)

    assert counts["created"] == 1
    with np.load(output_dir / "P001.npz") as cached:
        cached_mask = cached["mask"] > 0
        pet_mean_in_mask = float(cached["pet"][cached_mask].mean())

    assert cached_mask.any()
    assert pet_mean_in_mask > 0
    assert not np.isclose(pet_mean_in_mask, 0.0)
