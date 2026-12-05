import nibabel as nib
import numpy as np

from lymphoma.data.preprocess import (
    apply_log1p,
    clip_and_scale_ct,
    compute_body_crop_box,
    convert_to_suv,
    crop_affine,
    crop_to_box,
    preprocess_pet,
    preprocess_study,
    resample_affine,
    resample_to_spacing,
    robust_scale,
)


def test_apply_log1p_returns_finite_values_for_skewed_pet():
    pet = np.ones((8, 8, 8), dtype=np.float32)
    pet[0, 0, 0] = 100_000

    transformed = apply_log1p(pet)

    assert np.isfinite(transformed).all()
    assert transformed[0, 0, 0] == np.log1p(100_000)
    assert transformed[1, 1, 1] == np.log1p(1)


def test_robust_scale_clips_percentile_outliers():
    values = np.arange(100, dtype=np.float64).reshape(10, 10, 1)
    values[0, 0, 0] = -1000
    values[-1, -1, 0] = 100_000

    scaled = robust_scale(values, lower_percentile=10, upper_percentile=90)

    assert np.isfinite(scaled).all()
    assert scaled.min() == 0
    assert scaled.max() == 1
    assert scaled[0, 0, 0] == 0
    assert scaled[-1, -1, 0] == 1
    assert np.all((scaled >= 0) & (scaled <= 1))


def test_convert_to_suv_uses_weight_and_decay_adjusted_dose():
    raw_pet = np.full((2, 2, 2), 100.0)

    suv = convert_to_suv(
        raw_pet,
        patient_weight_kg=70,
        injected_dose_bq=350_000_000,
        elapsed_seconds=60,
        half_life_seconds=120,
    )

    dose_at_scan = 350_000_000 * np.exp(-np.log(2) * 60 / 120)
    assert np.allclose(suv, 100 * 70_000 / dose_at_scan)


def test_preprocess_saves_original_suv_before_intensity_transforms(tmp_path):
    original_suv = np.ones((8, 8, 8), dtype=np.float32)
    original_suv[0, 0, 0] = 100_000
    affine = np.diag([2, 2, 2, 1])
    input_path = tmp_path / "source_pet.nii.gz"
    nib.save(nib.Nifti1Image(original_suv, affine), str(input_path))

    pet_path = tmp_path / "processed" / "pet.nii.gz"
    suv_path = tmp_path / "processed" / "suv.nii.gz"
    preprocess_pet(input_path, pet_path, suv_path, is_suv=True)

    saved_suv = nib.load(str(suv_path))
    saved_pet = nib.load(str(pet_path))
    assert np.array_equal(np.asanyarray(saved_suv.dataobj), original_suv)
    assert np.allclose(saved_suv.affine, affine)
    assert np.all((np.asanyarray(saved_pet.dataobj) >= 0) & (
        np.asanyarray(saved_pet.dataobj) <= 1
    ))


def test_preprocess_requires_conversion_metadata_for_raw_pet(tmp_path):
    input_path = tmp_path / "raw_pet.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4)), np.eye(4)), str(input_path))

    try:
        preprocess_pet(
            input_path,
            tmp_path / "pet.nii.gz",
            tmp_path / "suv.nii.gz",
            is_suv=False,
        )
    except ValueError as error:
        assert "patient_weight_kg and injected_dose_bq" in str(error)
    else:
        raise AssertionError("Raw PET without dose metadata should fail.")



def test_clip_and_scale_ct_clips_hu_and_maps_to_unit_range():
    ct = np.array([[[-2000.0, -1000.0, 0.0], [500.0, 1000.0, 2000.0], [0.0, 0.0, 0.0]]])

    scaled = clip_and_scale_ct(ct)

    assert scaled.shape == ct.shape
    assert np.isclose(scaled.min(), -1.0)
    assert np.isclose(scaled.max(), 1.0)
    assert np.isclose(scaled[0, 0, 0], -1.0)  # clipped at -1000 HU
    assert np.isclose(scaled[0, 0, 1], -1.0)  # -1000 HU
    assert np.isclose(scaled[0, 0, 2], 0.0)    # 0 HU
    assert np.isclose(scaled[0, 1, 0], 0.5)    # 500 HU
    assert np.isclose(scaled[0, 1, 1], 1.0)    # 1000 HU
    assert np.isclose(scaled[0, 1, 2], 1.0)    # clipped at 1000 HU


def test_resample_to_spacing_changes_shape_and_preserves_label_values():
    volume = np.zeros((10, 20, 40), dtype=np.float32)
    volume[2:5, 4:10, 8:20] = 1.0

    resampled_ct = resample_to_spacing(volume, source_spacing_mm=(2.0, 2.0, 2.0), target_spacing_mm=4.0)
    resampled_mask = resample_to_spacing(volume, source_spacing_mm=(2.0, 2.0, 2.0), target_spacing_mm=4.0, is_label=True)

    assert resampled_ct.shape == (5, 10, 20)
    assert resampled_mask.shape == (5, 10, 20)
    assert set(np.unique(resampled_mask)).issubset({0.0, 1.0})
    assert resampled_mask.sum() > 0


def test_compute_body_crop_box_removes_air_margin():
    ct = np.full((20, 30, 40), -1000.0, dtype=np.float32)
    ct[5:15, 8:22, 10:30] = 0.0  # body-like region

    box = compute_body_crop_box(ct, threshold_hu=-300.0, margin_voxels=2)
    cropped = crop_to_box(ct, box)

    assert cropped.shape == (14, 18, 24)  # body (10,14,20) + 2-voxel margin on each side
    assert (cropped > -300.0).any()
    # Ensure we removed most air-only planes.
    assert cropped.shape[0] < ct.shape[0]
    assert cropped.shape[1] < ct.shape[1]
    assert cropped.shape[2] < ct.shape[2]


def test_crop_affine_shifts_origin_by_box_start():
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-10.0, -20.0, -30.0]
    box = ((3, 9), (4, 10), (5, 11))

    new_affine = crop_affine(affine, box)

    expected_origin = affine @ np.array([3.0, 4.0, 5.0, 1.0])
    assert np.allclose(new_affine[:3, :3], affine[:3, :3])
    assert np.allclose(new_affine[:3, 3], expected_origin[:3])


def test_resample_affine_scales_spacing():
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [10.0, 20.0, 30.0]

    new_affine = resample_affine(affine, source_spacing_mm=(2.0, 2.0, 2.0), target_spacing_mm=3.0)

    assert np.allclose(np.diag(new_affine)[:3], [3.0, 3.0, 3.0])
    assert np.allclose(new_affine[:3, 3], [10.0, 20.0, 30.0])


def test_preprocess_study_outputs_aligned_resampled_cropped_files(tmp_path):
    shape = (32, 32, 32)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    ct = np.full(shape, -1000.0, dtype=np.float32)
    ct[8:24, 8:24, 8:24] = 0.0
    ct[10, 10, 10] = 500.0
    pet = np.zeros(shape, dtype=np.float32)
    pet[8:24, 8:24, 8:24] = 2.0
    mask = np.zeros(shape, dtype=np.uint8)
    mask[12:14, 12:14, 12:14] = 1

    ct_path = tmp_path / "CTres.nii.gz"
    pet_path = tmp_path / "SUV.nii.gz"
    mask_path = tmp_path / "SEG.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), str(ct_path))
    nib.save(nib.Nifti1Image(pet, affine), str(pet_path))
    nib.save(nib.Nifti1Image(mask, affine), str(mask_path))

    out = preprocess_study(
        ct_path,
        pet_path,
        mask_path,
        tmp_path / "processed",
        target_spacing_mm=4.0,
        margin_voxels=1,
    )

    expected = {"ct.nii.gz", "pet.nii.gz", "suv.nii.gz", "mask.nii.gz"}
    assert set(out.keys()) == expected
    for name in expected:
        assert out[name].is_file()

    ct_img = nib.load(str(out["ct.nii.gz"]))
    pet_img = nib.load(str(out["pet.nii.gz"]))
    suv_img = nib.load(str(out["suv.nii.gz"]))
    mask_img = nib.load(str(out["mask.nii.gz"]))

    assert ct_img.shape == pet_img.shape == suv_img.shape == mask_img.shape
    assert np.allclose(ct_img.affine, pet_img.affine)
    assert np.allclose(ct_img.affine, mask_img.affine)
    assert np.allclose(ct_img.header.get_zooms()[:3], (4.0, 4.0, 4.0))
    ct_data = np.asanyarray(ct_img.dataobj)
    assert ct_data.min() >= -1.0 and ct_data.max() <= 1.0
    mask_data = np.asanyarray(mask_img.dataobj)
    assert set(np.unique(mask_data)).issubset({0, 1})
    assert mask_data.sum() > 0
    # Cropped should be smaller than naive resample of full 32^3 at 4mm (16^3).
    assert all(s <= 16 for s in ct_img.shape)
