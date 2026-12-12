from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from lymphoma.data.preprocess import (
    apply_log1p,
    clip_and_scale_ct,
    compute_body_crop_box,
    convert_to_suv,
    crop_affine,
    crop_to_box,
    load_preprocess_config,
    preprocess_pet,
    preprocess_study,
    resample_image_to_reference,
    resample_image_to_spacing,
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


def _world_centroid(image) -> np.ndarray:
    center = ndimage.center_of_mass(np.asanyarray(image.dataobj))
    return (image.affine @ np.array([*center, 1.0]))[:3]


def test_resample_image_to_spacing_uses_exact_isotropic_grid():
    shape = (10, 20, 40)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    volume = np.zeros(shape, dtype=np.float32)
    volume[2:5, 4:10, 8:20] = 1.0
    image = nib.Nifti1Image(volume, affine)

    resampled = resample_image_to_spacing(image, target_spacing_mm=4.0)
    resampled_mask = resample_image_to_spacing(image, target_spacing_mm=4.0, is_label=True)

    assert np.allclose(resampled.header.get_zooms()[:3], (4.0, 4.0, 4.0))
    assert np.allclose(resampled_mask.header.get_zooms()[:3], (4.0, 4.0, 4.0))
    assert resampled.shape == resampled_mask.shape
    assert set(np.unique(np.asanyarray(resampled_mask.dataobj))).issubset({0.0, 1.0})
    assert np.asanyarray(resampled_mask.dataobj).sum() > 0


def test_resample_image_to_spacing_preserves_physical_landmark():
    shape = (12, 16, 20)
    affine = np.diag([2.0, 2.5, 3.5, 1.0])
    affine[:3, 3] = [-20.0, -30.0, 40.0]
    data = np.zeros(shape, dtype=np.float32)
    data[3, 7, 11:14] = 1000.0
    image = nib.Nifti1Image(data, affine)

    resampled = resample_image_to_spacing(image, target_spacing_mm=3.0)

    assert np.allclose(resampled.header.get_zooms()[:3], (3.0, 3.0, 3.0))
    # El centroide físico no debe desplazarse más de medio vóxel de 3 mm.
    assert np.linalg.norm(_world_centroid(resampled) - _world_centroid(image)) <= 1.5


def test_resample_image_to_reference_aligns_pet_and_mask_to_ct():
    shape = (12, 16, 20)
    affine = np.diag([2.0, 2.5, 3.5, 1.0])
    affine[:3, 3] = [-20.0, -30.0, 40.0]
    ct = np.zeros(shape, dtype=np.float32)
    ct[2:10, 4:12, 5:15] = 0.0
    pet = np.zeros(shape, dtype=np.float32)
    pet[4:7, 7:10, 9:12] = 5.0
    mask = np.zeros(shape, dtype=np.uint8)
    mask[4:7, 7:10, 9:12] = 1

    ct_img = nib.Nifti1Image(ct, affine)
    pet_img = nib.Nifti1Image(pet, affine)
    mask_img = nib.Nifti1Image(mask, affine)

    reference = resample_image_to_spacing(ct_img, target_spacing_mm=3.0)
    pet_r = resample_image_to_reference(pet_img, reference)
    mask_r = resample_image_to_reference(mask_img, reference, is_label=True)

    assert pet_r.shape == mask_r.shape == reference.shape
    assert np.allclose(pet_r.affine, reference.affine)
    assert np.allclose(mask_r.affine, reference.affine)
    assert np.linalg.norm(_world_centroid(pet_r) - _world_centroid(pet_img)) <= 1.5

    mask_data = np.asanyarray(mask_r.dataobj)
    assert set(np.unique(mask_data)).issubset({0.0, 1.0})
    assert mask_data.sum() > 0
    hotspot = np.unravel_index(
        np.argmax(np.asanyarray(pet_r.dataobj)), pet_r.shape
    )
    assert mask_data[hotspot] > 0


def test_load_preprocess_config_reads_yaml_and_fills_defaults(tmp_path):
    path = tmp_path / "preprocess.yaml"
    path.write_text(
        "preprocessing:\n  target_spacing_mm: 2.5\n  margin_voxels: 2\n",
        encoding="utf-8",
    )

    config = load_preprocess_config(path)

    assert config["target_spacing_mm"] == 2.5
    assert config["margin_voxels"] == 2
    assert config["body_threshold_hu"] == -300.0


def test_load_preprocess_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "preprocess.yaml"
    path.write_text("preprocessing:\n  banana: 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown preprocessing keys"):
        load_preprocess_config(path)


def test_repository_preprocess_config_matches_contract():
    root = Path(__file__).resolve().parents[1]
    config = load_preprocess_config(root / "configs" / "preprocess.yaml")

    assert config == {
        "target_spacing_mm": 3.0,
        "body_threshold_hu": -300.0,
        "margin_voxels": 4,
        "pet_lower_percentile": 1.0,
        "pet_upper_percentile": 99.0,
    }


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
    # El recorte debe ser menor que el volumen remuestreado completo (~17^3).
    assert all(s <= 17 for s in ct_img.shape)
    assert all(s < 32 for s in ct_img.shape)
