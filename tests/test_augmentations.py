import torch
import torchio as tio

from lymphoma.data.augmentations import (
    augment_volumes,
    build_augmentation_transform,
    load_augmentation_config,
)


def _write_config(tmp_path, *, flip, degrees, rotation, pet_scale, noise):
    config_path = tmp_path / "augmentations.yaml"
    config_path.write_text(
        "augmentation:\n"
        f"  flip_probability: {flip}\n"
        f"  rotation_degrees: {degrees}\n"
        f"  rotation_probability: {rotation}\n"
        f"  pet_scale_range: [{pet_scale[0]}, {pet_scale[1]}]\n"
        f"  noise_std: {noise}\n",
        encoding="utf-8",
    )
    return config_path


def test_spatial_transform_is_identical_for_all_subject_images(tmp_path):
    torch.manual_seed(42)
    config_path = _write_config(
        tmp_path,
        flip=0,
        degrees=15,
        rotation=1,
        pet_scale=(1, 1),
        noise=0,
    )
    pattern = torch.zeros((1, 64, 64, 64), dtype=torch.uint8)
    pattern[0, 10:34, 18:25, 30:38] = 1
    pattern[0, 25:34, 25:42, 30:38] = 1
    subject = tio.Subject(
        pet=tio.LabelMap(tensor=pattern.clone()),
        ct=tio.LabelMap(tensor=pattern.clone()),
        mask=tio.LabelMap(tensor=pattern.clone()),
    )

    transformed = build_augmentation_transform(config_path)(subject)

    assert torch.equal(transformed.pet.data, transformed.ct.data)
    assert torch.equal(transformed.pet.data, transformed.mask.data)
    assert not torch.equal(transformed.mask.data, pattern)


def test_mask_uses_discrete_labels_after_rotation(tmp_path):
    torch.manual_seed(42)
    config_path = _write_config(
        tmp_path,
        flip=0,
        degrees=15,
        rotation=1,
        pet_scale=(1, 1),
        noise=0,
    )
    mask = torch.zeros((1, 64, 64, 64), dtype=torch.uint8)
    mask[0, 12:22, 23:35, 34:40] = 1

    _, _, mask_aug = augment_volumes(
        mask.float(), mask.float(), mask, config_path=config_path
    )

    assert torch.equal(mask_aug, mask_aug.round())
    assert set(mask_aug.unique().tolist()) <= {0, 1}


def test_intensity_augmentations_leave_mask_unchanged(tmp_path):
    config_path = _write_config(
        tmp_path,
        flip=0,
        degrees=15,
        rotation=0,
        pet_scale=(1.1, 1.1),
        noise=0.01,
    )
    pet = torch.ones((1, 32, 32, 32))
    ct = torch.full_like(pet, 2)
    mask = torch.zeros_like(pet, dtype=torch.uint8)
    mask[0, 10:20, 10:20, 10:20] = 1

    pet_aug, ct_aug, mask_aug = augment_volumes(
        pet, ct, mask, config_path=config_path
    )

    assert torch.equal(mask_aug, mask)
    assert not torch.equal(pet_aug, pet)
    assert not torch.equal(ct_aug, ct)


def test_default_config_is_loaded():
    config = load_augmentation_config()

    assert config.flip_probability == 0.5
    assert config.rotation_degrees == 15
    assert config.rotation_probability == 0.5
    assert config.pet_scale_range == (0.9, 1.1)
    assert config.noise_std == 0.01
