import torch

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


def _center_of_mass(image, threshold=0.5):
    coordinates = torch.nonzero(image[0] > threshold, as_tuple=False).float()
    return coordinates.mean(dim=0)


def _bounding_box(image):
    coordinates = torch.nonzero(image[0] > 0.5, as_tuple=False)
    return torch.stack((coordinates.min(dim=0).values, coordinates.max(dim=0).values))


def test_spatial_transform_is_shared_by_scalar_pet_ct_and_mask(tmp_path):
    config_path = _write_config(
        tmp_path,
        flip=0,
        degrees=15,
        rotation=1,
        pet_scale=(1, 1),
        noise=0,
    )
    mask = torch.zeros((1, 64, 64, 64), dtype=torch.uint8)
    mask[0, 10:34, 18:25, 30:38] = 1
    mask[0, 25:34, 25:42, 30:38] = 1
    pet = mask.float()
    ct = pet * 2
    original_center = _center_of_mass(mask)

    transform = build_augmentation_transform(config_path)
    transform.set_random_state(seed=13)
    transformed = transform({"pet": pet, "ct": ct, "mask": mask.float()})

    pet_aug, ct_aug, mask_aug = (
        transformed["pet"],
        transformed["ct"],
        transformed["mask"],
    )
    assert pet_aug.shape == ct_aug.shape == mask_aug.shape == pet.shape
    assert not torch.equal(pet_aug, pet)
    assert torch.allclose(
        _center_of_mass(pet_aug),
        _center_of_mass(ct_aug, threshold=1.0),
        atol=1.5,
    )
    assert torch.allclose(_center_of_mass(pet_aug), _center_of_mass(mask_aug), atol=1.5)
    assert not torch.allclose(_center_of_mass(mask_aug), original_center)
    assert torch.all(
        (_bounding_box(pet_aug) - _bounding_box(mask_aug)).abs() <= 1
    )
    assert set(mask_aug.unique().tolist()) <= {0.0, 1.0}
    assert ((pet_aug > 0) & (pet_aug < 1)).any()


def test_intensity_transforms_target_only_the_configured_images(tmp_path):
    pet = torch.ones((1, 32, 32, 32))
    ct = torch.full_like(pet, 2)
    mask = torch.zeros_like(pet)
    mask[0, 10:20, 10:20, 10:20] = 1

    scale_only_config = _write_config(
        tmp_path,
        flip=0,
        degrees=0,
        rotation=0,
        pet_scale=(1.1, 1.1),
        noise=0,
    )
    pet_scaled, ct_unscaled, mask_unchanged = augment_volumes(
        pet, ct, mask, config_path=scale_only_config
    )
    assert torch.allclose(pet_scaled, pet * 1.1, atol=1e-3)
    assert torch.equal(ct_unscaled, ct)
    assert torch.equal(mask_unchanged, mask)

    noise_config = _write_config(
        tmp_path,
        flip=0,
        degrees=0,
        rotation=0,
        pet_scale=(1, 1),
        noise=0.01,
    )
    pet_noisy, ct_noisy, mask_unchanged = augment_volumes(
        pet, ct, mask, config_path=noise_config
    )
    assert not torch.equal(pet_noisy, pet)
    assert not torch.equal(ct_noisy, ct)
    assert torch.equal(mask_unchanged, mask)


def test_mask_uses_nearest_neighbor_labels_after_rotation(tmp_path):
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
    transform = build_augmentation_transform(config_path)
    transform.set_random_state(seed=13)

    mask_aug = transform(
        {"pet": mask.float(), "ct": mask.float(), "mask": mask.float()}
    )["mask"]

    assert set(mask_aug.unique().tolist()) <= {0.0, 1.0}
    assert mask_aug.sum() > 0


def test_default_config_is_loaded():
    config = load_augmentation_config()

    assert config.flip_probability == 0.5
    assert config.rotation_degrees == 15
    assert config.rotation_probability == 0.5
    assert config.pet_scale_range == (0.9, 1.1)
    assert config.noise_std == 0.01
