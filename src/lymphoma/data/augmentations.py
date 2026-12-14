"""Joint PET/CT/segmentation augmentations implemented with MONAI."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import torch
from monai.transforms import (
    Compose,
    RandFlipd,
    RandGaussianNoised,
    RandRotated,
    RandScaleIntensityd,
)
from torch import Tensor
import yaml


@dataclass(frozen=True)
class AugmentationConfig:
    """Experimental augmentation parameters loaded from YAML."""

    flip_probability: float
    rotation_degrees: float
    rotation_probability: float
    pet_scale_range: tuple[float, float]
    noise_std: float


def load_augmentation_config(
    config_path: Path | None = None,
) -> AugmentationConfig:
    """Load and validate augmentation parameters from a YAML config."""
    if config_path is None:
        config_path = (
            Path(__file__).resolve().parents[3] / "configs" / "augmentations.yaml"
        )
    with Path(config_path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or not isinstance(config.get("augmentation"), dict):
        raise ValueError("Augmentation YAML must contain an 'augmentation' mapping.")

    augmentation = config["augmentation"]
    required = {
        "flip_probability",
        "rotation_degrees",
        "rotation_probability",
        "pet_scale_range",
        "noise_std",
    }
    missing = required.difference(augmentation)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Augmentation config is missing values: {names}")

    numeric_fields = (
        "flip_probability",
        "rotation_degrees",
        "rotation_probability",
        "noise_std",
    )
    for field in numeric_fields:
        value = augmentation[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Augmentation value '{field}' must be numeric.")
        if not math.isfinite(value):
            raise ValueError(f"Augmentation value '{field}' must be finite.")

    flip_probability = float(augmentation["flip_probability"])
    rotation_probability = float(augmentation["rotation_probability"])
    rotation_degrees = float(augmentation["rotation_degrees"])
    pet_scale_range = augmentation["pet_scale_range"]
    noise_std = float(augmentation["noise_std"])
    if not 0 <= flip_probability <= 1 or not 0 <= rotation_probability <= 1:
        raise ValueError("Augmentation probabilities must be in [0, 1].")
    if rotation_degrees < 0:
        raise ValueError("Rotation degrees must be non-negative.")
    if (
        not isinstance(pet_scale_range, (list, tuple))
        or len(pet_scale_range) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in pet_scale_range
        )
        or pet_scale_range[0] <= 0
        or pet_scale_range[0] > pet_scale_range[1]
    ):
        raise ValueError("PET scale range must contain two positive ordered values.")
    if noise_std < 0:
        raise ValueError("Gaussian noise standard deviation must be non-negative.")
    return AugmentationConfig(
        flip_probability=flip_probability,
        rotation_degrees=rotation_degrees,
        rotation_probability=rotation_probability,
        pet_scale_range=(
            float(pet_scale_range[0]),
            float(pet_scale_range[1]),
        ),
        noise_std=noise_std,
    )


def build_augmentation_transform(
    config_path: Path | None = None,
    *,
    modalities: Sequence[str] = ("pet", "ct"),
) -> Compose:
    """Build one dictionary transform with shared spatial parameters.

    PET/CT use linear interpolation for rotation; the mask uses nearest-neighbor.
    Intensity transforms target PET for scale and the available images for noise.
    """
    config = load_augmentation_config(config_path)
    image_keys = tuple(str(key).lower() for key in modalities)
    if "pet" not in image_keys or set(image_keys) - {"pet", "ct"}:
        raise ValueError("modalities must contain 'pet' and may contain 'ct'.")
    spatial_keys = (*image_keys, "mask")
    rotation_range = math.radians(config.rotation_degrees)
    transforms = [
        *(
            RandFlipd(
                keys=spatial_keys,
                prob=config.flip_probability,
                spatial_axis=axis,
            )
            for axis in (0, 1, 2)
        ),
        RandRotated(
            keys=spatial_keys,
            range_x=rotation_range,
            range_y=rotation_range,
            range_z=rotation_range,
            prob=config.rotation_probability,
            mode=tuple(
                "bilinear" if key != "mask" else "nearest" for key in spatial_keys
            ),
        ),
        RandScaleIntensityd(
            keys=("pet",),
            factors=(
                config.pet_scale_range[0] - 1.0,
                config.pet_scale_range[1] - 1.0,
            ),
            prob=1.0,
        ),
        RandGaussianNoised(
            keys=image_keys,
            mean=0.0,
            std=config.noise_std,
            prob=1.0,
        ),
    ]
    return Compose(transforms)


def augment_volumes(
    pet: Tensor,
    ct: Tensor,
    mask: Tensor,
    *,
    config_path: Path | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply configured MONAI transforms to aligned [C, D, H, W] volumes."""
    if pet.ndim != 4 or pet.shape != ct.shape or pet.shape != mask.shape:
        raise ValueError("PET, CT, and mask must have the same [C, D, H, W] shape.")

    transformed = build_augmentation_transform(config_path)(
        {
            "pet": pet.clone(),
            "ct": ct.clone(),
            "mask": mask.clone(),
        }
    )
    return transformed["pet"], transformed["ct"], transformed["mask"]
