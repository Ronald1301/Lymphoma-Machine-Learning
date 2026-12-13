"""Joint PET/CT/segmentation augmentations for aligned 3D volumes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
import torchio as tio
import yaml
from torch import Tensor


@dataclass(frozen=True)
class AugmentationConfig:
    """Experimental augmentation parameters loaded from YAML."""

    flip_probability: float
    rotation_degrees: float
    rotation_probability: float
    pet_scale_range: tuple[float, float]
    noise_std: float


class RandomMultiply(tio.IntensityTransform):
    """Multiply included images by an independently sampled intensity factor."""

    def __init__(
        self,
        multiplication_range: tuple[float, float] = (0.9, 1.1),
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        if (
            len(multiplication_range) != 2
            or multiplication_range[0] <= 0
            or multiplication_range[0] > multiplication_range[1]
        ):
            raise ValueError(
                "multiplication_range must contain two ordered positive values."
            )
        self.multiplication_range = multiplication_range

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        """Scale only images selected by the transform's include/exclude filters."""
        for image in self.get_images(subject):
            factor = torch.empty(1).uniform_(*self.multiplication_range).item()
            image.set_data(image.data * factor)
        return subject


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
) -> tio.Compose:
    """Create joint spatial and modality-specific transforms from YAML values."""
    config = load_augmentation_config(config_path)
    return tio.Compose(
        [
            tio.RandomFlip(
                axes=(0, 1, 2),
                flip_probability=config.flip_probability,
            ),
            tio.RandomAffine(
                scales=1,
                degrees=config.rotation_degrees,
                translation=0,
                image_interpolation="linear",
                label_interpolation="nearest",
                p=config.rotation_probability,
            ),
            RandomMultiply(
                multiplication_range=config.pet_scale_range,
                include=("pet",),
            ),
            tio.RandomNoise(
                mean=0,
                std=(0, config.noise_std),
                include=("pet", "ct"),
            ),
        ]
    )


def augment_volumes(
    pet: Tensor,
    ct: Tensor,
    mask: Tensor,
    *,
    config_path: Path | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Augment aligned [C, D, H, W] PET, CT, and mask tensors together."""
    if pet.ndim != 4 or pet.shape != ct.shape or pet.shape != mask.shape:
        raise ValueError("PET, CT, and mask must have the same [C, D, H, W] shape.")

    subject = tio.Subject(
        pet=tio.ScalarImage(tensor=pet.clone()),
        ct=tio.ScalarImage(tensor=ct.clone()),
        mask=tio.LabelMap(tensor=mask.clone()),
    )
    transformed = build_augmentation_transform(config_path)(subject)
    return transformed.pet.data, transformed.ct.data, transformed.mask.data
