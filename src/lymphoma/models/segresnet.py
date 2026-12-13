"""Factory for the compact 3D SegResNet variants used in the project."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from monai.networks.nets import SegResNet


def build_segresnet(model_config: Mapping[str, Any], *, modalities: tuple[str, ...]) -> SegResNet:
    """Build SegResNet from experiment configuration and selected modalities."""
    if not modalities:
        raise ValueError("At least one input modality must be selected.")
    if len(set(modalities)) != len(modalities):
        raise ValueError("Input modalities must be unique.")
    if any(modality not in {"pet", "ct"} for modality in modalities):
        raise ValueError("Supported input modalities are 'pet' and 'ct'.")

    expected_channels = len(modalities)
    configured_channels = model_config.get("in_channels")
    if configured_channels != expected_channels:
        raise ValueError(
            f"model.in_channels={configured_channels!r} does not match "
            f"{expected_channels} selected modalities."
        )

    return SegResNet(
        spatial_dims=model_config["spatial_dims"],
        init_filters=model_config["init_filters"],
        in_channels=expected_channels,
        out_channels=model_config["out_channels"],
        blocks_down=tuple(model_config["blocks_down"]),
        blocks_up=tuple(model_config["blocks_up"]),
        dropout_prob=model_config.get("dropout_prob"),
    )
