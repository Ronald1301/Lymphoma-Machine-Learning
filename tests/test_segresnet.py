"""Tests for the experiment-configured SegResNet factory."""

import pytest
import torch

from lymphoma.models.segresnet import build_segresnet


@pytest.fixture
def model_config() -> dict[str, object]:
    return {
        "spatial_dims": 3,
        "init_filters": 8,
        "in_channels": 2,
        "out_channels": 1,
        "blocks_down": [1, 1, 1, 1],
        "blocks_up": [1, 1, 1],
        "dropout_prob": None,
    }


def test_build_pet_ct_segresnet(model_config: dict[str, object]) -> None:
    model = build_segresnet(model_config, modalities=("pet", "ct"))
    prediction = model(torch.zeros((1, 2, 32, 32, 32)))
    assert prediction.shape == (1, 1, 32, 32, 32)


def test_build_pet_only_segresnet(model_config: dict[str, object]) -> None:
    model_config["in_channels"] = 1
    model = build_segresnet(model_config, modalities=("pet",))
    prediction = model(torch.zeros((1, 1, 32, 32, 32)))
    assert prediction.shape == (1, 1, 32, 32, 32)


def test_rejects_channel_mismatch(model_config: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="does not match"):
        build_segresnet(model_config, modalities=("pet",))
