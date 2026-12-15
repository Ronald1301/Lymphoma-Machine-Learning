"""Tests for the experiment-configured SegResNet factory."""

from pathlib import Path

import pytest
import torch
import yaml

from lymphoma.models.segresnet import build_segresnet

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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


def _model_from_experiment(name: str) -> torch.nn.Module:
    config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    return build_segresnet(config["model"], modalities=tuple(config["data"]["modalities"]))


def test_petct_and_petonly_differ_only_in_the_input_layer() -> None:
    # T17 criterion: same capacity except the input layer. The only layer that changes is
    # the first 3x3x3 convolution (16 filters), which has one extra input channel:
    # 3 * 3 * 3 * 16 = 432 extra weights in the PET+CT model.
    petct = _model_from_experiment("baseline_petct")
    petonly = _model_from_experiment("baseline_petonly")
    shapes_petct = {name: tuple(t.shape) for name, t in petct.state_dict().items()}
    shapes_petonly = {name: tuple(t.shape) for name, t in petonly.state_dict().items()}
    assert shapes_petct.keys() == shapes_petonly.keys()
    changed = {name for name in shapes_petct if shapes_petct[name] != shapes_petonly[name]}
    assert changed == {"convInit.conv.weight"}
    assert shapes_petct["convInit.conv.weight"] == (16, 2, 3, 3, 3)
    assert shapes_petonly["convInit.conv.weight"] == (16, 1, 3, 3, 3)
    extra = sum(p.numel() for p in petct.parameters()) - sum(p.numel() for p in petonly.parameters())
    assert extra == 27 * 16
