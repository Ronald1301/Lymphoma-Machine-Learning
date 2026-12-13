"""Hand-built tests for the configurable Dice+BCE loss."""

import math
from pathlib import Path

import pytest
import torch
import yaml

from lymphoma.training.losses import build_loss, dice_bce_with_logits

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_loss_is_small_for_a_perfect_prediction() -> None:
    logits = torch.tensor([[[[8.0, -8.0], [-8.0, 8.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = dice_bce_with_logits(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() < 0.01


def test_loss_matches_hand_calculation() -> None:
    # p = 0.5 everywhere: intersection 1, sum(p) = 2, sum(t) = 2 -> Dice = 3/5, Dice loss = 0.4.
    # BCE with p = 0.5 is ln 2, so the total is 0.5 * 0.4 + 0.5 * ln 2 = 0.5466.
    logits = torch.zeros((1, 1, 2, 2))
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = dice_bce_with_logits(logits, target)
    assert loss.item() == pytest.approx(0.5 * 0.4 + 0.5 * math.log(2), abs=1e-6)


def test_empty_mask_is_finite_and_penalises_false_positives() -> None:
    target = torch.zeros((1, 1, 4, 4))
    quiet = dice_bce_with_logits(torch.full((1, 1, 4, 4), -12.0), target)
    noisy = dice_bce_with_logits(torch.full((1, 1, 4, 4), 4.0), target)
    assert torch.isfinite(quiet) and torch.isfinite(noisy)
    assert quiet.item() < 1e-3
    assert noisy.item() > quiet.item()


def test_batch_dice_differs_from_per_patch_dice_on_a_mixed_batch() -> None:
    # One patch with lesion and one empty patch, p = 0.5 everywhere (4 voxels each).
    # Per patch: Dice loss 0.4 and 2/3, mean 0.5333. Whole batch: 1 - 3/7 = 0.5714.
    logits = torch.zeros((2, 4))
    target = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    per_patch = dice_bce_with_logits(logits, target, dice_weight=1.0, bce_weight=0.0)
    batch = dice_bce_with_logits(
        logits, target, dice_weight=1.0, bce_weight=0.0, batch_dice=True
    )
    assert per_patch.item() == pytest.approx((0.4 + 2 / 3) / 2, abs=1e-6)
    assert batch.item() == pytest.approx(4 / 7, abs=1e-6)


def test_loss_produces_gradients() -> None:
    logits = torch.zeros((1, 1, 2, 2), requires_grad=True)
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = dice_bce_with_logits(logits, target)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_boolean_and_integer_targets_match_float_targets() -> None:
    logits = torch.randn((2, 1, 3, 3), generator=torch.Generator().manual_seed(0))
    target = torch.tensor([[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]] * 2)
    expected = dice_bce_with_logits(logits, target.float())
    assert dice_bce_with_logits(logits, target).item() == pytest.approx(expected.item())
    assert dice_bce_with_logits(logits, target.bool()).item() == pytest.approx(expected.item())


def test_half_precision_logits_are_computed_in_float32() -> None:
    logits = torch.randn((2, 1, 8, 8), generator=torch.Generator().manual_seed(1))
    target = (torch.rand((2, 1, 8, 8), generator=torch.Generator().manual_seed(2)) > 0.7).float()
    reference = dice_bce_with_logits(logits, target)
    half = dice_bce_with_logits(logits.to(torch.bfloat16), target)
    assert torch.isfinite(half)
    assert half.item() == pytest.approx(reference.item(), abs=2e-2)


def test_loss_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="same shape"):
        dice_bce_with_logits(torch.zeros((1, 1, 2, 2)), torch.zeros((1, 2, 2, 2)))


def test_loss_rejects_invalid_arguments() -> None:
    logits = torch.zeros((1, 1, 2, 2))
    target = torch.zeros((1, 1, 2, 2))
    with pytest.raises(ValueError, match="batch and spatial"):
        dice_bce_with_logits(torch.zeros(4), torch.zeros(4))
    with pytest.raises(TypeError, match="floating-point"):
        dice_bce_with_logits(logits.long(), target)
    with pytest.raises(ValueError, match="weights"):
        dice_bce_with_logits(logits, target, dice_weight=0.0, bce_weight=0.0)
    with pytest.raises(ValueError, match="smooth"):
        dice_bce_with_logits(logits, target, smooth=0.0)


def test_value_checks_are_opt_in() -> None:
    logits = torch.zeros((1, 1, 2, 2))
    bad_target = torch.full((1, 1, 2, 2), 2.0)
    with pytest.raises(ValueError, match="within"):
        dice_bce_with_logits(logits, bad_target, check_values=True)
    nan_logits = torch.full((1, 1, 2, 2), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        dice_bce_with_logits(nan_logits, torch.zeros((1, 1, 2, 2)), check_values=True)


def test_build_loss_matches_direct_call() -> None:
    logits = torch.randn((2, 1, 4, 4), generator=torch.Generator().manual_seed(3))
    target = (torch.rand((2, 1, 4, 4), generator=torch.Generator().manual_seed(4)) > 0.5).float()
    loss_fn = build_loss({"dice": 0.3, "bce": 0.7, "smooth": 2.0, "batch_dice": True})
    expected = dice_bce_with_logits(
        logits, target, dice_weight=0.3, bce_weight=0.7, smooth=2.0, batch_dice=True
    )
    assert loss_fn(logits, target).item() == pytest.approx(expected.item())


def test_build_loss_rejects_unknown_missing_or_invalid_keys() -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_loss({"dice": 0.5, "bce": 0.5, "dise": 1.0})
    with pytest.raises(ValueError, match="missing"):
        build_loss({"dice": 0.5})
    with pytest.raises(ValueError, match="weights"):
        build_loss({"dice": -1.0, "bce": 0.5})


@pytest.mark.parametrize("name", ["baseline_petct", "baseline_petonly"])
def test_experiment_configs_build_a_loss(name: str) -> None:
    config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    loss_fn = build_loss(config["training"]["loss"])
    logits = torch.zeros((1, 1, 2, 2))
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    assert torch.isfinite(loss_fn(logits, target))


def test_petct_and_petonly_use_the_same_loss() -> None:
    # H1 compares PET+CT with PET-only under the same budget: the loss must not differ.
    losses = [
        yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))["training"]["loss"]
        for name in ("baseline_petct", "baseline_petonly")
    ]
    assert losses[0] == losses[1]
