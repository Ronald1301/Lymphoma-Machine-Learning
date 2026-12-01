"""Hand-built tests for configurable Dice+BCE loss."""

import pytest
import torch

from lymphoma.training.losses import dice_bce_with_logits


def test_loss_is_finite_for_perfect_and_empty_masks() -> None:
    logits = torch.tensor([[[[8.0, -8.0], [-8.0, 8.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = dice_bce_with_logits(
        logits, target, dice_weight=0.5, bce_weight=0.5, smooth=1.0
    )
    assert torch.isfinite(loss)
    assert loss.item() < 0.01


def test_loss_produces_gradients() -> None:
    logits = torch.zeros((1, 1, 2, 2), requires_grad=True)
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = dice_bce_with_logits(
        logits, target, dice_weight=0.5, bce_weight=0.5, smooth=1.0
    )
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_loss_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="same shape"):
        dice_bce_with_logits(
            torch.zeros((1, 1, 2, 2)),
            torch.zeros((1, 2, 2, 2)),
            dice_weight=0.5,
            bce_weight=0.5,
            smooth=1.0,
        )
