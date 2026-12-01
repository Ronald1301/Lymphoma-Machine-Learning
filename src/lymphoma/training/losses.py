"""Configurable segmentation losses."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def dice_bce_with_logits(
    logits: Tensor,
    target: Tensor,
    *,
    dice_weight: float,
    bce_weight: float,
    smooth: float,
) -> Tensor:
    """Return weighted soft Dice and BCE loss for binary segmentation logits."""
    if logits.shape != target.shape:
        raise ValueError("logits and target must have the same shape.")
    if logits.ndim < 2:
        raise ValueError("logits and target must include batch and spatial dimensions.")
    if not logits.is_floating_point() or not target.is_floating_point():
        raise TypeError("logits and target must use floating-point tensors.")
    if not torch.isfinite(logits).all() or not torch.isfinite(target).all():
        raise ValueError("logits and target must contain only finite values.")
    if torch.any((target < 0) | (target > 1)):
        raise ValueError("target values must be within [0, 1].")
    if dice_weight < 0 or bce_weight < 0 or dice_weight + bce_weight <= 0:
        raise ValueError("Loss weights must be non-negative and not both zero.")
    if smooth <= 0:
        raise ValueError("smooth must be positive.")

    probabilities = torch.sigmoid(logits).flatten(start_dim=1)
    target_flat = target.flatten(start_dim=1)
    intersection = (probabilities * target_flat).sum(dim=1)
    denominator = probabilities.sum(dim=1) + target_flat.sum(dim=1)
    dice_loss = 1 - ((2 * intersection + smooth) / (denominator + smooth))
    bce_loss = F.binary_cross_entropy_with_logits(logits, target)
    return dice_weight * dice_loss.mean() + bce_weight * bce_loss
