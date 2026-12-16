"""Configurable segmentation losses."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

_REQUIRED_LOSS_KEYS = {"dice", "bce"}
_OPTIONAL_LOSS_KEYS = {"smooth", "batch_dice"}


def dice_bce_with_logits(
    logits: Tensor,
    target: Tensor,
    *,
    dice_weight: float = 0.5,
    bce_weight: float = 0.5,
    smooth: float = 1.0,
    batch_dice: bool = False,
    check_values: bool = False,
) -> Tensor:
    """Return the weighted soft Dice and BCE loss for binary segmentation logits.

    ``logits`` and ``target`` have shape ``(batch, ...spatial)``. ``target`` may be
    boolean, integer or floating point; it is converted to the compute dtype.
    Half-precision logits are promoted to float32 so that the sums over a whole
    patch (about 900 000 voxels at 96^3) cannot overflow.

    ``batch_dice=False`` computes one Dice per patch and averages them. A patch
    without lesions then has a Dice loss close to 1 almost regardless of how
    good the prediction is (about 0.9998 with probability 0.0067 everywhere in a
    96^3 patch) and almost no gradient from the Dice term, so negative patches
    only train through the BCE term and the logged loss has a floor. With
    ``batch_dice=True`` one Dice is computed over the whole batch, so negative
    patches still count as false-positive mass in the denominator without
    flattening the loss. Which one is used is an experiment decision made
    before training; do not use the training loss itself to pick checkpoints.

    ``check_values=True`` also verifies that the inputs are finite and that the
    target lies in [0, 1]. These checks force a GPU to CPU synchronisation on
    every call, so they are off by default and meant for debugging.
    """
    if logits.shape != target.shape:
        raise ValueError("logits and target must have the same shape.")
    if logits.ndim < 2:
        raise ValueError("logits and target must include batch and spatial dimensions.")
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor.")
    if dice_weight < 0 or bce_weight < 0 or dice_weight + bce_weight <= 0:
        raise ValueError("Loss weights must be non-negative and not both zero.")
    if smooth <= 0:
        raise ValueError("smooth must be positive.")

    compute_dtype = (
        torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype
    )
    logits = logits.to(compute_dtype)
    target = target.to(compute_dtype)
    if check_values:
        if not torch.isfinite(logits).all() or not torch.isfinite(target).all():
            raise ValueError("logits and target must contain only finite values.")
        if torch.any((target < 0) | (target > 1)):
            raise ValueError("target values must be within [0, 1].")

    probabilities = torch.sigmoid(logits)
    if batch_dice:
        intersection = (probabilities * target).sum()
        denominator = probabilities.sum() + target.sum()
        dice_loss = 1 - ((2 * intersection + smooth) / (denominator + smooth))
    else:
        probabilities = probabilities.flatten(start_dim=1)
        target_flat = target.flatten(start_dim=1)
        intersection = (probabilities * target_flat).sum(dim=1)
        denominator = probabilities.sum(dim=1) + target_flat.sum(dim=1)
        dice_loss = (1 - ((2 * intersection + smooth) / (denominator + smooth))).mean()
    bce_loss = F.binary_cross_entropy_with_logits(logits, target)
    return dice_weight * dice_loss + bce_weight * bce_loss


def build_loss(loss_config: Mapping[str, Any]) -> Callable[[Tensor, Tensor], Tensor]:
    """Build the training loss from the ``training.loss`` block of an experiment YAML.

    Required keys are ``dice`` and ``bce`` (the weights). ``smooth`` and
    ``batch_dice`` are optional and default to 1.0 and ``False``. Unknown keys
    are rejected so that a typo cannot silently change an experiment.
    """
    keys = set(loss_config)
    missing = _REQUIRED_LOSS_KEYS - keys
    unknown = keys - _REQUIRED_LOSS_KEYS - _OPTIONAL_LOSS_KEYS
    if missing:
        raise ValueError(f"training.loss is missing keys: {sorted(missing)}.")
    if unknown:
        raise ValueError(f"training.loss has unknown keys: {sorted(unknown)}.")

    dice_weight = float(loss_config["dice"])
    bce_weight = float(loss_config["bce"])
    smooth = float(loss_config.get("smooth", 1.0))
    batch_dice = bool(loss_config.get("batch_dice", False))
    # Fail at build time, not at the first training step.
    dice_bce_with_logits(
        torch.zeros((1, 1, 1)),
        torch.zeros((1, 1, 1)),
        dice_weight=dice_weight,
        bce_weight=bce_weight,
        smooth=smooth,
        batch_dice=batch_dice,
    )

    def loss_fn(logits: Tensor, target: Tensor) -> Tensor:
        return dice_bce_with_logits(
            logits,
            target,
            dice_weight=dice_weight,
            bce_weight=bce_weight,
            smooth=smooth,
            batch_dice=batch_dice,
        )

    return loss_fn
