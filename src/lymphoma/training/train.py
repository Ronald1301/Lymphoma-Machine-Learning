"""Training loop with AMP, validation, checkpointing, and resume (T18).

The best checkpoint is selected by a validation score defined in config:
Dice minus FPV/FNV penalties (mL). The training loss is logged but never used
for model selection.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from itertools import chain, islice, repeat
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from torch.amp import GradScaler, autocast

from lymphoma.data.dataset import build_dataloaders_from_config
from lymphoma.models.segresnet import build_segresnet
from lymphoma.training.losses import build_loss
from lymphoma.utils import DEFAULT_SEED, set_seed

DEFAULT_SELECTION = {
    "metric": "dice_minus_volume_penalty",
    "fpv_penalty_per_ml": 0.001,
    "fnv_penalty_per_ml": 0.001,
}
TRAIN_LOG_FIELDS = [
    "epoch",
    "train_loss",
    "val_dice",
    "val_fpv_ml",
    "val_fnv_ml",
    "val_score",
    "is_best",
    "lr",
]


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment config."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping.")
    return config


def _repo_root(repo_root: Path | None = None) -> Path:
    return Path(repo_root) if repo_root is not None else Path.cwd()


def resolve_device(requested: str | None = None) -> torch.device:
    """Pick the training device, preferring CUDA when available."""
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _as_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _selection_config(config: Mapping[str, Any]) -> dict[str, Any]:
    training = config.get("training", {})
    raw = training.get("selection", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("training.selection must be a mapping.")
    unknown = set(raw) - set(DEFAULT_SELECTION)
    if unknown:
        raise ValueError(f"training.selection has unknown keys: {sorted(unknown)}")
    selection = dict(DEFAULT_SELECTION)
    selection.update(raw)
    if selection["metric"] != "dice_minus_volume_penalty":
        raise ValueError("training.selection.metric must be 'dice_minus_volume_penalty'.")
    selection["fpv_penalty_per_ml"] = _as_float(
        selection["fpv_penalty_per_ml"], "training.selection.fpv_penalty_per_ml"
    )
    selection["fnv_penalty_per_ml"] = _as_float(
        selection["fnv_penalty_per_ml"], "training.selection.fnv_penalty_per_ml"
    )
    if selection["fpv_penalty_per_ml"] < 0 or selection["fnv_penalty_per_ml"] < 0:
        raise ValueError("Selection penalties must be non-negative.")
    return selection


def selection_score(
    *,
    dice: float,
    fpv_ml: float,
    fnv_ml: float,
    fpv_penalty_per_ml: float,
    fnv_penalty_per_ml: float,
) -> float:
    """Higher is better. Defined before training and stored in config/checkpoints."""
    score = float(dice) - fpv_penalty_per_ml * float(fpv_ml) - fnv_penalty_per_ml * float(fnv_ml)
    if not math.isfinite(score):
        return -math.inf
    return score


def _voxel_volume_ml(affine: torch.Tensor) -> float:
    matrix = affine.detach().cpu().to(torch.float64)
    if matrix.ndim == 3:
        matrix = matrix[0]
    if matrix.shape != (4, 4):
        return 1.0
    spacing = torch.linalg.norm(matrix[:3, :3], dim=0)
    volume_mm3 = float(torch.prod(spacing).item())
    return volume_mm3 / 1000.0


def _binary_dice(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.bool()
    target = target.bool()
    intersection = float((pred & target).sum().item())
    total = float(pred.sum().item() + target.sum().item())
    if total == 0:
        return float("nan")
    return 2.0 * intersection / total


def _volume_errors_ml(pred: torch.Tensor, target: torch.Tensor, voxel_ml: float) -> tuple[float, float]:
    pred = pred.bool()
    target = target.bool()
    fp = float((pred & (~target)).sum().item()) * voxel_ml
    fn = float(((~pred) & target).sum().item()) * voxel_ml
    return fp, fn


def _prepare_batch(batch: Mapping[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, Any]:
    image = batch["image"].to(device=device)
    mask = batch["mask"].to(device=device)
    # MONAI MetaTensor carries affine; keep it for FPV/FNV volume metrics.
    affine = None
    if hasattr(mask, "affine"):
        affine = mask.affine
    if affine is None:
        meta = batch.get("mask_meta_dict", {})
        if isinstance(meta, Mapping):
            affine = meta.get("affine", None)
    if affine is None:
        affine = batch.get("affine", None)
    return image, mask, affine


def _extract_affine(affine: Any, index: int) -> torch.Tensor:
    if affine is None:
        return torch.eye(4)
    if isinstance(affine, torch.Tensor):
        if affine.ndim == 3:
            return affine[index]
        if affine.ndim == 2:
            return affine
    if isinstance(affine, (list, tuple)) and affine:
        item = affine[index] if len(affine) > index else affine[0]
        if isinstance(item, torch.Tensor):
            return item
    return torch.eye(4)


def build_optimizer(model: torch.nn.Module, training_cfg: Mapping[str, Any]) -> torch.optim.Optimizer:
    name = str(training_cfg.get("optimizer", "adamw")).lower()
    if name != "adamw":
        raise ValueError("T18 baseline requires optimizer=adamw.")
    lr = _as_float(training_cfg.get("lr", 1e-4), "training.lr")
    weight_decay = _as_float(training_cfg.get("weight_decay", 1e-5), "training.weight_decay")
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" and torch.cuda.is_available() else [],
    }
    return state


def _restore_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.cpu().to(dtype=torch.uint8)
        torch.set_rng_state(torch_state)
    cuda_state = state.get("cuda", [])
    if device.type == "cuda" and torch.cuda.is_available() and cuda_state:
        # map_location can move these tensors to CUDA, but generators expect CPU bytes.
        torch.cuda.set_rng_state_all([rng.cpu().to(dtype=torch.uint8) for rng in cuda_state])


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_train_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in TRAIN_LOG_FIELDS})


@dataclass
class EpochResult:
    loss: float
    batches: int


def train_one_epoch(
    *,
    model: torch.nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    loss_fn: Any,
    device: torch.device,
    scaler: GradScaler,
    amp: bool,
) -> EpochResult:
    model.train()
    total = 0.0
    batches = 0
    optimizer.zero_grad(set_to_none=True)
    for batch in loader:
        image, mask, _ = _prepare_batch(batch, device)
        with autocast(device_type=device.type, enabled=amp):
            logits = model(image)
            loss = loss_fn(logits, mask)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        total += float(loss.detach().item())
        batches += 1
    mean_loss = total / batches if batches else float("nan")
    return EpochResult(loss=mean_loss, batches=batches)


@torch.no_grad()
def evaluate(
    *,
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
    amp: bool,
    roi_size: tuple[int, int, int],
    sw_batch_size: int,
    overlap: float,
    threshold: float,
    selection: Mapping[str, Any],
) -> dict[str, float]:
    model.eval()
    dice_values: list[float] = []
    fpv_values: list[float] = []
    fnv_values: list[float] = []
    for batch in loader:
        image, mask, affine = _prepare_batch(batch, device)
        with autocast(device_type=device.type, enabled=amp):
            logits = sliding_window_inference(
                image,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=overlap,
                mode="gaussian",
            )
        probs = torch.sigmoid(logits.float())
        pred = probs > float(threshold)
        target = mask > 0.5
        batch_size = pred.shape[0]
        for idx in range(batch_size):
            item_pred = pred[idx, 0]
            item_target = target[idx, 0]
            dice = _binary_dice(item_pred, item_target)
            if not math.isnan(dice):
                dice_values.append(dice)
            voxel_ml = _voxel_volume_ml(_extract_affine(affine, idx))
            fpv_ml, fnv_ml = _volume_errors_ml(item_pred, item_target, voxel_ml)
            fpv_values.append(fpv_ml)
            fnv_values.append(fnv_ml)

    mean_dice = float(np.mean(dice_values)) if dice_values else float("nan")
    mean_fpv = float(np.mean(fpv_values)) if fpv_values else 0.0
    mean_fnv = float(np.mean(fnv_values)) if fnv_values else 0.0
    score = selection_score(
        dice=mean_dice,
        fpv_ml=mean_fpv,
        fnv_ml=mean_fnv,
        fpv_penalty_per_ml=float(selection["fpv_penalty_per_ml"]),
        fnv_penalty_per_ml=float(selection["fnv_penalty_per_ml"]),
    )
    return {
        "val_dice": mean_dice,
        "val_fpv_ml": mean_fpv,
        "val_fnv_ml": mean_fnv,
        "val_score": score,
        "n_cases": float(len(fpv_values)),
        "n_dice_cases": float(len(dice_values)),
    }


def _checkpoint_payload(
    *,
    config: Mapping[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    epoch: int,
    best_score: float,
    best_epoch: int,
    epochs_without_improvement: int,
    selection: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "config": dict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_score": best_score,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "selection": dict(selection),
        "rng_state": _capture_rng_state(device),
    }


def run_training(config: Mapping[str, Any], *, repo_root: Path | None = None, device: str | None = None) -> dict[str, Any]:
    """Run training/validation with resume support.

    Returns a small summary dict; full history is written to ``train_log.csv``.
    """
    root = _repo_root(repo_root)
    cfg = dict(config)
    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    output_cfg = cfg.get("output", {})
    inference_cfg = cfg.get("inference", {})

    fold = data_cfg.get("fold", None)
    if fold is None:
        raise ValueError("data.fold must be set (0-4) before training.")

    seed = int(cfg.get("seed", DEFAULT_SEED))
    set_seed(seed)
    torch_device = resolve_device(device)
    if torch_device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    selection = _selection_config(cfg)
    checkpoint_dir = root / str(training_cfg.get("checkpoint_dir", f"checkpoints/{cfg.get('experiment', 'exp')}"))
    results_dir = root / str(output_cfg.get("results_dir", f"results/{cfg.get('experiment', 'exp')}"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    modalities = tuple(data_cfg.get("modalities", ["pet", "ct"]))
    model = build_segresnet(cfg["model"], modalities=modalities).to(torch_device)
    optimizer = build_optimizer(model, training_cfg)
    loss_fn = build_loss(training_cfg["loss"])
    amp = bool(training_cfg.get("amp", True)) and torch_device.type == "cuda"
    scaler = GradScaler(device=torch_device.type, enabled=amp)

    loaders = build_dataloaders_from_config(cfg, repo_root=root)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    batches_per_epoch = training_cfg.get("batches_per_epoch")
    optimizer_steps_per_epoch: list[int] = []
    optimizer_steps = 0
    if batches_per_epoch is not None:
        if type(batches_per_epoch) is not int or batches_per_epoch <= 0 or not len(train_loader):
            raise ValueError("batches_per_epoch requires a positive integer and a non-empty train loader.")
        loader_passes = math.ceil(batches_per_epoch / len(train_loader))

        def count_optimizer_step(*_: Any) -> None:
            nonlocal optimizer_steps
            optimizer_steps += 1

        optimizer.register_step_post_hook(count_optimizer_step)

    max_epochs = int(training_cfg.get("max_epochs", 250))
    val_every = int(training_cfg.get("val_every", 5))
    patience = int(training_cfg.get("early_stopping_patience", 25))
    if max_epochs <= 0 or val_every <= 0 or patience <= 0:
        raise ValueError("max_epochs, val_every and early_stopping_patience must be positive.")

    roi_size = tuple(int(v) for v in training_cfg.get("patch_size", [96, 96, 96]))
    sw_batch_size = int(training_cfg.get("sw_batch_size", 4))
    overlap = float(inference_cfg.get("overlap", 0.5))
    threshold = float(inference_cfg.get("threshold", 0.5))

    start_epoch = 1
    best_score = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    log_path = results_dir / "train_log.csv"

    resume = bool(training_cfg.get("resume", True))
    last_ckpt = checkpoint_dir / "last.pt"
    if resume and last_ckpt.exists():
        ckpt = load_checkpoint(last_ckpt, torch_device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -math.inf))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        if "rng_state" in ckpt:
            _restore_rng_state(ckpt["rng_state"], torch_device)
        if log_path.exists():
            with log_path.open("r", encoding="utf-8", newline="") as handle:
                history = list(csv.DictReader(handle))

    for epoch in range(start_epoch, max_epochs + 1):
        batches = train_loader
        if batches_per_epoch is not None:
            batches = islice(chain.from_iterable(repeat(train_loader, loader_passes)), batches_per_epoch)
            optimizer_steps = 0
        train_result = train_one_epoch(
            model=model,
            loader=batches,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=torch_device,
            scaler=scaler,
            amp=amp,
        )
        if batches_per_epoch is not None:
            optimizer_steps_per_epoch.append(optimizer_steps)
            print(f"Epoch {epoch}: {train_result.batches} batches, {optimizer_steps} optimizer updates", flush=True)

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": f"{train_result.loss:.8f}",
            "val_dice": "",
            "val_fpv_ml": "",
            "val_fnv_ml": "",
            "val_score": "",
            "is_best": "false",
            "lr": f"{optimizer.param_groups[0]['lr']:.8g}",
        }
        do_val = (epoch % val_every == 0) or (epoch == max_epochs)
        if do_val:
            metrics = evaluate(
                model=model,
                loader=val_loader,
                device=torch_device,
                amp=amp,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                overlap=overlap,
                threshold=threshold,
                selection=selection,
            )
            row["val_dice"] = f"{metrics['val_dice']:.8f}"
            row["val_fpv_ml"] = f"{metrics['val_fpv_ml']:.8f}"
            row["val_fnv_ml"] = f"{metrics['val_fnv_ml']:.8f}"
            row["val_score"] = f"{metrics['val_score']:.8f}"
            is_best = metrics["val_score"] > best_score
            row["is_best"] = "true" if is_best else "false"
            if is_best:
                best_score = float(metrics["val_score"])
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        else:
            is_best = False

        payload = _checkpoint_payload(
            config=cfg,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            best_score=best_score,
            best_epoch=best_epoch,
            epochs_without_improvement=epochs_without_improvement,
            selection=selection,
            device=torch_device,
        )
        save_checkpoint(checkpoint_dir / "last.pt", payload)
        if do_val and row["is_best"] == "true":
            save_checkpoint(checkpoint_dir / "best.pt", payload)
        history.append(row)
        _append_train_log(log_path, row)

        if do_val and epochs_without_improvement >= patience:
            break

    summary = {
        "experiment": cfg.get("experiment"),
        "fold": fold,
        "device": str(torch_device),
        "start_epoch": start_epoch,
        "last_epoch": int(history[-1]["epoch"]) if history else start_epoch - 1,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "selection": selection,
        "checkpoint_dir": str(checkpoint_dir),
        "train_log": str(log_path),
    }
    if batches_per_epoch is not None:
        summary["batches_per_epoch"] = batches_per_epoch
        summary["optimizer_steps_per_epoch"] = optimizer_steps_per_epoch
    _write_json(results_dir / "train_summary.json", summary)
    return summary
