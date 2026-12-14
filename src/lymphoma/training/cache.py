"""Save and restore model checkpoints for individual cross-validation folds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


def _fold_directory(fold: int, cache_dir: str | Path) -> Path:
    """Return the cache directory for one fold."""
    return Path(cache_dir) / f"fold_{fold}"


def save_fold_cache(
    fold: int,
    model: nn.Module,
    optimizer: Optimizer,
    metrics: dict[str, Any],
    cache_dir: str = "cache",
) -> None:
    """Save model, optimizer, and metrics for a cross-validation fold."""
    fold_dir = _fold_directory(fold, cache_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), fold_dir / "model.pt")
    torch.save(optimizer.state_dict(), fold_dir / "optimizer.pt")
    with (fold_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
        metrics_file.write("\n")


def load_fold_cache(
    fold: int,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    cache_dir: str = "cache",
) -> dict[str, Any] | None:
    """Load a fold's model and optional optimizer state, returning its metrics."""
    fold_dir = _fold_directory(fold, cache_dir)
    model_state = torch.load(
        fold_dir / "model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(model_state)

    if optimizer is not None:
        optimizer_state = torch.load(
            fold_dir / "optimizer.pt",
            map_location="cpu",
            weights_only=True,
        )
        optimizer.load_state_dict(optimizer_state)

    metrics_path = fold_dir / "metrics.json"
    if not metrics_path.is_file():
        return None

    with metrics_path.open(encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    if not isinstance(metrics, dict):
        raise ValueError(f"Expected a JSON object in {metrics_path}.")
    return metrics


def is_fold_cached(fold: int, cache_dir: str = "cache") -> bool:
    """Return whether the model checkpoint for a fold exists."""
    return (_fold_directory(fold, cache_dir) / "model.pt").is_file()


def get_cached_folds(cache_dir: str = "cache") -> list[int]:
    """Return sorted fold numbers that have a model checkpoint."""
    cache_path = Path(cache_dir)
    folds: list[int] = []
    for model_path in cache_path.glob("fold_*/model.pt"):
        suffix = model_path.parent.name.removeprefix("fold_")
        if suffix.isdecimal():
            folds.append(int(suffix))
    return sorted(set(folds))


if __name__ == "__main__":
    example_model = nn.Linear(4, 2)
    example_optimizer = torch.optim.Adam(example_model.parameters(), lr=1e-3)
    save_fold_cache(
        0,
        example_model,
        example_optimizer,
        {"loss": 0.25, "dice": 0.8},
    )
    loaded_metrics = load_fold_cache(0, example_model, example_optimizer)
    print(f"Loaded fold 0 metrics: {loaded_metrics}")
