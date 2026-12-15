"""Tests for per-fold training checkpoint persistence."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.optim import Adam

from lymphoma.training.cache import (
    get_cached_folds,
    is_fold_cached,
    load_fold_cache,
    save_fold_cache,
)


def _trained_model_and_optimizer() -> tuple[nn.Module, Adam]:
    model = nn.Linear(3, 1)
    optimizer = Adam(model.parameters(), lr=1e-3)
    loss = model(torch.ones(2, 3)).sum()
    loss.backward()
    optimizer.step()
    return model, optimizer


def test_save_and_load_fold_cache_restores_model_optimizer_and_metrics(tmp_path):
    model, optimizer = _trained_model_and_optimizer()
    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    metrics = {"loss": 0.25, "dice": 0.8}

    save_fold_cache(2, model, optimizer, metrics, cache_dir=str(tmp_path))

    fold_dir = tmp_path / "fold_2"
    assert (fold_dir / "model.pt").is_file()
    assert (fold_dir / "optimizer.pt").is_file()
    assert (fold_dir / "metrics.json").is_file()
    assert is_fold_cached(2, cache_dir=str(tmp_path))

    restored_model = nn.Linear(3, 1)
    restored_optimizer = Adam(restored_model.parameters(), lr=1e-3)
    restored_metrics = load_fold_cache(
        2,
        restored_model,
        restored_optimizer,
        cache_dir=str(tmp_path),
    )

    for key, expected_value in expected_model.items():
        assert torch.equal(restored_model.state_dict()[key], expected_value)
    assert restored_optimizer.state_dict()["param_groups"] == expected_optimizer["param_groups"]
    for parameter_id, expected_state in expected_optimizer["state"].items():
        actual_state = restored_optimizer.state_dict()["state"][parameter_id]
        assert actual_state.keys() == expected_state.keys()
        for key, expected_value in expected_state.items():
            if isinstance(expected_value, torch.Tensor):
                assert torch.equal(actual_state[key], expected_value)
            else:
                assert actual_state[key] == expected_value
    assert restored_metrics == metrics


def test_load_fold_cache_returns_none_when_metrics_are_missing(tmp_path):
    model, optimizer = _trained_model_and_optimizer()
    save_fold_cache(0, model, optimizer, {"loss": 0.5}, cache_dir=str(tmp_path))
    (tmp_path / "fold_0" / "metrics.json").unlink()

    assert load_fold_cache(0, nn.Linear(3, 1), cache_dir=str(tmp_path)) is None


def test_get_cached_folds_returns_only_sorted_model_checkpoints(tmp_path):
    model, optimizer = _trained_model_and_optimizer()
    for fold in (10, 2):
        save_fold_cache(fold, model, optimizer, {}, cache_dir=str(tmp_path))
    (tmp_path / "fold_3").mkdir()
    (tmp_path / "fold_3" / "metrics.json").write_text("{}", encoding="utf-8")
    (tmp_path / "fold_invalid").mkdir()
    (tmp_path / "fold_invalid" / "model.pt").touch()

    assert get_cached_folds(cache_dir=str(tmp_path)) == [2, 10]
    assert not is_fold_cached(3, cache_dir=str(tmp_path))
