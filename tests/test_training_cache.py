import torch
from torch import nn

from lymphoma.training.cache import (
    get_cached_folds,
    is_fold_cached,
    load_fold_cache,
    save_fold_cache,
)


def test_fold_cache_round_trips_model_optimizer_and_metrics(tmp_path):
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = torch.ones((2, 3))
    model(inputs).sum().backward()
    optimizer.step()
    expected_model = {key: value.clone() for key, value in model.state_dict().items()}
    expected_optimizer = optimizer.state_dict()
    metrics = {"epoch": 7, "best_dice": 0.82, "seed": 13}

    save_fold_cache(0, model, optimizer, metrics, cache_dir=tmp_path)
    assert is_fold_cached(0, str(tmp_path))
    assert get_cached_folds(str(tmp_path)) == [0]

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    loaded = load_fold_cache(0, model, optimizer, cache_dir=str(tmp_path))
    assert loaded == metrics
    for key, expected in expected_model.items():
        assert torch.equal(model.state_dict()[key], expected)
    assert optimizer.state_dict()["param_groups"] == expected_optimizer["param_groups"]


def test_loading_missing_fold_cache_fails_clearly(tmp_path):
    model = nn.Linear(3, 2)
    try:
        load_fold_cache(2, model, cache_dir=str(tmp_path))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing fold cache should raise FileNotFoundError")
