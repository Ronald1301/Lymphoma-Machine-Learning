"""Tests for T18 training loop/checkpointing with synthetic processed volumes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
import yaml

from lymphoma.training.train import _restore_rng_state, load_config, run_training, selection_score


def test_restore_cuda_rng_passes_cpu_byte_tensors(monkeypatch):
    original = torch.get_rng_state()
    saved = [original.to(dtype=torch.int16), original.flip(0).to(dtype=torch.int16)]
    restored = []

    def set_cuda_states(states):
        for state in states:
            assert state.device.type == "cpu"
            assert state.dtype == torch.uint8
            restored.append(state)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_cuda_states)
    _restore_rng_state({"cuda": saved}, torch.device("cuda"))
    assert len(restored) == 2
    assert torch.equal(restored[0], original)
    assert torch.equal(restored[1], original.flip(0))


def test_t24_restricts_overfit_to_fold_zero_training_cases(tmp_path):
    from lymphoma.training.smoke import select_cases

    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [
        dict(_make_case(tmp_path, name, with_lesion=True), n_lesions=1)
        for name in ("A", "B", "C", "D")
    ])
    splits = {"mode": "5fold", "folds": {"0": {"train": ["P_A", "P_B", "P_C"], "val": []}},
              "test": ["P_D"]}
    assert select_cases(manifest, splits, ["B", "A"]).study_id.tolist() == ["A", "B"]
    with pytest.raises(ValueError, match="fold 0"):
        select_cases(manifest, splits, ["A", "D"])


def _write_nifti(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4, dtype=np.float32)
    affine[0, 0] = affine[1, 1] = affine[2, 2] = 2.0  # 2mm iso => 0.008 mL/voxel
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))


def _make_case(root: Path, study_id: str, *, with_lesion: bool) -> dict[str, object]:
    shape = (16, 16, 16)
    pet = np.zeros(shape, dtype=np.float32)
    ct = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.float32)
    if with_lesion:
        pet[5:9, 5:9, 5:9] = 2.0
        ct[5:9, 5:9, 5:9] = 0.2
        mask[5:9, 5:9, 5:9] = 1.0
    study_dir = root / "data" / "processed" / study_id
    _write_nifti(study_dir / "pet.nii.gz", pet)
    _write_nifti(study_dir / "ct.nii.gz", ct)
    _write_nifti(study_dir / "mask.nii.gz", mask)
    _write_nifti(study_dir / "suv.nii.gz", pet)
    return {
        "study_id": study_id,
        "patient_id": f"P_{study_id}",
        "diagnosis": "lymphoma",
        "include": True,
        "tmtv_ml": float(mask.sum() * 0.008),
    }


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(rows).to_csv(path, index=False)


def _write_splits(path: Path, train: list[str], val: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mode": "holdout", "seed": 42, "train": train, "val": val, "test": [], "folds": {}}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_config(root: Path, *, max_epochs: int = 2, val_every: int = 1, patience: int = 5) -> dict:
    return {
        "experiment": "tiny",
        "seed": 42,
        "data": {
            "manifest": "data/manifest.csv",
            "splits": "data/splits/splits.json",
            "processed_dir": "data/processed",
            "fold": None,
            "modalities": ["pet", "ct"],
        },
        "model": {
            "name": "segresnet",
            "spatial_dims": 3,
            "init_filters": 8,
            "in_channels": 2,
            "out_channels": 1,
            "blocks_down": [1, 1, 1, 1],
            "blocks_up": [1, 1, 1],
            "dropout_prob": None,
        },
        "training": {
            "patch_size": [16, 16, 16],
            "positive_ratio": 0.5,
            "batch_size": 1,
            "num_samples": 1,
            "num_workers": 0,
            "max_epochs": max_epochs,
            "val_every": val_every,
            "early_stopping_patience": patience,
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "loss": {"dice": 0.5, "bce": 0.5, "smooth": 1.0, "batch_dice": False},
            "amp": False,
            "checkpoint_dir": "checkpoints/tiny",
            "resume": True,
            "selection": {
                "metric": "dice_minus_volume_penalty",
                "fpv_penalty_per_ml": 0.001,
                "fnv_penalty_per_ml": 0.001,
            },
            "sw_batch_size": 1,
        },
        "inference": {"overlap": 0.25, "threshold": 0.5},
        "output": {"results_dir": "results/tiny"},
    }


def _setup(tmp_path: Path) -> tuple[Path, dict]:
    rows = [
        _make_case(tmp_path, "S1", with_lesion=True),
        _make_case(tmp_path, "S2", with_lesion=True),
        _make_case(tmp_path, "S3", with_lesion=False),
        _make_case(tmp_path, "S4", with_lesion=True),
    ]
    _write_manifest(tmp_path / "data" / "manifest.csv", rows)
    _write_splits(
        tmp_path / "data" / "splits" / "splits.json",
        train=["P_S1", "P_S2"],
        val=["P_S3", "P_S4"],
    )
    cfg = _make_config(tmp_path)
    cfg["data"]["fold"] = 0
    return tmp_path, cfg


def test_selection_score_penalizes_volume_errors() -> None:
    good = selection_score(dice=0.8, fpv_ml=1.0, fnv_ml=2.0, fpv_penalty_per_ml=0.001, fnv_penalty_per_ml=0.001)
    bad = selection_score(dice=0.8, fpv_ml=100.0, fnv_ml=2.0, fpv_penalty_per_ml=0.001, fnv_penalty_per_ml=0.001)
    assert good > bad
    # NaN dice (no lesion cases) must not win over a real score.
    assert selection_score(dice=float("nan"), fpv_ml=0, fnv_ml=0, fpv_penalty_per_ml=0, fnv_penalty_per_ml=0) == -np.inf


def test_training_reiterates_short_loader_for_t24(tmp_path: Path) -> None:
    root, cfg = _setup(tmp_path)
    cfg["training"].update(batch_size=2, batches_per_epoch=10, max_epochs=1)

    summary = run_training(cfg, repo_root=root, device="cpu")

    checkpoint = torch.load(
        root / "checkpoints/tiny/last.pt", map_location="cpu", weights_only=False,
    )
    steps = {int(state["step"]) for state in checkpoint["optimizer_state_dict"]["state"].values()}
    assert steps == {10}
    assert summary["optimizer_steps_per_epoch"] == [10]


def test_run_training_writes_log_checkpoints_and_resumes(tmp_path: Path) -> None:
    root, cfg = _setup(tmp_path)
    summary = run_training(cfg, repo_root=root, device="cpu")

    ckpt_dir = root / "checkpoints" / "tiny"
    results_dir = root / "results" / "tiny"
    assert (ckpt_dir / "last.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()
    assert (results_dir / "train_log.csv").is_file()
    assert (results_dir / "train_summary.json").is_file()

    with (results_dir / "train_log.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[-1]["epoch"] == "2"
    assert rows[-1]["val_score"] != ""

    last = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    for key in ["model_state_dict", "optimizer_state_dict", "scaler_state_dict", "epoch", "best_score", "selection", "rng_state"]:
        assert key in last
    assert last["selection"]["metric"] == "dice_minus_volume_penalty"

    # Resume from epoch 2 -> epoch 3 with no duplicate rows.
    cfg["training"]["max_epochs"] = 3
    run_training(cfg, repo_root=root, device="cpu")
    with (results_dir / "train_log.csv").open(encoding="utf-8", newline="") as handle:
        rows2 = list(csv.DictReader(handle))
    assert [r["epoch"] for r in rows2] == ["1", "2", "3"]
    last2 = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    assert last2["epoch"] == 3


def test_run_training_requires_fold_in_5fold_mode(tmp_path: Path) -> None:
    root, cfg = _setup(tmp_path)
    cfg["data"]["splits"] = "data/splits/splits_5fold.json"
    splits = {
        "mode": "5fold",
        "seed": 42,
        "train": [],
        "val": [],
        "test": ["P_S4"],
        "folds": {"0": {"train": ["P_S1", "P_S2"], "val": ["P_S3"]}},
    }
    (root / "data" / "splits" / "splits_5fold.json").write_text(json.dumps(splits), encoding="utf-8")
    cfg["data"]["fold"] = 0
    summary = run_training(cfg, repo_root=root, device="cpu")
    assert summary["fold"] == 0

    cfg["data"]["fold"] = None
    cfg["training"]["checkpoint_dir"] = "checkpoints/tiny2"
    cfg["output"]["results_dir"] = "results/tiny2"
    try:
        run_training(cfg, repo_root=root, device="cpu")
    except ValueError as err:
        assert "data.fold" in str(err)
    else:
        raise AssertionError("expected ValueError when fold is missing")
