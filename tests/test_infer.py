"""Tests for sliding-window inference (T19)."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml

from lymphoma.evaluation.infer import run_inference
from lymphoma.models.segresnet import build_segresnet


def _write_nifti(path: Path, data: np.ndarray, *, affine: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if affine is None:
        affine = np.diag([3.0, 3.0, 3.0, 1.0]).astype(np.float32)
    image = nib.Nifti1Image(np.asarray(data), affine)
    nib.save(image, str(path))


def _setup_case(root: Path, study_id: str = "S1", patient_id: str = "P1") -> dict[str, str]:
    shape = (16, 16, 16)
    pet = np.zeros(shape, dtype=np.float32)
    ct = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    pet[4:10, 4:10, 4:10] = 1.0
    ct[4:10, 4:10, 4:10] = 0.2
    mask[5:9, 5:9, 5:9] = 1
    study_dir = root / "data" / "processed" / study_id
    _write_nifti(study_dir / "pet.nii.gz", pet)
    _write_nifti(study_dir / "ct.nii.gz", ct)
    _write_nifti(study_dir / "mask.nii.gz", mask, affine=np.diag([3.0, 3.0, 3.0, 1.0]).astype(np.float32))
    _write_nifti(study_dir / "suv.nii.gz", pet)
    return {"study_id": study_id, "patient_id": patient_id}


def _write_manifest(root: Path, rows: list[dict[str, str]]) -> None:
    frame = pd.DataFrame([{**row, "diagnosis": "lymphoma", "include": True} for row in rows])
    path = root / "data" / "manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_splits(root: Path, *, val_ids: list[str]) -> None:
    payload = {"mode": "holdout", "seed": 42, "train": [], "val": val_ids, "test": [], "folds": {}}
    path = root / "data" / "splits" / "splits.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_config() -> dict:
    return {
        "experiment": "tiny_infer",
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
        "training": {"patch_size": [16, 16, 16]},
        "inference": {"overlap": 0.5, "threshold": 0.5, "sw_batch_size": 2},
        "output": {"results_dir": "results/tiny_infer"},
    }


def _save_checkpoint(root: Path, config: dict) -> Path:
    model = build_segresnet(config["model"], modalities=tuple(config["data"]["modalities"]))
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        # Make output positive so sigmoid > 0.5 and prediction is non-empty.
        last_conv = model.conv_final[-1].conv
        last_conv.weight.zero_()
        last_conv.bias.fill_(2.0)
    ckpt = root / "checkpoints" / "tiny_infer" / "best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 3}, ckpt)
    return ckpt


def test_run_inference_saves_pred_with_reference_geometry(tmp_path: Path) -> None:
    row = _setup_case(tmp_path)
    _write_manifest(tmp_path, [row])
    _write_splits(tmp_path, val_ids=["P1"])
    config = _make_config()
    ckpt = _save_checkpoint(tmp_path, config)

    summary = run_inference(config, checkpoint_path=ckpt, split="val", repo_root=tmp_path, device="cpu")

    pred_path = tmp_path / "results" / "tiny_infer" / "pred" / "S1.nii.gz"
    assert pred_path.is_file()
    pred = nib.load(str(pred_path))
    ref = nib.load(str(tmp_path / "data" / "processed" / "S1" / "mask.nii.gz"))
    assert pred.shape == ref.shape
    assert np.allclose(pred.affine, ref.affine)
    assert pred.get_data_dtype() == np.dtype(np.uint8)
    values = np.unique(np.asanyarray(pred.dataobj))
    assert set(values.tolist()).issubset({0, 1})
    assert 1 in values.tolist()
    assert summary["n_studies"] == 1
    assert summary["checkpoint_epoch"] == 3


def test_run_inference_can_save_probability_map(tmp_path: Path) -> None:
    row = _setup_case(tmp_path)
    _write_manifest(tmp_path, [row])
    _write_splits(tmp_path, val_ids=["P1"])
    config = _make_config()
    ckpt = _save_checkpoint(tmp_path, config)

    run_inference(config, checkpoint_path=ckpt, split="val", repo_root=tmp_path, device="cpu", save_prob=True)

    prob_path = tmp_path / "results" / "tiny_infer" / "prob" / "S1.nii.gz"
    pred_path = tmp_path / "results" / "tiny_infer" / "pred" / "S1.nii.gz"
    assert prob_path.is_file()
    prob = np.asanyarray(nib.load(str(prob_path)).dataobj).astype(np.float32)
    pred = np.asanyarray(nib.load(str(pred_path)).dataobj).astype(np.uint8)
    assert prob.dtype == np.float32
    assert np.all(prob >= 0.0) and np.all(prob <= 1.0)
    expected = (prob > 0.5).astype(np.uint8)
    assert np.array_equal(pred, expected)


def test_run_inference_requires_existing_checkpoint(tmp_path: Path) -> None:
    row = _setup_case(tmp_path)
    _write_manifest(tmp_path, [row])
    _write_splits(tmp_path, val_ids=["P1"])
    config = _make_config()
    missing = tmp_path / "checkpoints" / "nope.pt"
    try:
        run_inference(config, checkpoint_path=missing, split="val", repo_root=tmp_path, device="cpu")
    except FileNotFoundError as err:
        assert "Checkpoint not found" in str(err)
    else:
        raise AssertionError("expected FileNotFoundError")
