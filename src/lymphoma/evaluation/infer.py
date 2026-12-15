"""Sliding-window inference over full PET/CT studies (T19).

Produces per-study probability maps and binary masks in NIfTI, preserving the
processed reference geometry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from monai.transforms import Compose, ConcatItemsd, EnsureChannelFirstd, EnsureTyped, LoadImaged

from lymphoma.data.dataset import (
    build_study_records,
    load_manifest,
    load_splits,
    resolve_split_patient_ids,
)
from lymphoma.models.segresnet import build_segresnet
from lymphoma.utils import DEFAULT_SEED, set_seed

DEFAULT_INFERENCE = {"overlap": 0.5, "threshold": 0.5, "sw_batch_size": 4}


def _repo_root(repo_root: Path | None = None) -> Path:
    return Path(repo_root) if repo_root is not None else Path.cwd()


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment config."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping.")
    return config


def resolve_device(requested: str | None = None) -> torch.device:
    """Pick an inference device, preferring CUDA when available."""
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
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _inference_config(config: Mapping[str, Any]) -> dict[str, Any]:
    raw = config.get("inference", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("inference must be a mapping.")
    unknown = set(raw) - set(DEFAULT_INFERENCE)
    if unknown:
        raise ValueError(f"inference has unknown keys: {sorted(unknown)}")
    cfg = dict(DEFAULT_INFERENCE)
    cfg.update(raw)
    cfg["overlap"] = _as_float(cfg["overlap"], "inference.overlap")
    cfg["threshold"] = _as_float(cfg["threshold"], "inference.threshold")
    cfg["sw_batch_size"] = int(cfg["sw_batch_size"])
    if not 0.0 <= float(cfg["overlap"]) < 1.0:
        raise ValueError("inference.overlap must be in [0, 1).")
    if not 0.0 <= float(cfg["threshold"]) <= 1.0:
        raise ValueError("inference.threshold must be in [0, 1].")
    if cfg["sw_batch_size"] <= 0:
        raise ValueError("inference.sw_batch_size must be positive.")
    return cfg


def _load_state_dict(checkpoint: Any) -> dict[str, Any]:
    if isinstance(checkpoint, Mapping) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, Mapping):
        state = checkpoint
    else:
        raise ValueError("Checkpoint must be a state dict or contain 'model_state_dict'.")
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint model_state_dict must be a mapping.")
    return dict(state)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load model weights from a training checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = _load_state_dict(checkpoint)
    model.load_state_dict(state)
    meta = dict(checkpoint) if isinstance(checkpoint, Mapping) else {}
    meta.pop("model_state_dict", None)
    meta.pop("optimizer_state_dict", None)
    meta.pop("scaler_state_dict", None)
    meta.pop("rng_state", None)
    return meta


def build_inference_transform(modalities: Sequence[str]) -> Compose:
    """Load/stack full-study inputs for inference."""
    modalities = tuple(str(m).lower() for m in modalities)
    if not modalities:
        raise ValueError("modalities must not be empty.")
    keys = [*modalities, "mask"]
    return Compose(
        [
            LoadImaged(keys=keys, image_only=True),
            EnsureChannelFirstd(keys=keys),
            EnsureTyped(keys=keys, dtype="float32"),
            ConcatItemsd(keys=modalities, name="image", dim=0),
        ]
    )


def _reference_image(mask_path: str | Path) -> nib.Nifti1Image:
    image = nib.load(str(mask_path))
    if not isinstance(image, nib.Nifti1Image):
        image = nib.Nifti1Image(np.asanyarray(image.dataobj), image.affine, image.header)
    return image


def _save_like_reference(
    data: np.ndarray,
    reference: nib.Nifti1Image,
    path: Path,
    *,
    dtype: np.dtype,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header["scl_slope"] = 1
    header["scl_inter"] = 0
    image = nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine, header)
    nib.save(image, str(path))


def _record_inputs(record: Mapping[str, Any], modalities: Sequence[str]) -> dict[str, str]:
    data = {"mask": str(record["mask"])}
    for modality in modalities:
        if modality not in record:
            raise KeyError(f"Record is missing modality {modality!r}.")
        data[modality] = str(record[modality])
    return data


def infer_record(
    *,
    model: torch.nn.Module,
    record: Mapping[str, Any],
    modalities: Sequence[str],
    device: torch.device,
    roi_size: Sequence[int],
    overlap: float,
    sw_batch_size: int,
    threshold: float,
) -> dict[str, np.ndarray]:
    """Run sliding-window inference for one study and return numpy volumes."""
    transform = build_inference_transform(modalities)
    sample = transform(_record_inputs(record, modalities))
    image = sample["image"].unsqueeze(0).to(device=device)
    roi = tuple(int(v) for v in roi_size)
    with torch.no_grad():
        logits = sliding_window_inference(
            image,
            roi_size=roi,
            sw_batch_size=sw_batch_size,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
        )
        prob = torch.sigmoid(logits.float())[0, 0].detach().cpu().numpy()
    pred = (prob > float(threshold)).astype(np.uint8)
    return {"prob": prob.astype(np.float32), "pred": pred}


def infer_records(
    *,
    model: torch.nn.Module,
    records: Sequence[Mapping[str, Any]],
    modalities: Sequence[str],
    device: torch.device,
    roi_size: Sequence[int],
    overlap: float,
    sw_batch_size: int,
    threshold: float,
    pred_dir: Path,
    prob_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Infer and save predictions for a list of study records."""
    results: list[dict[str, str]] = []
    for record in records:
        study_id = str(record["study_id"])
        reference = _reference_image(str(record["mask"]))
        outputs = infer_record(
            model=model,
            record=record,
            modalities=modalities,
            device=device,
            roi_size=roi_size,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            threshold=threshold,
        )
        pred_path = pred_dir / f"{study_id}.nii.gz"
        _save_like_reference(outputs["pred"], reference, pred_path, dtype=np.uint8)
        row = {"study_id": study_id, "patient_id": str(record.get("patient_id", "")), "pred": str(pred_path)}
        if prob_dir is not None:
            prob_path = prob_dir / f"{study_id}.nii.gz"
            _save_like_reference(outputs["prob"], reference, prob_path, dtype=np.float32)
            row["prob"] = str(prob_path)
        results.append(row)
    return results


def run_inference(
    config: Mapping[str, Any],
    *,
    checkpoint_path: str | Path,
    split: str = "val",
    fold: int | None = None,
    device: str | None = None,
    repo_root: Path | None = None,
    save_prob: bool = False,
    prob_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run inference for a config/checkpoint/split and save NIfTI outputs.

    Saves binary prediction masks and, optionally, probability maps.
    """
    root = _repo_root(repo_root)
    cfg = dict(config)
    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    output_cfg = cfg.get("output", {})
    inference_cfg = _inference_config(cfg)

    seed = int(cfg.get("seed", DEFAULT_SEED))
    set_seed(seed)
    torch_device = resolve_device(device)

    modalities = tuple(str(m).lower() for m in data_cfg.get("modalities", ["pet", "ct"]))
    model = build_segresnet(cfg["model"], modalities=modalities).to(torch_device)
    checkpoint_meta = load_checkpoint(model, checkpoint_path, torch_device)
    model.eval()

    manifest_path = root / str(data_cfg.get("manifest", "data/manifest.csv"))
    splits_path = root / str(data_cfg.get("splits", "data/splits/splits.json"))
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)
    split_fold = data_cfg.get("fold", None) if fold is None else fold
    patient_ids = resolve_split_patient_ids(splits, split, fold=split_fold)
    records = build_study_records(
        manifest,
        patient_ids,
        processed_dir,
        modalities=modalities,
        repo_root=root,
        include_only=True,
    )
    if not records:
        raise ValueError(f"No studies found for split={split!r} fold={split_fold!r}.")

    roi_size = tuple(int(v) for v in training_cfg.get("patch_size", [96, 96, 96]))
    if len(roi_size) != 3 or any(v <= 0 for v in roi_size):
        raise ValueError("training.patch_size must contain 3 positive integers.")

    results_dir = root / str(output_cfg.get("results_dir", f"results/{cfg.get('experiment', 'exp')}"))
    pred_dir = results_dir / "pred"
    resolved_prob_dir = None
    if save_prob:
        resolved_prob_dir = root / prob_dir if prob_dir else results_dir / "prob"

    outputs = infer_records(
        model=model,
        records=records,
        modalities=modalities,
        device=torch_device,
        roi_size=roi_size,
        overlap=float(inference_cfg["overlap"]),
        sw_batch_size=int(inference_cfg["sw_batch_size"]),
        threshold=float(inference_cfg["threshold"]),
        pred_dir=pred_dir,
        prob_dir=resolved_prob_dir,
    )

    summary = {
        "experiment": cfg.get("experiment"),
        "split": split,
        "fold": split_fold,
        "n_studies": len(outputs),
        "device": str(torch_device),
        "checkpoint": str(Path(checkpoint_path)),
        "checkpoint_epoch": checkpoint_meta.get("epoch"),
        "overlap": float(inference_cfg["overlap"]),
        "threshold": float(inference_cfg["threshold"]),
        "sw_batch_size": int(inference_cfg["sw_batch_size"]),
        "pred_dir": str(pred_dir),
        "prob_dir": str(resolved_prob_dir) if resolved_prob_dir else None,
        "outputs": outputs,
    }
    summary_path = results_dir / f"infer_{split}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
