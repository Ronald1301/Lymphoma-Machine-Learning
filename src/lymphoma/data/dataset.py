"""MONAI dataset/dataloader for lymphoma PET/CT lesion segmentation (T15).

Builds training/validation datasets from the project contracts:
- manifest: ``data/manifest.csv``
- split: ``data/splits/splits.json`` (patient-level, no leakage)
- processed volumes: ``data/processed/<study_id>/{pet,ct,mask,suv}.nii.gz``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from monai.data import CacheDataset, DataLoader, Dataset
from monai.transforms import (
    Compose,
    ConcatItemsd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    RandCropByPosNegLabeld,
    SpatialPadd,
)

from lymphoma.data.augmentations import build_augmentation_transform

DEFAULT_SEED = 13


def _repo_root(repo_root: Path | None = None) -> Path:
    return Path(repo_root) if repo_root is not None else Path.cwd()


def _normalize_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n", "", "nan", "none"}:
        return False
    return bool(value)


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Load a manifest CSV and normalize the ``include`` column."""
    manifest_path = Path(manifest_path)
    frame = pd.read_csv(manifest_path)
    if "include" not in frame.columns:
        frame["include"] = True
    frame["include"] = frame["include"].map(_normalize_bool)
    required = {"patient_id", "study_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
    frame["patient_id"] = frame["patient_id"].astype(str)
    frame["study_id"] = frame["study_id"].astype(str)
    return frame


def load_splits(splits_path: str | Path) -> dict[str, Any]:
    """Load ``splits.json``."""
    splits_path = Path(splits_path)
    with splits_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("splits.json must contain a JSON object.")
    return data


def resolve_split_patient_ids(
    splits: dict[str, Any],
    split: str,
    fold: int | None = None,
) -> list[str]:
    """Return patient IDs for a split.

    Supports holdout (``train``/``val``/``test`` lists) and 5-fold mode where
    ``folds`` contains per-fold ``train``/``val`` lists.
    """
    split = str(split).lower()
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of: 'train', 'val', 'test'.")

    mode = str(splits.get("mode", "holdout")).lower()
    if mode == "5fold" and split in {"train", "val"}:
        folds = splits.get("folds", {})
        if fold is None:
            raise ValueError("fold is required when splits.json mode is '5fold'.")
        fold_key = str(fold)
        if fold_key not in folds:
            raise ValueError(f"Fold {fold_key!r} not found in splits.json folds.")
        patient_ids = folds[fold_key].get(split, [])
    else:
        patient_ids = splits.get(split, [])

    if not isinstance(patient_ids, list):
        raise ValueError(f"Split {split!r} must be a list of patient IDs.")
    return [str(pid) for pid in patient_ids]


def select_studies(
    manifest: pd.DataFrame,
    patient_ids: Sequence[str],
    *,
    include_only: bool = True,
) -> pd.DataFrame:
    """Filter manifest rows to the selected patient IDs."""
    allowed = {str(pid) for pid in patient_ids}
    selected = manifest[manifest["patient_id"].isin(allowed)].copy()
    if include_only and "include" in selected.columns:
        selected = selected[selected["include"].map(_normalize_bool)]
    # stable order for reproducibility
    sort_cols = [c for c in ("patient_id", "study_id") if c in selected.columns]
    if sort_cols:
        selected = selected.sort_values(sort_cols, kind="mergesort")
    return selected.reset_index(drop=True)


def _resolve_processed_path(
    processed_dir: Path,
    study_id: str,
    filename: str,
) -> Path:
    """Return ``processed_dir/<study_id>/<filename>`` or fail loudly.

    The dataloader only accepts contract-compliant processed volumes
    (``data/processed/<study_id>/{pet,ct,mask,suv}.nii.gz``). Falling back to the
    raw manifest paths would silently train on unprocessed PET/CT, so a missing
    file is a hard error with the expected path and the study ID.
    """
    candidate = processed_dir / study_id / filename
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Missing processed volume for study {study_id!r}: {candidate}. "
            "Run the T13/T14 preprocessing step first; raw manifest paths are "
            "never used as a fallback."
        )
    return candidate


def build_study_records(
    manifest: pd.DataFrame,
    patient_ids: Sequence[str],
    processed_dir: str | Path,
    modalities: Sequence[str] = ("pet", "ct"),
    *,
    repo_root: Path | None = None,
    include_only: bool = True,
) -> list[dict[str, Any]]:
    """Build MONAI-style records for studies in the selected split.

    Each record contains modality paths (``pet``, ``ct`` as configured), ``mask``,
    and identifiers. Paths point to contract-compliant processed NIfTI files.
    """
    root = _repo_root(repo_root)
    processed_dir = Path(processed_dir)
    if not processed_dir.is_absolute():
        processed_dir = root / processed_dir
    modalities = tuple(str(m).lower() for m in modalities)
    if not modalities:
        raise ValueError("modalities must not be empty.")
    allowed_modalities = {"pet", "ct"}
    unknown = set(modalities) - allowed_modalities
    if unknown:
        raise ValueError(f"Unsupported modalities: {sorted(unknown)}")

    selected = select_studies(manifest, patient_ids, include_only=include_only)
    records: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        study_id = str(row["study_id"])
        record: dict[str, Any] = {
            "study_id": study_id,
            "patient_id": str(row["patient_id"]),
            "mask": str(_resolve_processed_path(processed_dir, study_id, "mask.nii.gz")),
        }
        for modality in modalities:
            record[modality] = str(
                _resolve_processed_path(processed_dir, study_id, f"{modality}.nii.gz")
            )
        records.append(record)
    return records


def _image_keys(modalities: Sequence[str]) -> list[str]:
    return [str(m).lower() for m in modalities]


def build_transforms(
    *,
    train: bool,
    patch_size: Sequence[int] = (96, 96, 96),
    positive_ratio: float = 0.6,
    modalities: Sequence[str] = ("pet", "ct"),
    num_samples: int = 1,
    allow_missing_keys: bool = False,
    seed: int = DEFAULT_SEED,
) -> Compose:
    """Build MONAI transforms for training or validation.

    Training uses ``RandCropByPosNegLabeld`` with the requested positive/negative
    ratio. Validation loads full volumes (sliding-window inference is handled by
    the evaluation pipeline, not the dataset).

    ``seed`` is applied to the transform pipeline with
    ``Compose.set_random_state`` so random transforms (notably
    ``RandCropByPosNegLabeld``) are reproducible. A ``torch.Generator`` only
    controls ``DataLoader`` shuffling, not MONAI's internal RNG.
    """
    patch_size = tuple(int(v) for v in patch_size)
    if len(patch_size) != 3:
        raise ValueError("patch_size must have 3 values.")
    if any(v <= 0 for v in patch_size):
        raise ValueError("patch_size values must be positive.")
    if not 0.0 <= float(positive_ratio) <= 1.0:
        raise ValueError("positive_ratio must be between 0 and 1.")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    modalities = tuple(str(m).lower() for m in modalities)
    image_keys = _image_keys(modalities)
    keys = [*image_keys, "mask"]

    transforms: list[Any] = [
        LoadImaged(keys=keys, image_only=True, allow_missing_keys=allow_missing_keys),
        EnsureChannelFirstd(keys=keys, allow_missing_keys=allow_missing_keys),
        EnsureTyped(keys=keys, dtype="float32", allow_missing_keys=allow_missing_keys),
    ]

    if train:
        transforms.append(build_augmentation_transform(modalities=image_keys))

    transforms.append(ConcatItemsd(keys=image_keys, name="image", dim=0))

    if train:
        # Full volumes vary by study; only the concatenated image and mask are cropped.
        transforms.append(DeleteItemsd(keys=image_keys))
        # Ensure volumes can yield fixed-size patches for batching.
        transforms.append(SpatialPadd(keys=["image", "mask"], spatial_size=patch_size))
        pos = float(positive_ratio)
        neg = float(1.0 - positive_ratio)
        transforms.append(
            RandCropByPosNegLabeld(
                keys=["image", "mask"],
                label_key="mask",
                spatial_size=patch_size,
                pos=pos,
                neg=neg,
                num_samples=int(num_samples),
                image_key="image",
                image_threshold=0.0,
                allow_smaller=False,
            )
        )

    return Compose(transforms).set_random_state(seed=int(seed))


def build_dataset(
    records: Sequence[dict[str, Any]],
    *,
    train: bool,
    patch_size: Sequence[int] = (96, 96, 96),
    positive_ratio: float = 0.6,
    modalities: Sequence[str] = ("pet", "ct"),
    num_samples: int = 1,
    cache_rate: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> Dataset:
    """Create a MONAI Dataset (or CacheDataset when ``cache_rate>0``)."""
    transforms = build_transforms(
        train=train,
        patch_size=patch_size,
        positive_ratio=positive_ratio,
        modalities=modalities,
        num_samples=num_samples,
        seed=seed,
    )
    if cache_rate and cache_rate > 0:
        return CacheDataset(
            data=list(records),
            transform=transforms,
            cache_rate=float(cache_rate),
        )
    return Dataset(data=list(records), transform=transforms)


def _seed_worker(worker_id: int) -> None:
    """Seed Python/NumPy RNGs in DataLoader workers from the loader seed.

    MONAI random transforms are seeded explicitly via ``set_random_state``; this
    helper keeps any transform that relies on the global RNG reproducible too.
    """
    import random

    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    records: Sequence[dict[str, Any]],
    *,
    train: bool,
    batch_size: int = 2,
    patch_size: Sequence[int] = (96, 96, 96),
    positive_ratio: float = 0.6,
    modalities: Sequence[str] = ("pet", "ct"),
    num_samples: int = 1,
    num_workers: int = 0,
    cache_rate: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> DataLoader:
    """Build a MONAI DataLoader for a split."""
    dataset = build_dataset(
        records,
        train=train,
        patch_size=patch_size,
        positive_ratio=positive_ratio,
        modalities=modalities,
        num_samples=num_samples,
        cache_rate=cache_rate,
        seed=seed,
    )
    generator = None
    try:
        import torch

        generator = torch.Generator()
        generator.manual_seed(int(seed))
    except Exception:
        generator = None

    # Validation volumes may have variable sizes; default to batch_size=1.
    effective_batch_size = int(batch_size) if train else 1
    return DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=bool(train),
        num_workers=int(num_workers),
        generator=generator,
        worker_init_fn=_seed_worker if int(num_workers) > 0 else None,
    )


def build_dataloaders_from_config(
    config: dict[str, Any],
    *,
    splits: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, DataLoader]:
    """Convenience builder using the YAML config contract."""
    root = _repo_root(repo_root)
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})

    manifest_path = root / str(data_cfg.get("manifest", "data/manifest.csv"))
    splits_path = root / str(data_cfg.get("splits", "data/splits/splits.json"))
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    modalities = data_cfg.get("modalities", ["pet", "ct"])
    fold = data_cfg.get("fold", None)

    patch_size = training_cfg.get("patch_size", [96, 96, 96])
    positive_ratio = float(training_cfg.get("positive_ratio", 0.6))
    batch_size = int(training_cfg.get("batch_size", 2))
    num_samples = int(training_cfg.get("num_samples", 2))
    num_workers = int(training_cfg.get("num_workers", 0))
    seed = int(config.get("seed", DEFAULT_SEED))

    manifest = load_manifest(manifest_path)
    splits_data = splits if splits is not None else load_splits(splits_path)

    loaders: dict[str, DataLoader] = {}
    for split_name, is_train in (("train", True), ("val", False)):
        patient_ids = resolve_split_patient_ids(splits_data, split_name, fold=fold)
        records = build_study_records(
            manifest,
            patient_ids,
            processed_dir,
            modalities=modalities,
            repo_root=root,
        )
        loaders[split_name] = build_dataloader(
            records,
            train=is_train,
            batch_size=batch_size,
            patch_size=patch_size,
            positive_ratio=positive_ratio,
            modalities=modalities,
            num_samples=num_samples if is_train else 1,
            num_workers=num_workers,
            seed=seed,
        )
    return loaders
