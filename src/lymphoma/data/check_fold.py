"""Check a staged T14 fold with the same MONAI loaders used for training."""

import argparse
from collections import Counter
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml

from lymphoma.data.dataset import (
    build_dataloaders_from_config,
    load_manifest,
    load_splits,
    resolve_split_patient_ids,
    select_studies,
)


def _check_volumes(directory: Path) -> tuple[int, ...]:
    """Inspect one study at a time, including the unscaled SUV."""
    json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    mask = nib.load(directory / "mask.nii.gz")
    for key in ("mask", "pet", "ct", "suv"):
        image = mask if key == "mask" else nib.load(directory / f"{key}.nii.gz")
        if len(image.shape) != 3 or image.shape != mask.shape or not np.allclose(
            image.affine, mask.affine, rtol=0, atol=1e-3
        ):
            raise ValueError(f"{directory.name}: {key} geometry differs from the 3D mask")
        values = np.asarray(image.dataobj)
        if not np.isfinite(values).all():
            raise ValueError(f"{directory.name}: non-finite {key}")
        if key == "mask" and not np.all((values == 0) | (values == 1)):
            raise ValueError(f"{directory.name}: mask is not binary")
    return mask.shape


def _check_receipt(root: Path, fold: int) -> tuple[dict, dict[str, str]]:
    """Match the download receipt to the frozen split before opening any volume."""
    data = root / "data"
    cache = data / "processed"
    receipt = json.loads((cache / "hf_cache_fold_manifest.json").read_text(encoding="utf-8"))
    splits = load_splits(data / "splits/splits.json")
    train, val = (resolve_split_patient_ids(splits, part, fold) for part in ("train", "val"))
    if set(train) & set(val) or set(train + val) & set(splits["test"]):
        raise ValueError("Patient overlap between train, validation or test")
    selected = select_studies(load_manifest(data / "manifest.csv"), train + val)
    if set(selected.patient_id) != set(train + val) or selected.study_id.duplicated().any():
        raise ValueError("Incomplete or duplicate studies in manifest")
    expected = dict(zip(selected.study_id, selected.patient_id))
    names = ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json")
    files = Counter((row["study_id"], row["file"]) for row in receipt["files"])
    if (
        receipt["fold"] != fold
        or receipt["study_count"] != len(expected)
        or receipt["file_count"] != len(files)
        or files != Counter((sid, name) for sid in expected for name in names)
    ):
        raise ValueError("Cache receipt does not match the selected fold")
    print(f"Fold {fold}, HF {receipt['dataset_revision']}: {len(expected)} studies, "
          f"{len(files)} files, {receipt['cache_bytes']} bytes", flush=True)
    return splits, expected


def check_fold(root: Path, fold: int, *, full: bool) -> None:
    """Check one PET+CT training batch or both baselines over train and val."""
    splits, expected = _check_receipt(root, fold)
    cache = root / "data/processed"
    shapes = {}
    if full:
        for index, sid in enumerate(expected, 1):
            shapes[sid] = _check_volumes(cache / sid)
            if index % 10 == 0 or index == len(expected):
                print(f"Volumes checked: {index}/{len(expected)}", flush=True)

    for name in ("petct", "petonly") if full else ("petct",):
        config = yaml.safe_load((root / f"configs/baseline_{name}.yaml").read_text(encoding="utf-8"))
        config["data"]["fold"] = fold
        cfg = config["training"]
        loaders = build_dataloaders_from_config(config, splits=splits, repo_root=root)
        for part in ("train", "val"):
            training = part == "train"
            repeats = cfg.get("num_samples", 2) if training else 1
            ids = set(resolve_split_patient_ids(splits, part, fold))
            wanted = Counter({sid: repeats for sid, pid in expected.items() if pid in ids})
            seen = Counter()
            for index, batch in enumerate(loaders[part], 1):
                x, y = batch["image"], batch["mask"]
                studies = batch["study_id"]
                if training:
                    if "pet" in batch or "ct" in batch:
                        raise ValueError("Training batch contains redundant full volumes")
                    spatial = tuple(cfg["patch_size"])
                    count = min(cfg["batch_size"] * repeats, wanted.total() - seen.total())
                else:
                    spatial, count = shapes[studies[0]], 1
                if (
                    x.shape != (count, len(config["data"]["modalities"]), *spatial)
                    or y.shape != (count, 1, *spatial)
                    or len(studies) != count
                ):
                    raise ValueError(f"{name} {part} batch {index}: unexpected dimensions")
                if not torch.isfinite(x).all() or not ((y == 0) | (y == 1)).all():
                    raise ValueError(f"{name} {part} batch {index}: invalid image or mask")
                for sid, pid in zip(studies, batch["patient_id"], strict=True):
                    if sid not in wanted or expected[sid] != pid:
                        raise ValueError(f"{name} {part}: unexpected study or patient")
                seen.update(studies)
                if index == 1:
                    print(f"{name} {part}: image {tuple(x.shape)}, mask {tuple(y.shape)}", flush=True)
                    if not full:
                        return
            if not seen or seen != wanted:
                raise ValueError(f"{name} {part}: missing or repeated samples")
            print(f"{name} {part}: {index} batches, {len(seen)} studies, {seen.total()} samples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--full", action="store_true", help="Check every volume and batch for both baselines.")
    args = parser.parse_args()
    check_fold(Path.cwd(), args.fold, full=args.full)
