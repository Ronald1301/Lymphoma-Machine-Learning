from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from lymphoma.data.dataset import (
    build_dataloader,
    build_study_records,
    build_transforms,
    load_manifest,
    load_splits,
    resolve_split_patient_ids,
    select_studies,
)
from monai.transforms import Compose, RandFlipd, RandRotated


def _write_nifti(path: Path, data: np.ndarray, spacing: tuple[float, float, float] = (3.0, 3.0, 3.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    image = nib.Nifti1Image(np.asarray(data), affine)
    image.header.set_zooms(spacing)
    nib.save(image, str(path))


def _make_processed_case(
    processed_dir: Path,
    study_id: str,
    *,
    shape: tuple[int, int, int] = (32, 32, 32),
    with_lesion: bool = True,
) -> None:
    rng = np.random.default_rng(abs(hash(study_id)) % (2**32))
    pet = rng.normal(loc=0.2, scale=0.1, size=shape).astype(np.float32)
    ct = rng.normal(loc=0.0, scale=0.2, size=shape).astype(np.float32)
    suv = np.clip(rng.normal(loc=1.0, scale=0.5, size=shape), 0, None).astype(np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    if with_lesion:
        mask[10:14, 10:14, 10:14] = 1
        pet[10:14, 10:14, 10:14] += 1.5
        suv[10:14, 10:14, 10:14] += 5.0

    case_dir = processed_dir / study_id
    _write_nifti(case_dir / "pet.nii.gz", pet)
    _write_nifti(case_dir / "ct.nii.gz", ct)
    _write_nifti(case_dir / "suv.nii.gz", suv)
    _write_nifti(case_dir / "mask.nii.gz", mask)


def _make_manifest(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> Path:
    frame = _make_manifest(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _write_splits(path: Path, data: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _sample_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    processed_dir = tmp_path / "data" / "processed"
    studies = [
        ("P001", "P001_01", True, True),
        ("P002", "P002_01", True, True),
        ("P003", "P003_01", True, False),
        ("P004", "P004_01", True, True),
        ("P005", "P005_01", False, True),  # excluded
    ]
    rows = []
    for patient_id, study_id, include, with_lesion in studies:
        _make_processed_case(processed_dir, study_id, with_lesion=with_lesion)
        rows.append(
            {
                "patient_id": patient_id,
                "study_id": study_id,
                "diagnosis": "lymphoma",
                "include": include,
                "exclude_reason": "" if include else "qc",
            }
        )

    manifest_path = _write_manifest(tmp_path / "data" / "manifest_lymphoma.csv", rows)
    splits_path = _write_splits(
        tmp_path / "data" / "splits" / "splits.json",
        {
            "seed": 13,
            "mode": "holdout",
            "train": ["P001", "P002", "P003"],
            "val": ["P004"],
            "test": ["P005"],
            "folds": {},
        },
    )
    return manifest_path, splits_path, processed_dir


def test_load_manifest_and_select_studies_filters_include_and_split(tmp_path: Path):
    manifest_path, _, _ = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)

    selected = select_studies(manifest, ["P001", "P002", "P005"], include_only=True)

    assert selected["patient_id"].tolist() == ["P001", "P002"]
    assert selected["study_id"].tolist() == ["P001_01", "P002_01"]


def test_resolve_split_patient_ids_supports_holdout_and_5fold(tmp_path: Path):
    splits = {
        "seed": 13,
        "mode": "5fold",
        "train": [],
        "val": [],
        "test": ["P099"],
        "folds": {
            "0": {"train": ["P001", "P002"], "val": ["P003"]},
            "1": {"train": ["P003", "P001"], "val": ["P002"]},
        },
    }

    assert resolve_split_patient_ids(splits, "train", fold=0) == ["P001", "P002"]
    assert resolve_split_patient_ids(splits, "val", fold=1) == ["P002"]
    assert resolve_split_patient_ids(splits, "test", fold=1) == ["P099"]


def test_build_study_records_uses_contract_processed_layout(tmp_path: Path):
    manifest_path, splits_path, processed_dir = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)

    train_ids = resolve_split_patient_ids(splits, "train")
    records = build_study_records(
        manifest,
        train_ids,
        processed_dir=processed_dir,
        modalities=["pet", "ct"],
    )

    assert len(records) == 3
    assert records[0]["patient_id"] == "P001"
    assert records[0]["study_id"] == "P001_01"
    assert Path(records[0]["pet"]) == processed_dir / "P001_01" / "pet.nii.gz"
    assert Path(records[0]["ct"]) == processed_dir / "P001_01" / "ct.nii.gz"
    assert Path(records[0]["mask"]) == processed_dir / "P001_01" / "mask.nii.gz"
    assert Path(records[0]["pet"]).is_file()
    # no leakage: val/test-only patient not present
    assert all(r["patient_id"] in {"P001", "P002", "P003"} for r in records)


def test_build_dataloader_train_yields_patches_with_expected_shape_and_channels(tmp_path: Path):
    manifest_path, splits_path, processed_dir = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)
    train_ids = resolve_split_patient_ids(splits, "train")
    records = build_study_records(manifest, train_ids, processed_dir, modalities=["pet", "ct"])

    loader = build_dataloader(
        records,
        train=True,
        batch_size=2,
        patch_size=(16, 16, 16),
        positive_ratio=0.6,
        modalities=["pet", "ct"],
        num_samples=1,
        num_workers=0,
        seed=13,
    )

    batch = next(iter(loader))
    image = batch["image"]
    mask = batch["mask"]

    assert image.shape == (2, 2, 16, 16, 16)
    assert mask.shape == (2, 1, 16, 16, 16)
    assert image.dtype.is_floating_point
    assert mask.dtype.is_floating_point
    assert batch["study_id"][0] in {"P001_01", "P002_01", "P003_01"}


@pytest.mark.parametrize("modalities", [("pet",), ("pet", "ct")])
def test_train_batches_patches_from_different_volume_shapes(tmp_path: Path, modalities):
    manifest, _, processed = _sample_fixture(tmp_path)
    _make_processed_case(processed, "P002_01", shape=(24, 30, 36))
    records = build_study_records(
        load_manifest(manifest), ["P001", "P002"], processed, modalities=modalities
    )
    loader = build_dataloader(
        records, train=True, batch_size=2, num_samples=2, patch_size=(16, 16, 16),
        modalities=modalities,
    )

    batch = next(iter(loader))
    assert batch["image"].shape == (4, len(modalities), 16, 16, 16)
    assert batch["mask"].shape == (4, 1, 16, 16, 16)
    assert sorted(batch["patient_id"]) == ["P001", "P001", "P002", "P002"]
    assert "pet" not in batch and "ct" not in batch


def test_augmentations_are_included_only_for_training():
    train_transforms = build_transforms(train=True)
    validation_transforms = build_transforms(train=False)
    train_augmentation = next(
        transform
        for transform in train_transforms.transforms
        if isinstance(transform, Compose)
    )

    assert any(
        isinstance(transform, (RandFlipd, RandRotated))
        for transform in train_augmentation.transforms
    )
    assert not any(
        isinstance(transform, Compose)
        for transform in validation_transforms.transforms
    )


def test_check_cached_fold_quick_and_full(tmp_path: Path, capsys):
    import yaml
    from lymphoma.data.check_fold import check_fold

    manifest, splits, processed = _sample_fixture(tmp_path)
    manifest.rename(manifest.with_name("manifest.csv"))
    fold = {"train": ["P001", "P002", "P003"], "val": ["P004"]}
    split = {"mode": "5fold", "folds": {"2": fold}, "test": ["P005"]}
    _write_splits(splits, split)
    _make_processed_case(processed, "P002_01", shape=(20, 24, 30))
    files = []
    for directory in processed.iterdir():
        if directory.name == "P005_01":
            continue
        (directory / "meta.json").write_text("{}")
        files.extend({"study_id": directory.name, "file": p.name} for p in directory.iterdir())
    receipt = {"fold": 2, "study_count": 4, "file_count": 20, "files": files,
               "dataset_revision": "synthetic", "cache_bytes": 123}
    (processed / "hf_cache_fold_manifest.json").write_text(json.dumps(receipt))
    (tmp_path / "configs").mkdir()
    for name in ("petct", "petonly"):
        path = Path(__file__).parents[1] / "configs" / f"baseline_{name}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["training"]["patch_size"] = [16] * 3
        (tmp_path / "configs" / path.name).write_text(yaml.safe_dump(config))

    check_fold(tmp_path, 2, full=False)
    assert "petonly" not in capsys.readouterr().out
    check_fold(tmp_path, 2, full=True)
    output = capsys.readouterr().out
    for name in ("petct", "petonly"):
        assert f"{name} train: 2 batches, 3 studies, 6 samples" in output
        assert f"{name} val: 1 batches, 1 studies, 1 samples" in output

    _write_nifti(processed / "P004_01" / "mask.nii.gz", np.full((32,) * 3, 2, np.uint8))
    with pytest.raises(ValueError, match="binary"):
        check_fold(tmp_path, 2, full=True)
    split["test"].append("P004")
    _write_splits(splits, split)
    with pytest.raises(ValueError, match="overlap"):
        check_fold(tmp_path, 2, full=True)
    split["test"].remove("P004")
    _write_splits(splits, split)
    files.pop()
    (processed / "hf_cache_fold_manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="receipt"):
        check_fold(tmp_path, 2, full=False)


def test_build_dataloader_supports_pet_only_and_80_cubic_patches(tmp_path: Path):
    manifest_path, splits_path, processed_dir = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)
    train_ids = resolve_split_patient_ids(splits, "train")
    records = build_study_records(manifest, train_ids, processed_dir, modalities=["pet"])

    loader = build_dataloader(
        records,
        train=True,
        batch_size=1,
        patch_size=(8, 8, 8),
        positive_ratio=0.6,
        modalities=["pet"],
        num_samples=1,
        num_workers=0,
        seed=13,
    )

    batch = next(iter(loader))
    assert batch["image"].shape == (1, 1, 8, 8, 8)
    assert batch["mask"].shape == (1, 1, 8, 8, 8)


def test_positive_ratio_sampling_produces_mixed_positive_and_negative_patches(tmp_path: Path):
    manifest_path, splits_path, processed_dir = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)
    # use only cases with lesions so positives are possible
    records = build_study_records(manifest, ["P001", "P002", "P004"], processed_dir, modalities=["pet", "ct"])

    loader = build_dataloader(
        records,
        train=True,
        batch_size=1,
        patch_size=(8, 8, 8),
        positive_ratio=0.6,
        modalities=["pet", "ct"],
        num_samples=2,
        num_workers=0,
        seed=13,
    )

    positives = 0
    negatives = 0
    # collect several patches
    for i, batch in enumerate(loader):
        mask = batch["mask"]
        # num_samples may come back as extra items in batch dim depending on collate
        for b in range(mask.shape[0]):
            if mask[b].max().item() > 0:
                positives += 1
            else:
                negatives += 1
        if positives > 0 and negatives > 0:
            break
        if i >= 20:
            break

    assert positives > 0
    assert negatives > 0


def test_validation_loader_loads_full_volumes(tmp_path: Path):
    manifest_path, splits_path, processed_dir = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)
    val_ids = resolve_split_patient_ids(splits, "val")
    records = build_study_records(manifest, val_ids, processed_dir, modalities=["pet", "ct"])

    loader = build_dataloader(
        records,
        train=False,
        batch_size=2,  # should be forced to 1 for val
        patch_size=(16, 16, 16),
        positive_ratio=0.6,
        modalities=["pet", "ct"],
        num_samples=1,
        num_workers=0,
        seed=13,
    )

    batch = next(iter(loader))
    assert batch["image"].shape[0] == 1
    assert batch["image"].shape[1] == 2
    assert batch["mask"].shape[1] == 1
    # full volume shape from fixture
    assert batch["image"].shape[2:] == (32, 32, 32)


def test_missing_processed_volume_raises_instead_of_falling_back_to_raw(tmp_path: Path):
    manifest_path, _, processed_dir = _sample_fixture(tmp_path)
    # Manifiesto con ruta cruda válida: aun así no debe usarse si falta el procesado.
    raw_pet = tmp_path / "raw" / "P001_01" / "SUV.nii.gz"
    _write_nifti(raw_pet, np.zeros((4, 4, 4), dtype=np.float32))
    frame = pd.read_csv(manifest_path)
    frame["pet_path"] = ""
    frame.loc[frame["study_id"] == "P001_01", "pet_path"] = str(raw_pet)
    frame.to_csv(manifest_path, index=False)
    (processed_dir / "P001_01" / "pet.nii.gz").unlink()

    manifest = load_manifest(manifest_path)
    with pytest.raises(FileNotFoundError, match="P001_01"):
        build_study_records(
            manifest,
            ["P001"],
            processed_dir=processed_dir,
            modalities=["pet", "ct"],
        )


def _collect_batches(loader) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    images: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for batch in loader:
        images.append(batch["image"].clone())
        masks.append(batch["mask"].clone())
    return images, masks


def _train_loader(records, seed: int, *, num_samples: int = 2):
    return build_dataloader(
        records,
        train=True,
        batch_size=1,
        patch_size=(16, 16, 16),
        positive_ratio=0.6,
        modalities=["pet", "ct"],
        num_samples=num_samples,
        num_workers=0,
        seed=seed,
    )


def _train_records(tmp_path: Path):
    manifest_path, splits_path, processed_dir = _sample_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    splits = load_splits(splits_path)
    train_ids = resolve_split_patient_ids(splits, "train")
    return build_study_records(
        manifest, train_ids, processed_dir, modalities=["pet", "ct"]
    )


def test_same_seed_produces_identical_random_crops(tmp_path: Path):
    records = _train_records(tmp_path)

    images_a, masks_a = _collect_batches(_train_loader(records, seed=13))
    images_b, masks_b = _collect_batches(_train_loader(records, seed=13))

    assert len(images_a) == len(images_b)
    for left, right in zip(images_a, images_b):
        assert torch.equal(left, right)
    for left, right in zip(masks_a, masks_b):
        assert torch.equal(left, right)


def test_different_seeds_produce_different_random_crops(tmp_path: Path):
    records = _train_records(tmp_path)

    images_13, _ = _collect_batches(_train_loader(records, seed=13))
    images_14, _ = _collect_batches(_train_loader(records, seed=14))

    assert any(
        not torch.equal(left, right) for left, right in zip(images_13, images_14)
    )
