"""Stage the selected fold's processed cache from Hugging Face in cloud storage.

The complete cache remains in the Hugging Face dataset. This command downloads
only the train/validation studies selected by ``splits.json`` into the current
Kaggle or Colab runtime so the existing MONAI DataLoader can consume them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "lymphoma-ml-uh/fdg-pet-ct-lesions"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
SPLITS_PATH = ROOT / "data" / "splits" / "splits.json"
CONFIG_PATH = ROOT / "configs" / "preprocess.yaml"
INVENTORY_PATH = "cache/cache_manifest.json"
PROVENANCE_PATH = "cache/provenance.json"
CACHE_FILES = ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 using bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def _included_manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"study_id", "patient_id", "include"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest.csv is missing columns: {sorted(missing)}")
        rows = [
            row for row in reader
            if str(row.get("include", "")).strip().casefold() in {"true", "1", "yes", "y"}
        ]

    ids = [row["study_id"].strip() for row in rows]
    if (
        not ids
        or any(not value or not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Included study_id values must be present, nonempty, and unique.")
    return rows


def _fold_studies(
    rows: list[dict[str, str]], splits_path: Path, fold: int
) -> tuple[list[dict[str, str]], set[str], set[str]]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if splits.get("mode") != "5fold":
        raise ValueError("Only the agreed 5fold split is supported by this cache fetcher.")
    if splits.get("seed") != 13:
        raise ValueError("The cloud cache fetcher requires the frozen project split with seed 13.")
    fold_data = splits.get("folds", {}).get(str(fold))
    if not isinstance(fold_data, dict):
        raise ValueError(f"Fold {fold} is not present in splits.json.")

    def read_ids(name: str) -> set[str]:
        values = fold_data.get(name, [])
        if not isinstance(values, list) or any(not str(value).strip() for value in values):
            raise ValueError(f"folds.{fold}.{name} must be a list of patient IDs.")
        normalized = [str(value).strip() for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"folds.{fold}.{name} contains duplicate patient IDs.")
        return set(normalized)

    train_ids = read_ids("train")
    val_ids = read_ids("val")
    test_values = splits.get("test", [])
    if not isinstance(test_values, list):
        raise ValueError("splits.json test must be a list of patient IDs.")
    test_ids = {str(value) for value in test_values}
    if train_ids & val_ids or (train_ids | val_ids) & test_ids:
        raise ValueError("Patient leakage detected between train, validation, and test.")

    selected_patient_ids = train_ids | val_ids
    included_patient_ids = {row["patient_id"].strip() for row in rows}
    missing_patients = selected_patient_ids - included_patient_ids
    if missing_patients:
        raise ValueError(
            "Fold patients absent from included manifest rows: "
            + ", ".join(sorted(missing_patients)[:10])
        )

    selected = [row for row in rows if row["patient_id"].strip() in selected_patient_ids]
    if not selected:
        raise ValueError(f"Fold {fold} selected no included studies.")
    if any(row["patient_id"].strip() in test_ids for row in selected):
        raise ValueError("A test patient was selected for cloud staging.")
    return selected, train_ids, val_ids


def _read_remote_json(
    filename: str, *, revision: str, token: str | bool, local_dir: Path
) -> dict[str, Any]:
    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        revision=revision,
        token=token,
        local_dir=str(local_dir),
    )
    value = json.loads(Path(downloaded).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Remote metadata is not a JSON object: {filename}")
    return value


def _validate_remote_state(
    api: HfApi,
    token: str | bool,
    manifest_path: Path,
    config_path: Path,
    selected: list[dict[str, str]],
    metadata_dir: Path,
) -> tuple[str, str, dict[str, dict[str, Any]]]:
    revision = str(api.repo_info(REPO_ID, repo_type="dataset").sha)
    inventory = _read_remote_json(
        INVENTORY_PATH, revision=revision, token=token, local_dir=metadata_dir
    )
    provenance = _read_remote_json(
        PROVENANCE_PATH, revision=revision, token=token, local_dir=metadata_dir
    )

    if provenance.get("dataset_id") != REPO_ID:
        raise ValueError("Remote cache provenance names a different Hugging Face dataset.")
    if provenance.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Local data/manifest.csv differs from the version used for this cache.")
    if provenance.get("preprocess_config_sha256") != sha256_file(config_path):
        raise ValueError("configs/preprocess.yaml differs from the version used for this cache.")
    source_revision = provenance.get("source_revision")
    if not isinstance(source_revision, str) or not source_revision:
        raise ValueError("Remote cache provenance does not pin its source data revision.")

    studies = inventory.get("studies")
    if not isinstance(studies, list):
        raise ValueError("Remote cache inventory is missing its studies list.")
    entries: dict[str, dict[str, Any]] = {}
    for entry in studies:
        if not isinstance(entry, dict) or not isinstance(entry.get("study_id"), str):
            raise ValueError("Remote cache inventory contains a malformed study entry.")
        study_id = entry["study_id"]
        if study_id in entries:
            raise ValueError(f"Duplicate study in remote cache inventory: {study_id}")
        files = entry.get("files")
        if not isinstance(files, dict) or set(files) != set(CACHE_FILES):
            raise ValueError(f"Remote inventory is incomplete for study {study_id}.")
        for name, details in files.items():
            if (
                not isinstance(details, dict)
                or not isinstance(details.get("bytes"), int)
                or details["bytes"] <= 0
                or not isinstance(details.get("sha256"), str)
                or not SHA256_PATTERN.fullmatch(details["sha256"])
            ):
                raise ValueError(f"Invalid size or SHA-256 for {study_id}/{name}.")
        entries[study_id] = entry

    if inventory.get("study_count") != len(entries):
        raise ValueError("Remote cache inventory study_count does not match its entries.")
    total_bytes = sum(
        item["files"][name]["bytes"] for item in entries.values() for name in CACHE_FILES
    )
    if inventory.get("total_bytes") != total_bytes:
        raise ValueError("Remote cache inventory total_bytes does not match its entries.")

    expected_ids = {row["study_id"].strip() for row in _included_manifest_rows(manifest_path)}
    if set(entries) != expected_ids:
        missing = sorted(expected_ids - set(entries))
        extra = sorted(set(entries) - expected_ids)
        raise ValueError(
            f"Remote cache does not match the included manifest (missing={missing[:5]}, extra={extra[:5]})."
        )

    selected_ids = {row["study_id"].strip() for row in selected}
    return revision, source_revision, {study_id: entries[study_id] for study_id in selected_ids}


def _cloud_output_root(output_dir: Path) -> Path:
    roots: list[Path] = []
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        roots.append(Path("/kaggle/working"))
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_BACKEND_VERSION"):
        roots.append(Path("/content"))
    target = output_dir.resolve()
    for root in roots:
        resolved_root = root.resolve()
        if target == resolved_root or resolved_root in target.parents:
            return resolved_root
    raise RuntimeError(
        "Cache volumes may only be staged in Kaggle /kaggle/working or Colab /content. "
        "The laptop must not hold a persistent processed cache."
    )


def _stage_marker(revision: str, fold: int, ids: set[str]) -> dict[str, Any]:
    return {
        "dataset_id": REPO_ID,
        "revision": revision,
        "fold": fold,
        "selected_study_ids_sha256": sha256_bytes("\n".join(sorted(ids)).encode("utf-8")),
    }


def _download_selected(
    *,
    token: str | bool,
    revision: str,
    source_revision: str,
    fold: int,
    entries: dict[str, dict[str, Any]],
    output_dir: Path,
    cloud_root: Path,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    if cloud_root not in output_dir.parents:
        raise RuntimeError("Output path escaped the cloud runtime's working directory.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    selected_ids = set(entries)
    marker_value = _stage_marker(revision, fold, selected_ids)
    staging = output_dir.parent / f".t14-hf-cache-fold-{fold}"
    marker = staging / "resume.json"
    if staging.exists():
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != marker_value:
            raise RuntimeError(
                f"Staging directory {staging} does not match this fold/revision. "
                "Inspect and remove that exact temporary staging directory before retrying."
            )
    else:
        staging.mkdir()
        marker.write_text(json.dumps(marker_value, indent=2) + "\n", encoding="utf-8")

    total_files = len(selected_ids) * len(CACHE_FILES)
    total_bytes = sum(
        entry["files"][name]["bytes"] for entry in entries.values() for name in CACHE_FILES
    )
    staged_files: list[dict[str, Any]] = []
    reused = 0
    bytes_materialized = 0

    for index, study_id in enumerate(sorted(selected_ids), start=1):
        study_files = entries[study_id]["files"]
        for name in CACHE_FILES:
            expected = study_files[name]
            target = output_dir / study_id / name
            if target.exists() and not target.is_file():
                raise RuntimeError(f"Expected a file path but found another filesystem entry: {target}")
            if target.is_file():
                if target.stat().st_size != expected["bytes"] or sha256_file(target) != expected["sha256"]:
                    raise RuntimeError(f"Existing cloud file failed SHA-256 verification: {target}")
                reused += 1
            else:
                downloaded = Path(hf_hub_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    filename=f"cache/{study_id}/{name}",
                    revision=revision,
                    token=token,
                    local_dir=str(staging),
                ))
                if (
                    not downloaded.is_file()
                    or downloaded.stat().st_size != expected["bytes"]
                    or sha256_file(downloaded) != expected["sha256"]
                ):
                    raise RuntimeError(
                        f"Downloaded file failed size/SHA-256 verification: {study_id}/{name}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(downloaded, target)
                bytes_materialized += expected["bytes"]

            staged_files.append({
                "study_id": study_id,
                "file": name,
                "bytes": expected["bytes"],
                "sha256": expected["sha256"],
            })
        if index % 10 == 0 or index == len(selected_ids):
            print(f"Verified {index}/{len(selected_ids)} selected studies.")

    receipt = {
        "format_version": 1,
        "dataset_id": REPO_ID,
        "dataset_revision": revision,
        "source_revision": source_revision,
        "fold": fold,
        "study_count": len(selected_ids),
        "file_count": total_files,
        "cache_bytes": total_bytes,
        "bytes_newly_materialized_this_run": bytes_materialized,
        "files_reused_from_cloud_working_directory": reused,
        "files": staged_files,
    }
    receipt_path = output_dir / "hf_cache_fold_manifest.json"
    temp_receipt = receipt_path.with_suffix(".json.tmp")
    temp_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_receipt, receipt_path)
    shutil.rmtree(staging)
    print(f"Staged {total_files} files ({total_bytes:,} bytes) for {len(selected_ids)} studies.")
    print(f"Newly materialized in this runtime: {bytes_materialized:,} bytes; reused: {reused} files.")
    print(f"Cloud-only receipt: {receipt_path}")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(5), help="5-fold split index (0-4).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--splits", type=Path, default=SPLITS_PATH)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Check remote metadata and report the selected bytes only.")
    parser.add_argument("--anonymous", action="store_true", help="Read the public cache without credentials.")
    args = parser.parse_args()

    token = False if args.anonymous else os.environ.get("HF_TOKEN", "").strip()
    if token == "":
        raise RuntimeError("Set the Hugging Face read token in the HF_TOKEN environment variable / Kaggle Secret.")
    for path in (args.manifest, args.splits, args.config):
        if not path.is_file():
            raise FileNotFoundError(path)

    rows = _included_manifest_rows(args.manifest)
    selected, train_ids, val_ids = _fold_studies(rows, args.splits, args.fold)
    api = HfApi(token=token)
    with tempfile.TemporaryDirectory(prefix="t14-hf-metadata-") as temp:
        revision, source_revision, entries = _validate_remote_state(
            api,
            token,
            args.manifest,
            args.config,
            selected,
            Path(temp),
        )

    total_bytes = sum(
        entry["files"][name]["bytes"] for entry in entries.values() for name in CACHE_FILES
    )
    print(f"HF cache revision: {revision}")
    print(f"Fold {args.fold}: {len(train_ids)} train + {len(val_ids)} validation patients.")
    print(f"Selected by the frozen split: {len(selected)} studies, {len(entries) * len(CACHE_FILES)} files.")
    print(f"Expected staged cache size from the remote inventory: {total_bytes:,} bytes.")
    print("Test patients and patients outside this fold's train/validation lists are not downloaded.")
    if args.dry_run:
        return 0

    cloud_root = _cloud_output_root(args.output_dir)
    _download_selected(
        token=token,
        revision=revision,
        source_revision=source_revision,
        fold=args.fold,
        entries=entries,
        output_dir=args.output_dir,
        cloud_root=cloud_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
