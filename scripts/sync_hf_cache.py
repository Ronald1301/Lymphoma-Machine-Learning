"""Build and upload the T14 processed cache from the project's HF dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "lymphoma-ml-uh/fdg-pet-ct-lesions"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
CONFIG_PATH = ROOT / "configs" / "preprocess.yaml"
CACHE_DIR = ROOT / "data" / "processed"
DATA_DIR = ROOT / "data"
OUTPUT_NAMES = ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json")
INPUT_COLUMNS = ("pet_path", "ct_path", "mask_path")
PROVENANCE_PATH = "cache/provenance.json"
INVENTORY_PATH = "cache/cache_manifest.json"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest() -> list[dict[str, str]]:
    with MANIFEST_PATH.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"study_id", "patient_id", "diagnosis", "n_lesions", "include", *INPUT_COLUMNS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest.csv is missing columns: {sorted(missing)}")
        rows = list(reader)
    included = [row for row in rows if row["include"].strip().casefold() in {"true", "1", "yes", "y"}]
    if len(included) != 180:
        raise ValueError(f"Expected 180 included studies, found {len(included)}.")
    identifiers = [row["study_id"].strip() for row in included]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Included study_id values must be present and unique.")
    return included


def _manifest_path_to_hf(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if normalized.startswith("data/raw/"):
        return normalized[len("data/") :]
    raise ValueError(f"Manifest path must start with data/raw/: {value!r}")


def _remote_outputs(study_id: str) -> set[str]:
    return {f"cache/{study_id}/{name}" for name in OUTPUT_NAMES}


def _download_json(
    filename: str, *, revision: str, token: str, local_dir: Path
) -> dict[str, Any]:
    path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        revision=revision,
        token=token,
        local_dir=str(local_dir),
    )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_hf_state(
    reader: HfApi,
    rows: list[dict[str, str]],
    read_token: str,
    manifest_sha256: str,
    config_sha256: str,
) -> tuple[str, set[str], dict[str, dict[str, Any]], dict[str, Any] | None]:
    latest = reader.repo_info(REPO_ID, repo_type="dataset")
    current_files = set(
        reader.list_repo_files(REPO_ID, repo_type="dataset", revision=latest.sha)
    )
    metadata_dir = Path(tempfile.gettempdir()) / "t14-hf-metadata"

    if PROVENANCE_PATH in current_files:
        provenance = _download_json(
            PROVENANCE_PATH, revision=latest.sha, token=read_token, local_dir=metadata_dir
        )
        if provenance.get("manifest_sha256") != manifest_sha256:
            raise RuntimeError("The manifest differs from the one used by the existing cache.")
        if provenance.get("preprocess_config_sha256") != config_sha256:
            raise RuntimeError("preprocess.yaml differs from the existing cache; refusing to mix versions.")
        if INVENTORY_PATH not in current_files:
            raise RuntimeError("cache/provenance.json exists but cache_manifest.json is missing.")
        inventory = _download_json(
            INVENTORY_PATH, revision=latest.sha, token=read_token, local_dir=metadata_dir
        )
        studies = inventory.get("studies", [])
        entries = {item["study_id"]: item for item in studies}
        if len(entries) != len(studies):
            raise RuntimeError("The remote cache inventory contains duplicate study IDs.")
        for study_id, entry in entries.items():
            files = entry.get("files", {})
            if set(files) != set(OUTPUT_NAMES):
                raise RuntimeError(f"Remote inventory for {study_id} does not list all cache files.")
            for name, details in files.items():
                if not isinstance(details.get("bytes"), int) or len(details.get("sha256", "")) != 64:
                    raise RuntimeError(f"Remote inventory has invalid size/hash for {study_id}/{name}.")
        source_revision = str(provenance["source_revision"])
    else:
        if any(path.startswith("cache/") for path in current_files):
            raise RuntimeError("cache/ already contains files without provenance; inspect before continuing.")
        provenance = None
        entries = {}
        source_revision = str(latest.sha)

    source_files = set(
        reader.list_repo_files(REPO_ID, repo_type="dataset", revision=source_revision)
    )
    problems = []
    for row in rows:
        study_id = row["study_id"].strip()
        for column in INPUT_COLUMNS:
            path = _manifest_path_to_hf(row[column])
            if path not in source_files:
                problems.append(f"{study_id}: missing {path}")
    if problems:
        raise FileNotFoundError("HF input paths missing:\n" + "\n".join(problems[:50]))

    included_ids = {row["study_id"].strip() for row in rows}
    entries = {
        study_id: entry
        for study_id, entry in entries.items()
        if study_id in included_ids and _remote_outputs(study_id).issubset(current_files)
    }
    return source_revision, current_files, entries, provenance


def _study_inventory(study_id: str, study_dir: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for name in OUTPUT_NAMES:
        path = study_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing cache output: {path}")
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {"study_id": study_id, "files": files}


def _global_inventory(entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    studies = [entries[key] for key in sorted(entries)]
    total_bytes = sum(info["bytes"] for item in studies for info in item["files"].values())
    return {
        "format_version": 1,
        "study_count": len(studies),
        "total_bytes": total_bytes,
        "studies": studies,
    }


def _provenance(source_revision: str, manifest_sha256: str, config_sha256: str) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    return {
        "format_version": 1,
        "dataset_id": REPO_ID,
        "source_revision": source_revision,
        "manifest_sha256": manifest_sha256,
        "preprocess_config_sha256": config_sha256,
        "processing_commit": commit,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache_path": "cache/<study_id>/",
    }


def _write_batch_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cache_complete(study_dir: Path) -> bool:
    return study_dir.is_dir() and all((study_dir / name).is_file() for name in OUTPUT_NAMES)


def _remove_empty_parents(path: Path, stop: Path) -> None:
    stop = stop.resolve()
    parent = path.parent
    while parent.exists() and parent.resolve() != stop and stop in parent.resolve().parents:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _cleanup_batch(downloaded: list[Path], study_ids: list[str]) -> None:
    raw_root = (DATA_DIR / "raw").resolve()
    for path in downloaded:
        try:
            if path.resolve().is_relative_to(raw_root):
                path.unlink(missing_ok=True)
                _remove_empty_parents(path, raw_root)
        except OSError as error:
            print(f"Cleanup warning for {path}: {error}")
    for study_id in study_ids:
        target = (CACHE_DIR / study_id).resolve()
        if target.parent == CACHE_DIR.resolve():
            shutil.rmtree(target, ignore_errors=True)


def _read_tokens() -> tuple[str, str]:
    read_token = os.environ.get("HF_TOKEN", "").strip()
    write_token = os.environ.get("HF_TOKEN_W", "").strip()
    if not read_token or not write_token:
        raise RuntimeError("Set HF_TOKEN and HF_TOKEN_W through Kaggle Secrets.")
    return read_token, write_token


def _require_negative_control_support() -> None:
    """Stop before downloading data unless the cache pipeline preserves empty negative masks."""
    source = (ROOT / "src" / "lymphoma" / "data" / "make_cache.py").read_text(encoding="utf-8")
    required = "_is_expected_empty_negative_mask" in source
    if not required:
        raise RuntimeError(
            "This repository revision does not yet support the 36 included negative controls with empty masks. "
            "Update/merge the T14 make_cache.py fix, then restart the notebook."
        )


def run(*, dry_run: bool, verify_only: bool, batch_size: int, max_batches: int) -> None:
    read_token, write_token = _read_tokens()
    reader = HfApi(token=read_token)
    writer = HfApi(token=write_token)
    reader.repo_info(REPO_ID, repo_type="dataset")
    writer.repo_info(REPO_ID, repo_type="dataset")

    rows = _read_manifest()
    manifest_sha256 = sha256_file(MANIFEST_PATH)
    config_sha256 = sha256_file(CONFIG_PATH)
    source_revision, remote_files, entries, provenance = _load_hf_state(
        reader, rows, read_token, manifest_sha256, config_sha256
    )
    pending = [row for row in rows if row["study_id"].strip() not in entries]
    print(f"Manifest: {len(rows)} included studies; cache on HF: {len(entries)}; pending: {len(pending)}")
    print(f"Pinned raw-data revision: {source_revision}")
    print("Remote manifest paths verified; this preflight did not download NIfTI volumes.")

    if dry_run:
        return

    if verify_only:
        if pending:
            raise RuntimeError(f"Cannot verify as complete: {len(pending)} studies are pending.")
        inventory = _global_inventory(entries)
        if inventory["study_count"] != 180:
            raise RuntimeError(f"Cache inventory contains {inventory['study_count']} studies, not 180.")
        current_info = reader.repo_info(REPO_ID, repo_type="dataset")
        current_files = set(reader.list_repo_files(REPO_ID, repo_type="dataset", revision=current_info.sha))
        missing = []
        for row in rows:
            study_id = row["study_id"].strip()
            missing.extend(sorted(_remote_outputs(study_id).difference(current_files)))
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} remote outputs; examples: {missing[:10]}")
        if INVENTORY_PATH not in current_files or PROVENANCE_PATH not in current_files:
            raise FileNotFoundError("Remote inventory/provenance files are missing.")
        sample_id = rows[0]["study_id"].strip()
        expected_sha = entries[sample_id]["files"]["pet.nii.gz"]["sha256"]
        verify_dir = Path(tempfile.gettempdir()) / "t14-cache-verify"
        local = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=f"cache/{sample_id}/pet.nii.gz",
            revision=current_info.sha,
            token=read_token,
            local_dir=str(verify_dir),
        )
        if sha256_file(Path(local)) != expected_sha:
            raise RuntimeError("Remote sample volume SHA-256 does not match the inventory.")
        shutil.rmtree(verify_dir, ignore_errors=True)
        print("VERIFIED: 180/180 studies and all five files per study exist in HF.")
        print("Total cache bytes:", inventory["total_bytes"])
        print("SHA-256 download check: passed for", sample_id)
        print(f"Cache location: https://huggingface.co/datasets/{REPO_ID}/tree/main/cache")
        return

    if batch_size < 1 or max_batches < 1:
        raise ValueError("batch_size and max_batches must be positive integers.")
    _require_negative_control_support()
    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    batches = batches[:max_batches]
    print(f"This run will process {sum(len(batch) for batch in batches)} studies in {len(batches)} batches.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    uv = [sys.executable, "-m", "uv"]

    for batch_index, batch in enumerate(batches, start=1):
        study_ids = [row["study_id"].strip() for row in batch]
        downloaded: list[Path] = []
        uploaded = False
        batch_manifest = Path(tempfile.gettempdir()) / f"manifest-t14-{batch_index:03d}.csv"
        staged = Path(tempfile.mkdtemp(prefix="t14-cache-upload-"))
        print(f"\nBatch {batch_index}/{len(batches)} · studies: {study_ids}")
        try:
            for row in batch:
                for column in INPUT_COLUMNS:
                    repo_path = _manifest_path_to_hf(row[column])
                    local = Path(hf_hub_download(
                        repo_id=REPO_ID,
                        repo_type="dataset",
                        filename=repo_path,
                        revision=source_revision,
                        token=read_token,
                        local_dir=str(DATA_DIR),
                    ))
                    expected = DATA_DIR / Path(repo_path)
                    if local.resolve() != expected.resolve():
                        raise RuntimeError(f"Unexpected HF staging path: {local}")
                    downloaded.append(local)

            _write_batch_manifest(batch_manifest, batch)
            for study_id in study_ids:
                local_cache = CACHE_DIR / study_id
                if local_cache.exists() and not _cache_complete(local_cache):
                    shutil.rmtree(local_cache)
                elif _cache_complete(local_cache):
                    metadata = json.loads((local_cache / "meta.json").read_text(encoding="utf-8"))
                    if metadata.get("preprocessing_config_sha256") != config_sha256:
                        shutil.rmtree(local_cache)

            subprocess.run(
                uv + [
                    "run", "python", "-m", "lymphoma.data.make_cache",
                    "--manifest", str(batch_manifest),
                    "--output-dir", str(CACHE_DIR),
                    "--config", str(CONFIG_PATH),
                ],
                cwd=ROOT,
                check=True,
            )

            for row in batch:
                study_id = row["study_id"].strip()
                local_cache = CACHE_DIR / study_id
                if not _cache_complete(local_cache):
                    raise RuntimeError(f"Incomplete cache for {study_id}; this batch will not be uploaded.")
                metadata = json.loads((local_cache / "meta.json").read_text(encoding="utf-8"))
                if metadata.get("study_id") != study_id or metadata.get("preprocessing_config_sha256") != config_sha256:
                    raise RuntimeError(f"Unexpected cache metadata for {study_id}.")
                entries[study_id] = _study_inventory(study_id, local_cache)

            for study_id in study_ids:
                shutil.copytree(CACHE_DIR / study_id, staged / study_id)
            (staged / "cache_manifest.json").write_text(
                json.dumps(_global_inventory(entries), indent=2) + "\n", encoding="utf-8"
            )
            (staged / "provenance.json").write_text(
                json.dumps(_provenance(source_revision, manifest_sha256, config_sha256), indent=2) + "\n",
                encoding="utf-8",
            )
            commit = writer.upload_folder(
                folder_path=str(staged),
                path_in_repo="cache",
                repo_id=REPO_ID,
                repo_type="dataset",
                token=write_token,
                commit_message=f"T14: upload processed cache batch ({len(study_ids)} studies)",
            )
            uploaded_files = set(
                reader.list_repo_files(
                    REPO_ID, repo_type="dataset", revision=getattr(commit, "oid", None)
                )
            )
            missing_uploads = [
                path
                for study_id in study_ids
                for path in _remote_outputs(study_id)
                if path not in uploaded_files
            ]
            if INVENTORY_PATH not in uploaded_files or PROVENANCE_PATH not in uploaded_files:
                missing_uploads.extend([INVENTORY_PATH, PROVENANCE_PATH])
            if missing_uploads:
                raise RuntimeError(
                    "HF accepted the upload but its commit is missing files; local batch was preserved: "
                    + ", ".join(missing_uploads[:10])
                )
            uploaded = True
            print("HF upload committed:", getattr(commit, "oid", "commit created"))
            print(f"Cache inventory progress: {len(entries)}/180 studies")
        finally:
            shutil.rmtree(staged, ignore_errors=True)
            if uploaded:
                _cleanup_batch(downloaded, study_ids)
                batch_manifest.unlink(missing_ok=True)

    print(f"Run finished. Inventory has {len(entries)}/180 studies; remaining: {180 - len(entries)}.")
    if len(entries) < 180:
        print("Rerun the processing command to continue with the next batches.")
    else:
        print("All 180 studies are uploaded. Run --verify-only for the final remote audit.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="check access and all 180 source paths without downloading NIfTI")
    parser.add_argument("--verify-only", action="store_true", help="audit remote outputs and sample SHA-256 without uploading")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-batches", type=int, default=10)
    args = parser.parse_args()
    if args.dry_run and args.verify_only:
        parser.error("--dry-run and --verify-only cannot be combined")
    run(
        dry_run=args.dry_run,
        verify_only=args.verify_only,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
