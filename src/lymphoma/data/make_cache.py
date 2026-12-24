"""Create a local, contract-compatible cache from the project manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
from collections.abc import Iterable, Iterator

import nibabel as nib
import numpy as np

LOGGER = logging.getLogger(__name__)
MODALITY_PATH_COLUMNS = {
    "pet_path": ("pet_path", "PET Path", "PET_path"),
    "ct_path": ("ct_path", "CT Path", "CT_path"),
    "mask_path": ("mask_path", "Mask Path", "SEG Path", "SEG_path"),
}
IDENTIFIER_COLUMNS = {
    "patient_id": ("patient_id", "Subject ID", "Patient ID"),
    "study_id": ("study_id", "Study UID", "Study ID"),
}
OUTPUT_FILES = ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json")


@dataclass(frozen=True)
class CacheStudy:
    """Image paths and identifiers for one manifest study."""

    study_id: str
    patient_id: str
    pet_path: Path | None
    ct_path: Path | None
    mask_path: Path | None


def repository_root() -> Path:
    """Return repository root from this module's location."""
    return Path(__file__).resolve().parents[3]


def _column(row: dict[str, str], aliases: tuple[str, ...]) -> str:
    normalized = {key.strip().casefold(): value for key, value in row.items() if key}
    for alias in aliases:
        value = normalized.get(alias.casefold(), "")
        if value and value.strip():
            return value.strip()
    return ""


def _resolve_path(value: str, manifest_path: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    root_relative = repository_root() / path
    if root_relative.exists():
        return root_relative
    return manifest_path.parent / path


def _parse_bool(value: str, field: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Missing or invalid {field} value: {value!r}")


def _is_expected_empty_negative_mask(
    row: dict[str, str], reasons: list[str]
) -> bool:
    """Allow an empty lesion mask only for a labeled negative control."""
    if reasons != ["Empty mask"]:
        return False
    diagnosis = _column(row, ("diagnosis",)).strip().casefold()
    lesion_count = _column(row, ("n_lesions", "number_of_lesions"))
    try:
        no_lesions = float(lesion_count) == 0.0
    except (TypeError, ValueError):
        no_lesions = False
    return diagnosis == "negative" and no_lesions


def _safe_cache_name(identifier: str) -> str:
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", identifier.strip()).strip(" .")
    if not safe or safe in {".", ".."}:
        raise ValueError(f"Invalid cache identifier: {identifier!r}")
    return safe


def _row_study(row: dict[str, str], manifest_path: Path, row_number: int) -> tuple[CacheStudy, str]:
    patient_id = _column(row, IDENTIFIER_COLUMNS["patient_id"])
    study_id = _column(row, IDENTIFIER_COLUMNS["study_id"])
    if not study_id:
        study_id = patient_id or f"study-{row_number}"
    if not patient_id:
        patient_id = study_id
    study = CacheStudy(
        study_id=study_id,
        patient_id=patient_id,
        pet_path=_resolve_path(_column(row, MODALITY_PATH_COLUMNS["pet_path"]), manifest_path),
        ct_path=_resolve_path(_column(row, MODALITY_PATH_COLUMNS["ct_path"]), manifest_path),
        mask_path=_resolve_path(_column(row, MODALITY_PATH_COLUMNS["mask_path"]), manifest_path),
    )
    return study, _safe_cache_name(study_id)


def _progress(iterable: Iterable[dict[str, str]], total: int) -> Iterator[dict[str, str]]:
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iter(iterable)
    return iter(tqdm(iterable, total=total, desc="Caching studies", unit="study"))


def _is_complete(study_dir: Path) -> bool:
    return study_dir.is_dir() and all((study_dir / name).is_file() for name in OUTPUT_FILES)


def _process_row(
    row: dict[str, str], row_number: int, manifest_path: Path, output_dir: Path,
    preprocess_config: dict[str, object], config_sha256: str,
) -> tuple[str, str | None]:
    study, cache_name = _row_study(row, manifest_path, row_number)
    study_dir = output_dir / cache_name
    include = _column(row, ("include",))
    if include and not _parse_bool(include, "include"):
        return "excluded", "Manifest include=false"
    if _is_complete(study_dir):
        return "cached", None
    if study_dir.exists():
        return "skipped", "Incomplete existing cache directory; remove it before rebuilding"
    if not all((study.pet_path, study.ct_path, study.mask_path)):
        return "skipped", "Missing one or more input volume paths"
    assert study.pet_path is not None and study.ct_path is not None and study.mask_path is not None

    from lymphoma.data.quality_control import Study, check_study
    from lymphoma.data.preprocess import preprocess_pet, preprocess_study

    qc_study = Study(study.study_id, study.patient_id, study.pet_path, study.ct_path, study.mask_path)
    qc_result = check_study(qc_study)
    if qc_result.reasons and not _is_expected_empty_negative_mask(row, qc_result.reasons):
        return "skipped", "; ".join(qc_result.reasons)
    if qc_result.reasons:
        LOGGER.info("Accepting an empty mask for negative control %s", study.study_id)

    try:
        suv_flag = _column(row, ("suv_available", "SUV available"))
        is_suv = _parse_bool(suv_flag, "suv_available")
        weight = _column(row, ("patient_weight_kg", "weight_kg", "Patient Weight (kg)"))
        dose = _column(row, ("injected_dose_bq", "dose_bq", "Injected Dose (Bq)"))
        elapsed = _column(row, ("elapsed_seconds", "injection_to_scan_seconds"))
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{cache_name}.", dir=output_dir) as temp:
            temp_dir = Path(temp)
            pet_input = study.pet_path
            if not is_suv:
                _, suv_input = preprocess_pet(
                    study.pet_path, temp_dir / "normalized_source_pet.nii.gz",
                    temp_dir / "source_suv.nii.gz", is_suv=False,
                    patient_weight_kg=float(weight) if weight else None,
                    injected_dose_bq=float(dose) if dose else None,
                    elapsed_seconds=float(elapsed) if elapsed else 0.0,
                )
                pet_input = suv_input
            outputs = preprocess_study(
                study.ct_path, pet_input, study.mask_path, temp_dir / "processed",
                **preprocess_config,
            )
            images = [nib.load(str(outputs[name])) for name in ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz")]
            reference = images[0]
            for name, image in zip(OUTPUT_FILES[:4], images, strict=True):
                if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4):
                    raise ValueError(f"Processed geometry mismatch in {name}")
            spacing = np.asarray(reference.header.get_zooms()[:3], dtype=float)
            target = preprocess_config["target_spacing_mm"]
            target_spacing = np.repeat(float(target), 3) if isinstance(target, (int, float)) else np.asarray(target, dtype=float)
            if not np.allclose(spacing, target_spacing, atol=1e-3):
                raise ValueError(f"Processed spacing {spacing.tolist()} != target {target_spacing.tolist()}")
            metadata = {
                "patient_id": study.patient_id,
                "study_id": study.study_id,
                "preprocessing": preprocess_config,
                "preprocessing_config_sha256": config_sha256,
                "spacing_mm": spacing.tolist(),
                "shape": list(reference.shape),
                "source_files": {"pet": study.pet_path.name, "ct": study.ct_path.name, "mask": study.mask_path.name},
            }
            (temp_dir / "processed" / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.replace(temp_dir / "processed", study_dir)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        LOGGER.warning("Skipping %s: %s", study.study_id, error)
        return "skipped", str(error)
    return "created", None


def make_cache(manifest_path: Path, output_dir: Path, config_path: Path | None = None) -> dict[str, int]:
    """Generate contract-compatible 3 mm study caches using the T12/T13 pipeline."""
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    config_path = config_path or repository_root() / "configs" / "preprocess.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")
    from lymphoma.data.preprocess import load_preprocess_config
    preprocess_config = load_preprocess_config(Path(config_path))
    config_sha256 = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()

    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = {name.casefold() for name in (reader.fieldnames or [])}
        for aliases in MODALITY_PATH_COLUMNS.values():
            if not any(alias.casefold() in columns for alias in aliases):
                raise ValueError(f"Manifest missing required path column: {aliases[0]}")
        rows = list(reader)
    names = [_row_study(row, manifest_path, i)[1] for i, row in enumerate(rows, start=1)]
    if len(set(names)) != len(names):
        raise ValueError("Manifest contains duplicate study IDs; cache directories collide.")

    counts = {"created": 0, "cached": 0, "skipped": 0, "excluded": 0}
    for row_number, row in enumerate(_progress(rows, len(rows)), start=1):
        status, reason = _process_row(row, row_number, manifest_path, output_dir, preprocess_config, config_sha256)
        counts[status] += 1
        if reason:
            LOGGER.warning("%s: %s", _column(row, IDENTIFIER_COLUMNS["study_id"]) or row_number, reason)
    return counts


def main() -> None:
    """Create the ignored local processed-volume cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    root = repository_root()
    parser.add_argument("--manifest", type=Path, default=root / "data" / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--config", type=Path, default=root / "configs" / "preprocess.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    counts = make_cache(args.manifest, args.output_dir, args.config)
    LOGGER.info("Cache complete: %(created)d created, %(cached)d already cached, %(skipped)d failed QC/processing, %(excluded)d excluded.", counts)


if __name__ == "__main__":
    main()
