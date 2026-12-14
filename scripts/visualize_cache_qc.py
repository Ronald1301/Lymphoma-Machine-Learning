"""Render local QC overlays from a processed study cache."""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _write_png(path: Path, rgb: np.ndarray) -> None:
    height, width, _ = rgb.shape
    scanlines = b"".join(b"\x00" + row.tobytes() for row in rgb.astype(np.uint8))
    content = b"\x89PNG\r\n\x1a\n"
    content += _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    content += _chunk(b"IDAT", zlib.compress(scanlines, level=6))
    content += _chunk(b"IEND", b"")
    path.write_bytes(content)


def _panel(image: np.ndarray, mask: np.ndarray, *, hot: bool) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(values, (1, 99))
    scaled = np.zeros_like(values) if high <= low else np.clip((values - low) / (high - low), 0, 1)
    if hot:
        base = np.stack((scaled, scaled * scaled, np.zeros_like(scaled)), axis=-1) * 255
    else:
        base = np.repeat(scaled[..., None], 3, axis=-1) * 255
    overlay = np.zeros_like(base)
    overlay[..., 0], overlay[..., 1] = 255, 80
    base[mask] = 0.35 * base[mask] + 0.65 * overlay[mask]
    return np.flipud(np.rint(base).astype(np.uint8))


def visualize_study(study_dir: Path, output_dir: Path) -> Path:
    """Save PET and CT center-slice views with the reference mask overlaid."""
    study_id = study_dir.name
    pet = nib.load(str(study_dir / "pet.nii.gz"))
    ct = nib.load(str(study_dir / "ct.nii.gz"))
    mask = nib.load(str(study_dir / "mask.nii.gz"))
    for image in (ct, mask):
        if image.shape != pet.shape or not np.allclose(image.affine, pet.affine, atol=1e-4):
            raise ValueError(f"{study_id}: cache volumes are not on the same grid")
    pet_data = np.asanyarray(pet.dataobj)
    ct_data = np.asanyarray(ct.dataobj)
    mask_data = np.asanyarray(mask.dataobj) > 0
    if not mask_data.any():
        raise ValueError(f"{study_id}: empty reference mask")
    z = int(np.argmax(mask_data.sum(axis=(0, 1))))
    pet_panel = _panel(pet_data[:, :, z].T, mask_data[:, :, z].T, hot=True)
    ct_panel = _panel(ct_data[:, :, z].T, mask_data[:, :, z].T, hot=False)
    height = max(pet_panel.shape[0], ct_panel.shape[0])
    width = pet_panel.shape[1] + ct_panel.shape[1] + 8
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    canvas[:pet_panel.shape[0], :pet_panel.shape[1]] = pet_panel
    canvas[:ct_panel.shape[0], pet_panel.shape[1] + 8:] = ct_panel
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"qc_{study_id}.png"
    _write_png(output, canvas)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/visual_qc"))
    parser.add_argument("--studies", nargs="*", help="study IDs; default is all cached studies")
    args = parser.parse_args()
    study_dirs = [args.cache_dir / study for study in args.studies] if args.studies else sorted(path for path in args.cache_dir.iterdir() if path.is_dir())
    for study_dir in study_dirs:
        print(visualize_study(study_dir, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
