"""Create or validate a SHA-256 inventory for a processed volume cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


VOLUME_NAMES = ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json")


def inventory(cache_dir: Path) -> dict[str, object]:
    """Return a stable file inventory with integrity hashes and total bytes."""
    studies = []
    for study_dir in sorted(path for path in cache_dir.iterdir() if path.is_dir()):
        files = {}
        for name in VOLUME_NAMES:
            path = study_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing cache file: {path}")
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(chunk)
                    digest.update(chunk)
            files[name] = {"bytes": size, "sha256": digest.hexdigest()}
        studies.append({"study_id": study_dir.name, "files": files})
    return {
        "format_version": 1,
        "study_count": len(studies),
        "total_bytes": sum(file["bytes"] for study in studies for file in study["files"].values()),
        "studies": studies,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_dir", type=Path, help="data/processed or a copied cache directory")
    parser.add_argument("--write", type=Path, help="write the inventory JSON to this path")
    parser.add_argument("--verify", type=Path, help="compare against an existing inventory JSON")
    args = parser.parse_args()
    current = inventory(args.cache_dir)
    if args.verify:
        expected = json.loads(args.verify.read_text(encoding="utf-8"))
        if current != expected:
            raise SystemExit("Cache inventory differs from the saved SHA-256 manifest.")
        print("Cache inventory verified.")
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    print(f"Studies: {current['study_count']} · bytes: {current['total_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
