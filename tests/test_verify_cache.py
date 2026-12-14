import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_cache", ROOT / "scripts" / "verify_cache.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)
inventory = MODULE.inventory


def test_inventory_includes_hashes_and_size(tmp_path: Path):
    study = tmp_path / "S1"
    study.mkdir()
    names = ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json")
    for name in names:
        (study / name).write_bytes(name.encode("ascii"))

    result = inventory(tmp_path)

    assert result["study_count"] == 1
    assert result["total_bytes"] == sum(len(name.encode("ascii")) for name in names)
    assert result["studies"][0]["study_id"] == "S1"
    assert len(result["studies"][0]["files"]["pet.nii.gz"]["sha256"]) == 64
