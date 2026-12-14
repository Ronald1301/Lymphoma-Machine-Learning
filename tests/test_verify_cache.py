from pathlib import Path

from scripts.verify_cache import inventory


def test_inventory_includes_hashes_and_size(tmp_path: Path):
    study = tmp_path / "S1"
    study.mkdir()
    for name in ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json"):
        (study / name).write_bytes(name.encode("ascii"))

    result = inventory(tmp_path)

    assert result["study_count"] == 1
    assert result["total_bytes"] == sum(len(name.encode("ascii")) for name in ("pet.nii.gz", "ct.nii.gz", "mask.nii.gz", "suv.nii.gz", "meta.json"))
    assert result["studies"][0]["study_id"] == "S1"
    assert len(result["studies"][0]["files"]["pet.nii.gz"]["sha256"]) == 64
