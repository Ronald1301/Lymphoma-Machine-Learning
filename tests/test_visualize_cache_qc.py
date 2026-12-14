import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("visualize_cache_qc", ROOT / "scripts" / "visualize_cache_qc.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)
visualize_study = MODULE.visualize_study


def test_qc_visualization_overlays_the_mask_from_processed_volumes(tmp_path: Path):
    study = tmp_path / "S1"
    study.mkdir()
    shape = (8, 7, 6)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    mask = np.zeros(shape, dtype=np.uint8)
    mask[2:5, 2:5, 3] = 1
    for name, data in (("pet", mask.astype(np.float32)), ("ct", np.zeros(shape, dtype=np.float32)), ("mask", mask)):
        nib.save(nib.Nifti1Image(data, affine), str(study / f"{name}.nii.gz"))

    output = visualize_study(study, tmp_path / "qc")

    assert output.is_file() and output.name == "qc_S1.png"
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
