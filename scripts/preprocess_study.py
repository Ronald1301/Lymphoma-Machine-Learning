"""CLI: preprocesa un estudio PET/CT/máscara al layout del contrato (T13).

Uso:
    uv run python scripts/preprocess_study.py \
        --ct data/raw/<patient>/<study>/CTres.nii.gz \
        --pet data/raw/<patient>/<study>/SUV.nii.gz \
        --mask data/raw/<patient>/<study>/SEG.nii.gz \
        --output-dir data/processed/<study_id>

Los parámetros de geometría y normalización se leen de ``configs/preprocess.yaml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lymphoma.data.preprocess import load_preprocess_config, preprocess_study

DEFAULT_CONFIG = Path("configs/preprocess.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--pet", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)

    for label, path in (("CT", args.ct), ("PET", args.pet), ("máscara", args.mask)):
        if not path.is_file():
            print(f"No existe el volumen {label}: {path}", file=sys.stderr)
            return 1
    if not args.config.is_file():
        print(f"No existe el config: {args.config}", file=sys.stderr)
        return 1

    config = load_preprocess_config(args.config)
    outputs = preprocess_study(
        args.ct,
        args.pet,
        args.mask,
        args.output_dir,
        **config,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
