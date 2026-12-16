"""CLI: run sliding-window inference for an experiment config (T19).

Usage:
    uv run python scripts/infer.py --config configs/baseline_petct.yaml \
        --checkpoint checkpoints/baseline_petct/best.pt --split val --fold 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lymphoma.evaluation.infer import load_config, run_inference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint (.pt).")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--fold", type=int, default=None, help="Fold for 5fold splits (0-4).")
    parser.add_argument("--device", default=None, help="torch device, e.g. cpu/cuda.")
    parser.add_argument("--save-prob", action="store_true", help="Also save probability NIfTI maps.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    if not args.config.is_file():
        print(f"No existe la config: {args.config}", file=sys.stderr)
        return 1
    if not args.checkpoint.is_file():
        print(f"No existe el checkpoint: {args.checkpoint}", file=sys.stderr)
        return 1

    config = load_config(args.config)
    summary = run_inference(
        config,
        checkpoint_path=args.checkpoint,
        split=args.split,
        fold=args.fold,
        device=args.device,
        repo_root=args.repo_root,
        save_prob=args.save_prob,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
