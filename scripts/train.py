"""CLI: train a fold from an experiment YAML config (T18).

Usage:
    uv run python scripts/train.py --config configs/baseline_petct.yaml

The config must set ``data.fold`` (0-4). Checkpoints and train_log.csv are
written under the config's checkpoint/output dirs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lymphoma.training.train import load_config, run_training


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML.")
    parser.add_argument("--device", default=None, help="torch device, e.g. cpu/cuda/cuda:0.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)

    if not args.config.is_file():
        print(f"No existe la config: {args.config}", file=sys.stderr)
        return 1

    config = load_config(args.config)
    summary = run_training(config, repo_root=args.repo_root, device=args.device)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
