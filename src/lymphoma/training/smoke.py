"""Run the T24 overfit check on 2–4 training studies from the frozen fold 0."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import pandas as pd
import torch
import yaml

from lymphoma.data.dataset import load_manifest, load_splits, resolve_split_patient_ids, select_studies
from lymphoma.training.train import load_checkpoint, load_config, run_training


def select_cases(manifest: Path, splits: dict, study_ids: list[str]) -> pd.DataFrame:
    """Select only the requested lesion-positive studies from fold 0 training."""
    if not 2 <= len(study_ids) <= 4 or len(set(study_ids)) != len(study_ids):
        raise ValueError("T24 requires 2–4 distinct study IDs")
    train = set(resolve_split_patient_ids(splits, "train", fold=0))
    excluded = set(resolve_split_patient_ids(splits, "val", fold=0)) | set(splits["test"])
    selected = select_studies(load_manifest(manifest), sorted(train - excluded))
    selected = selected[selected.study_id.isin(study_ids)]
    if len(selected) != len(study_ids) or set(selected.study_id) != set(study_ids):
        raise ValueError("Every T24 study must be included in fold 0 training")
    if not (pd.to_numeric(selected["n_lesions"], errors="coerce") > 0).all():
        raise ValueError("Every T24 study must have a reference lesion")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, choices=range(10, 21), default=10)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in Kaggle or Colab for T24")
    root = Path.cwd()
    config = load_config(root / "configs/baseline_petct.yaml")
    data = config["data"]
    selected = select_cases(root / data["manifest"], load_splits(root / data["splits"]), args.study_id)
    receipt_path = root / data["processed_dir"] / "hf_cache_fold_manifest.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["fold"] != 0 or not set(selected.study_id) <= {item["study_id"] for item in receipt["files"]}:
        raise ValueError("Prepare the fold 0 cache with T14 before running T24")

    run_dir = args.run_dir.resolve()
    manifest = run_dir / "manifest.csv"
    split = run_dir / "overfit_split.json"
    checkpoint_dir = run_dir / "checkpoints"
    config_path = run_dir / "config.yaml"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    config["experiment"] = "t24_overfit_petct"
    config["t24"] = {
        "studies": selected.study_id.tolist(),
        "cache_revision": receipt["dataset_revision"],
        "commit": revision,
    }
    data.update(manifest=str(manifest), splits=str(split), fold=0)
    config["training"].update(max_epochs=args.epochs, checkpoint_dir=str(checkpoint_dir))
    config["output"]["results_dir"] = str(run_dir / "results")

    if args.resume:
        previous = load_config(config_path)
        previous["training"]["max_epochs"] = args.epochs
        if previous != config:
            raise ValueError("Resume requires the same commit, studies, cache and configuration")
        checkpoint = load_checkpoint(checkpoint_dir / "last.pt", torch.device("cpu"))
        if int(checkpoint["epoch"]) >= args.epochs:
            raise ValueError("--epochs must exceed the epoch saved in last.pt")
        del checkpoint
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    selected.to_csv(manifest, index=False)
    patients = selected.patient_id.tolist()
    # Intentional overlap only in this private overfit fixture, never in the frozen split.
    split.write_text(json.dumps({
        "mode": "5fold", "folds": {"0": {"train": patients, "val": patients}}, "test": [],
    }), encoding="utf-8")
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    print(f"T24 on {torch.cuda.get_device_name()}; studies: {config['t24']['studies']}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    summary = run_training(config, repo_root=root, device="cuda")
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    epochs = summary["last_epoch"] - summary["start_epoch"] + 1
    evidence = {
        **summary,
        **config["t24"],
        "gpu": torch.cuda.get_device_name(),
        "elapsed_seconds": elapsed,
        "mean_seconds_per_epoch": elapsed / epochs,
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "evaluation": "overfit_on_training_cases",
    }
    report = run_dir / f"t24_epochs_{summary['start_epoch']}-{summary['last_epoch']}.json"
    report.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
