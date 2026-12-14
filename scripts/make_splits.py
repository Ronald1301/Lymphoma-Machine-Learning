"""CLI: genera y congela el split por paciente (T11).

Sin ``--freeze`` solo muestra el resultado y no escribe nada:
    uv run python scripts/make_splits.py

Para congelarlo hay que indicar el número de pacientes acordado en T10. Si el
manifiesto no tiene exactamente esos pacientes, no se escribe nada:
    uv run python scripts/make_splits.py --freeze 144
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lymphoma.data.split import (
    load_cohort,
    load_split_config,
    make_splits,
    patient_table,
    summarize_splits,
    write_frozen,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/split.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/splits.json"))
    parser.add_argument("--summary", type=Path, default=Path("results/split_summary.csv"))
    parser.add_argument(
        "--freeze", type=int, metavar="N", help="congela el split si la cohorte tiene N pacientes"
    )
    args = parser.parse_args(argv)

    try:
        config = load_split_config(args.config)
        patients = patient_table(load_cohort(args.manifest, config.diagnoses))
        splits = make_splits(patients, config)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    summary = summarize_splits(splits, patients)
    print(f"Cohorte: {len(patients)} pacientes · modo: {splits['mode']} · semilla: {config.seed}")
    print(summary.to_string(index=False))

    if args.freeze is None:
        print("\nVista previa: no se ha escrito nada.")
        return 0
    if args.freeze != len(patients):
        print(
            f"Error: se esperaban {args.freeze} pacientes y el manifiesto tiene "
            f"{len(patients)}. No se congela.",
            file=sys.stderr,
        )
        return 1
    try:
        digest = write_frozen(splits, args.output)
    except FileExistsError:
        print(f"Error: {args.output} ya está congelado y no se sobrescribe.", file=sys.stderr)
        return 1
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, encoding="utf-8")
    print(f"\nSplit congelado en {args.output}\nSHA-256: {digest}\nResumen en {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
