"""Split por paciente en 5 folds + hold-out de test, estratificado y congelado (T11).

Escribe ``data/splits/splits.json`` según ``docs/contratos.md`` §2.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

REQUIRED_COLUMNS = ("patient_id", "study_id", "diagnosis", "n_lesions", "tmtv_ml", "include")
NO_LESION_STRATUM = -1


@dataclass(frozen=True)
class SplitConfig:
    """Parámetros del split (``configs/split.yaml``)."""

    seed: int
    diagnoses: tuple[str, ...]
    test_fraction: float
    n_folds: int
    tmtv_bins: int


def load_split_config(path: Path) -> SplitConfig:
    """Lee la sección ``split`` del YAML; falla si faltan o sobran claves."""
    values = dict(yaml.safe_load(path.read_text(encoding="utf-8"))["split"])
    values["diagnoses"] = tuple(values["diagnoses"])
    return SplitConfig(**values)


def load_cohort(
    manifest_path: Path, diagnoses: tuple[str, ...], *, with_excluded: bool = False
) -> pd.DataFrame:
    """Estudios incluidos del manifiesto con alguno de los diagnósticos pedidos.

    Con ``with_excluded`` añade los que tienen ``include = false``. Sirve para
    comparar con un split ya congelado, que no cambia al excluir un estudio.
    """
    data = pd.read_csv(
        manifest_path,
        dtype={"patient_id": "string", "study_id": "string", "include": "string"},
    )
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {manifest_path}: {', '.join(sorted(missing))}")

    include = data["include"].str.strip().str.lower()
    invalid = ~include.isin(["true", "false"])
    if invalid.any():
        raise ValueError(f"Valores de include no válidos: {sorted(include[invalid].fillna('').unique())}")

    cohort = data[(include.eq("true") | with_excluded) & data["diagnosis"].isin(diagnoses)]
    if cohort.empty:
        raise ValueError(f"No hay estudios con diagnóstico {list(diagnoses)}")
    if cohort["patient_id"].isna().any():
        raise ValueError("Hay estudios sin patient_id")
    incomplete = cohort[cohort[["n_lesions", "tmtv_ml"]].isna().any(axis=1)]
    if not incomplete.empty:
        raise ValueError(
            f"Estudios sin n_lesions o tmtv_ml: {', '.join(incomplete['study_id'].fillna('?'))}"
        )
    return cohort


def patient_table(studies: pd.DataFrame) -> pd.DataFrame:
    """Una fila por paciente, ordenada por ID para no depender del orden del CSV.

    Con varios estudios, ``n_lesions`` y ``tmtv_ml`` son los del estudio de mayor
    TMTV, que es el que define el estrato del paciente.
    """
    ordered = studies.sort_values(["patient_id", "study_id"]).reset_index(drop=True)
    groups = ordered.groupby("patient_id")
    patients = ordered.loc[groups["tmtv_ml"].idxmax()].set_index("patient_id")
    patients["n_studies"] = groups.size()
    return patients[["n_studies", "n_lesions", "tmtv_ml"]].sort_index()


def cohort_hash(patient_ids: Iterable[str]) -> str:
    """SHA-256 de los IDs sin repetir, ordenados y con uno por línea."""
    content = "".join(f"{patient}\n" for patient in sorted(set(patient_ids)))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def assign_strata(patients: pd.DataFrame, tmtv_bins: int) -> pd.Series:
    """Estrato por presencia de lesión y, si la hay, por cuantil de TMTV."""
    strata = pd.Series(NO_LESION_STRATUM, index=patients.index, dtype=int)
    tmtv = patients.loc[patients["n_lesions"] > 0, "tmtv_ml"]
    if not tmtv.empty:
        ranks = tmtv.rank(method="first")  # rompe empates para tener cuantiles equilibrados
        strata.loc[tmtv.index] = pd.qcut(ranks, min(tmtv_bins, len(ranks)), labels=False).astype(int)
    return strata


def make_splits(patients: pd.DataFrame, config: SplitConfig) -> dict[str, Any]:
    """Separa el hold-out de test y reparte el resto en folds estratificados."""
    ids = list(patients.index)
    strata = assign_strata(patients, config.tmtv_bins)
    develop, test = train_test_split(
        ids,
        test_size=math.floor(len(ids) * config.test_fraction + 0.5),  # redondeo habitual
        random_state=config.seed,
        stratify=strata,
    )
    develop = sorted(develop)
    kfold = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.seed)
    folds = {
        str(fold): {"train": [develop[i] for i in train], "val": [develop[i] for i in val]}
        for fold, (train, val) in enumerate(kfold.split(develop, strata.loc[develop]))
    }
    splits = {
        "seed": config.seed,
        "mode": "5fold",
        "train": [],
        "val": [],
        "test": sorted(test),
        "folds": folds,
    }
    validate_splits(splits, ids)
    return splits


def _check_partition(parts: Mapping[str, list[str]], expected: set[str], label: str) -> None:
    """Exige conjuntos no vacíos, disjuntos y que cubran exactamente ``expected``."""
    empty = [name for name, ids in parts.items() if not ids]
    if empty:
        raise ValueError(f"{label}: conjuntos vacíos: {', '.join(empty)}")
    flat = [patient for ids in parts.values() for patient in ids]
    repeated = sorted({patient for patient in flat if flat.count(patient) > 1})
    if repeated:
        raise ValueError(f"{label}: pacientes repetidos: {', '.join(repeated)}")
    if set(flat) != expected:
        raise ValueError(f"{label}: no cubre exactamente la cohorte")


def validate_splits(splits: Mapping[str, Any], patient_ids: list[str] | None = None) -> None:
    """Comprueba que no haya fuga entre train, val y test en ningún fold.

    También exige que cada paciente de desarrollo se valide exactamente una vez.
    Con ``patient_ids`` comprueba además que el split cubra esa cohorte.
    """
    if splits["mode"] != "5fold":
        raise ValueError(f"Modo no admitido: {splits['mode']}")
    if splits["train"] or splits["val"] or not splits["folds"]:
        raise ValueError("5fold: train y val deben ir vacíos y folds no")
    folds, test = splits["folds"], splits["test"]
    if patient_ids is None:
        first = next(iter(folds.values()))
        patient_ids = [*first["train"], *first["val"], *test]
    cohort = set(patient_ids)
    for name, fold in folds.items():
        _check_partition({**fold, "test": test}, cohort, f"fold {name}")
    validated = {f"fold {name}": fold["val"] for name, fold in folds.items()}
    _check_partition(validated, cohort - set(test), "validación entre folds")


def summarize_splits(splits: Mapping[str, Any], patients: pd.DataFrame) -> pd.DataFrame:
    """Pacientes, estudios y TMTV de cada conjunto, para revisar el equilibrio."""
    parts = {"test": splits["test"]}
    for fold, sets in splits["folds"].items():
        parts.update({f"fold{fold}_{name}": ids for name, ids in sets.items()})
    rows = []
    for name, ids in parts.items():
        subset = patients.loc[ids]
        quartiles = subset["tmtv_ml"].quantile([0.25, 0.5, 0.75])
        rows.append(
            {
                "set": name,
                "n_patients": len(subset),
                "n_studies": int(subset["n_studies"].sum()),
                "n_with_lesions": int((subset["n_lesions"] > 0).sum()),
                "tmtv_q1_ml": round(quartiles[0.25], 2),
                "tmtv_median_ml": round(quartiles[0.5], 2),
                "tmtv_q3_ml": round(quartiles[0.75], 2),
            }
        )
    return pd.DataFrame(rows)


def write_frozen(splits: Mapping[str, Any], path: Path) -> str:
    """Escribe el split una sola vez y devuelve su SHA-256. Nunca sobrescribe."""
    content = (json.dumps(splits, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # "x" falla si ya existe; bytes: mismo hash en Windows
        handle.write(content)
    return hashlib.sha256(content).hexdigest()
