"""Selección de muestra estratificada por diagnóstico (T07)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lymphoma.data.manifest import (
    ensure_unique_study_ids,
    normalize_diagnosis,
    study_id_from_file_location,
)

DEFAULT_SEED = 42
DEFAULT_N = 60

# Reparto objetivo de la muestra (T07): solo linfoma y controles negativos.
# Melanoma y lung_cancer no se descargan: T08 solo necesita excluirlos si
# aparecieran, y el plan experimental entrena exclusivamente con linfoma.
DEFAULT_FRACTIONS: dict[str, float] = {
    "lymphoma": 0.80,
    "negative": 0.20,
}

REQUIRED_COLUMNS = ("Subject ID", "Study Date", "diagnosis", "File Location")

SAMPLE_COLUMNS = ("patient_id", "study_id", "diagnosis", "date")


def load_metadata(path: Path) -> pd.DataFrame:
    """Carga el CSV clínico conservando identificadores como texto."""
    data = pd.read_csv(path, dtype={"Subject ID": "string", "Study UID": "string"})
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path}: {', '.join(sorted(missing))}")
    return data


def baseline_studies(data: pd.DataFrame) -> pd.DataFrame:
    """Un estudio baseline (fecha más antigua) por paciente con diagnóstico."""
    frame = data.copy()
    frame["patient_id"] = frame["Subject ID"].astype("string").str.strip()
    frame["diagnosis_norm"] = frame["diagnosis"].map(normalize_diagnosis)
    frame["study_date"] = pd.to_datetime(frame["Study Date"], errors="coerce")
    frame = frame[frame["patient_id"].notna() & frame["patient_id"].ne("")]
    frame = frame[frame["diagnosis_norm"].ne("")]
    frame = frame.sort_values(
        ["patient_id", "study_date"],
        ascending=[True, True],
        na_position="last",
        kind="stable",
    )
    with_date = frame[frame["study_date"].notna()]
    picked = with_date.groupby("patient_id", sort=False).head(1)
    return picked.reset_index(drop=True)


def _normalized_fractions(fractions: dict[str, float]) -> dict[str, float]:
    total_frac = sum(fractions.values())
    if total_frac <= 0:
        raise ValueError("Las fracciones deben sumar > 0")
    return {k: v / total_frac for k, v in fractions.items()}


def _target_quotas(
    counts: dict[str, int], n: int, norms: dict[str, float]
) -> dict[str, int]:
    """Reparte ``n`` cupos entre las clases disponibles según ``norms``."""
    quotas: dict[str, int] = {}
    assigned = 0
    for label, frac in norms.items():
        want = int(round(n * frac))
        avail = int(counts.get(label, 0))
        take = min(want, avail)
        quotas[label] = take
        assigned += take

    while assigned < n:
        remaining = [
            label for label in norms if counts.get(label, 0) > quotas.get(label, 0)
        ]
        if not remaining:
            break
        label = max(remaining, key=lambda k: counts.get(k, 0) - quotas.get(k, 0))
        quotas[label] = quotas.get(label, 0) + 1
        assigned += 1

    while assigned > n:
        over = [k for k, v in quotas.items() if v > 0]
        if not over:
            break
        label = max(over, key=lambda k: quotas[k])
        quotas[label] -= 1
        assigned -= 1
    return quotas


def _fill_quota_gap(
    deficits: dict[str, int], pool_counts: dict[str, int], total: int
) -> dict[str, int]:
    """Ajusta los cupos pendientes para que sumen exactamente ``total``."""
    assigned = sum(deficits.values())
    labels = list(deficits)
    while assigned < total:
        candidates = [
            label for label in labels if pool_counts.get(label, 0) > deficits[label]
        ]
        if not candidates:
            break
        label = max(candidates, key=lambda k: pool_counts.get(k, 0) - deficits[k])
        deficits[label] += 1
        assigned += 1
    while assigned > total:
        over = [label for label, value in deficits.items() if value > 0]
        if not over:
            break
        label = max(over, key=lambda k: deficits[k])
        deficits[label] -= 1
        assigned -= 1
    return deficits


def _validated_existing(studies: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Devuelve las filas de ``studies`` que corresponden a la muestra existente."""
    missing = {"patient_id", "study_id"} - set(existing.columns)
    if missing:
        raise ValueError(
            f"La muestra existente no tiene columnas {', '.join(sorted(missing))}"
        )
    if existing["patient_id"].duplicated().any():
        raise ValueError("La muestra existente tiene patient_id duplicados")

    rows: list[pd.Series] = []
    unknown: list[str] = []
    mismatched: list[str] = []
    for _, record in existing.iterrows():
        patient_id = str(record["patient_id"])
        match = studies[studies["patient_id"] == patient_id]
        if match.empty:
            unknown.append(patient_id)
            continue
        row = match.iloc[0]
        expected = study_id_from_file_location(patient_id, row.get("File Location"))
        if str(record["study_id"]) != expected:
            mismatched.append(patient_id)
            continue
        rows.append(row)

    if unknown:
        raise ValueError(f"Pacientes de la muestra ausentes en el metadata: {unknown}")
    if mismatched:
        raise ValueError(f"study_id no coincide con el metadata: {mismatched}")
    return pd.DataFrame(rows).reset_index(drop=True)


def _draw_sample(
    studies: pd.DataFrame,
    n: int,
    fractions: dict[str, float],
    seed: int,
    existing: pd.DataFrame | None,
) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n debe ser positivo")
    rng = np.random.default_rng(seed)
    norms = _normalized_fractions(fractions)
    counts = studies["diagnosis_norm"].value_counts().to_dict()

    if existing is None or existing.empty:
        kept = studies.iloc[0:0]
        pool = studies
        quotas = _target_quotas(counts, n, norms)
    else:
        if len(existing) > n:
            raise ValueError(
                f"La muestra existente ({len(existing)}) supera n ({n})"
            )
        kept = _validated_existing(studies, existing)
        kept_ids = set(kept["patient_id"])
        pool = studies[~studies["patient_id"].isin(kept_ids)]
        targets = _target_quotas(counts, n, norms)
        kept_counts = kept["diagnosis_norm"].value_counts().to_dict()
        deficits = {
            label: max(0, targets.get(label, 0) - int(kept_counts.get(label, 0)))
            for label in norms
        }
        pool_counts = pool["diagnosis_norm"].value_counts().to_dict()
        quotas = _fill_quota_gap(deficits, pool_counts, n - len(kept))

    parts: list[pd.DataFrame] = []
    if not kept.empty:
        parts.append(kept)
    for label, k in quotas.items():
        if k <= 0:
            continue
        group = pool[pool["diagnosis_norm"] == label]
        idx = rng.choice(len(group), size=k, replace=False)
        parts.append(group.iloc[sorted(idx)])
    if not parts:
        raise ValueError("La muestra quedó vacía; revisa metadata y fracciones.")
    sample = pd.concat(parts, ignore_index=True)
    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def stratified_sample(
    studies: pd.DataFrame,
    n: int,
    fractions: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    """Muestreo estratificado por ``diagnosis_norm`` con semilla fija."""
    return _draw_sample(studies, n, fractions, seed, existing=None)


def complete_sample(
    studies: pd.DataFrame,
    existing: pd.DataFrame,
    n: int,
    fractions: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    """Conserva ``existing`` y completa la muestra hasta ``n`` con semilla fija.

    ``existing`` usa el formato de ``data/sample_ids.csv``. Los pacientes que ya
    están en la muestra nunca se descartan; solo se sortean los cupos faltantes.
    """
    return _draw_sample(studies, n, fractions, seed, existing=existing)


def to_sample_ids(studies: pd.DataFrame) -> pd.DataFrame:
    """Convierte baseline studies al formato ``data/sample_ids.csv``."""
    rows: list[dict[str, object]] = []
    for _, row in studies.iterrows():
        patient_id = str(row["patient_id"])
        study_id = study_id_from_file_location(patient_id, row.get("File Location"))
        date = row["study_date"]
        date_str = "" if pd.isna(date) else pd.Timestamp(date).strftime("%Y-%m-%d")
        rows.append(
            {
                "patient_id": patient_id,
                "study_id": study_id,
                "diagnosis": row["diagnosis_norm"],
                "date": date_str,
            }
        )
    unique = ensure_unique_study_ids(rows)
    for rec, sid in zip(rows, unique):
        rec["study_id"] = sid
    return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))


def select_sample(
    metadata_path: Path,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    fractions: dict[str, float] | None = None,
    existing: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pipeline completo: metadata → baseline por paciente → muestra estratificada.

    Si se pasa ``existing`` (formato de ``data/sample_ids.csv``), esos estudios se
    conservan y solo se completa el resto hasta ``n``.
    """
    data = load_metadata(metadata_path)
    studies = baseline_studies(data)
    if existing is None:
        sample = stratified_sample(studies, n, fractions or DEFAULT_FRACTIONS, seed)
    else:
        sample = complete_sample(
            studies, existing, n, fractions or DEFAULT_FRACTIONS, seed
        )
    return to_sample_ids(sample)
