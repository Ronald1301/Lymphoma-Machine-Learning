"""Tests del split por paciente (T11) con manifiestos sintéticos."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from lymphoma.data.split import (
    NO_LESION_STRATUM,
    assign_strata,
    load_cohort,
    load_split_config,
    make_splits,
    patient_table,
    validate_splits,
    write_frozen,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_split_config(ROOT / "configs" / "split.yaml")
FROZEN = ROOT / "data" / "splits" / "splits.json"
FROZEN_SHA256 = "07a8b79e8db694c4a28955a321c1d4519c1da285250b71865fad0f0e1b883440"


def _manifest(n_lymphoma: int, n_negative: int = 0) -> pd.DataFrame:
    rows = []
    for i in range(n_lymphoma + n_negative):
        lesion = i < n_lymphoma
        rows.append(
            {
                "patient_id": f"PETCT_{i:04d}",
                "study_id": f"PETCT_{i:04d}_1",
                "diagnosis": "lymphoma" if lesion else "negative",
                "n_lesions": 1 + i % 5 if lesion else 0,
                "tmtv_ml": float((i * 37) % 1000 + 1) if lesion else 0.0,
                "include": "true",
            }
        )
    return pd.DataFrame(rows)


def _patients(n: int) -> pd.DataFrame:
    return patient_table(_manifest(n))


def _write(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False)
    return path


def _cli():
    spec = importlib.util.spec_from_file_location("make_splits", ROOT / "scripts" / "make_splits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("n", "n_test"), [(48, 7), (144, 22)])
def test_folds_never_leak_and_validate_each_patient_once(n: int, n_test: int):
    patients = _patients(n)
    splits = make_splits(patients, CONFIG)
    test = set(splits["test"])
    assert splits["mode"] == "5fold" and splits["train"] == splits["val"] == []
    assert len(test) == n_test
    assert list(splits["folds"]) == ["0", "1", "2", "3", "4"]
    validated = []
    for fold in splits["folds"].values():
        train, val = set(fold["train"]), set(fold["val"])
        assert not (train & val or train & test or val & test)
        assert train | val | test == set(patients.index)
        validated += fold["val"]
    assert sorted(validated) == sorted(set(patients.index) - test)


def test_all_studies_of_a_patient_stay_together():
    frame = _manifest(130)
    extra = frame.head(20).assign(study_id=lambda d: d["patient_id"] + "_2", tmtv_ml=5000.0)
    patients = patient_table(pd.concat([frame, extra]))
    assert len(patients) == 130
    assert patients.loc["PETCT_0000", "n_studies"] == 2
    assert patients.loc["PETCT_0000", "tmtv_ml"] == 5000.0
    validate_splits(make_splits(patients, CONFIG), list(patients.index))


def test_split_is_deterministic_and_independent_of_row_order():
    frame = _manifest(144)
    expected = make_splits(patient_table(frame), CONFIG)
    shuffled = frame.sample(frac=1, random_state=7)
    assert make_splits(patient_table(shuffled), CONFIG) == expected


def test_strata_separate_negatives_and_balance_tmtv():
    patients = patient_table(_manifest(80, n_negative=8))
    strata = assign_strata(patients, tmtv_bins=4)
    assert strata.value_counts().to_dict() == {NO_LESION_STRATUM: 8, 0: 20, 1: 20, 2: 20, 3: 20}
    assert (strata[patients["n_lesions"] == 0] == NO_LESION_STRATUM).all()


def test_every_tmtv_quartile_reaches_every_set():
    patients = _patients(144)
    strata = assign_strata(patients, CONFIG.tmtv_bins)
    splits = make_splits(patients, CONFIG)
    for ids in (splits["test"], *(fold["val"] for fold in splits["folds"].values())):
        counts = strata.loc[ids].value_counts()
        assert len(counts) == 4 and counts.max() - counts.min() <= 1


def test_load_cohort_filters_excluded_and_other_diagnoses(tmp_path: Path):
    frame = _manifest(5, n_negative=3)
    frame.loc[0, "include"] = "false"
    cohort = load_cohort(_write(frame, tmp_path / "m.csv"), ("lymphoma",))
    assert cohort["patient_id"].tolist() == [f"PETCT_{i:04d}" for i in range(1, 5)]


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("tmtv_ml", None, "sin n_lesions o tmtv_ml"), ("include", "quizá", "include no válidos")],
)
def test_load_cohort_rejects_bad_rows(tmp_path: Path, column: str, value: object, message: str):
    frame = _manifest(5)
    frame.loc[2, column] = value
    with pytest.raises(ValueError, match=message):
        load_cohort(_write(frame, tmp_path / "m.csv"), ("lymphoma",))


@pytest.mark.parametrize(
    "folds",
    [
        # test dentro de un fold
        {"0": {"train": ["a"], "val": ["b"]}, "1": {"train": ["b"], "val": ["a"]}},
        # el mismo paciente en train y val
        {"0": {"train": ["b", "c"], "val": ["b"]}, "1": {"train": ["b"], "val": ["c"]}},
        # el mismo paciente validado en dos folds
        {"0": {"train": ["b"], "val": ["c"]}, "1": {"train": ["b"], "val": ["c"]}},
    ],
)
def test_validate_splits_detects_leakage(folds: dict):
    splits = {"mode": "5fold", "train": [], "val": [], "test": ["a"], "folds": folds}
    with pytest.raises(ValueError, match="repetidos"):
        validate_splits(splits)


def test_write_frozen_never_overwrites(tmp_path: Path):
    path = tmp_path / "splits" / "splits.json"
    splits = make_splits(_patients(144), CONFIG)
    write_frozen(splits, path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_frozen({**splits, "seed": 1}, path)
    assert path.read_bytes() == original


def test_cli_only_freezes_the_agreed_cohort(tmp_path: Path):
    manifest = _write(_manifest(144, n_negative=36), tmp_path / "m.csv")
    output, summary = tmp_path / "splits.json", tmp_path / "summary.csv"
    args = ["--manifest", str(manifest), "--config", str(ROOT / "configs" / "split.yaml")]
    args += ["--output", str(output), "--summary", str(summary)]
    main = _cli().main

    assert main(args) == 0 and not output.exists()  # vista previa
    assert main([*args, "--freeze", "48"]) == 1 and not output.exists()
    assert main([*args, "--freeze", "144"]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["mode"] == "5fold"
    assert pd.read_csv(summary)["n_patients"].iloc[0] == 22
    assert main([*args, "--freeze", "144"]) == 1  # ya congelado


def test_frozen_split_has_no_leakage():
    splits = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert splits["seed"] == 42 and len(splits["folds"]) == 5
    validate_splits(splits)


def test_frozen_split_is_unchanged():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA256
