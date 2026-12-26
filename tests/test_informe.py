"""Integridad del informe (T48): citas, referencias y enlaces locales."""

from __future__ import annotations

import re
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs" / "informe"
SECTIONS = sorted(REPORT.glob("0*.md"))
# Citas como [19], [5,6] o [10–12]; los intervalos llevan espacio: [0, 1].
CITATION = re.compile(r"\[(\d+(?:[–,]\d+)*)\](?!\()")


def _cited(text: str) -> set[int]:
    numbers: set[int] = set()
    for group in CITATION.findall(text):
        for part in group.split(","):
            limits = [int(number) for number in part.split("–")]
            numbers.update(range(limits[0], limits[-1] + 1))
    return numbers


def _reference_numbers() -> list[int]:
    text = (REPORT / "referencias.md").read_text(encoding="utf-8")
    return [int(number) for number in re.findall(r"^(\d+)\. ", text, flags=re.MULTILINE)]


def test_citation_parser_expands_ranges_and_ignores_intervals():
    assert _cited("[3], [5,6,10–12] y [0, 1]") == {3, 5, 6, 10, 11, 12}


def test_report_has_every_required_section():
    names = [path.stem.split("_", 1)[1] for path in SECTIONS]
    assert names == [
        "resumen",
        "introduccion",
        "estado_del_arte",
        "datos",
        "metodos",
        "resultados",
        "discusion",
        "limitaciones",
        "conclusiones",
    ]


def test_references_are_numbered_without_gaps():
    numbers = _reference_numbers()
    assert numbers == list(range(1, len(numbers) + 1))


def test_citations_and_references_match():
    cited = set().union(*(_cited(path.read_text(encoding="utf-8")) for path in SECTIONS))
    references = set(_reference_numbers())
    assert cited - references == set(), "citas sin referencia"
    assert references - cited == set(), "referencias sin citar"


def test_local_links_exist():
    for path in REPORT.glob("*.md"):
        for target in re.findall(r"\]\((?!https?://|#)([^)]+)\)", path.read_text(encoding="utf-8")):
            assert (path.parent / target).exists(), f"{path.name}: {target}"
