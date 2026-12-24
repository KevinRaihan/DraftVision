"""T-0339: a Latin name read in lookalike Cyrillic letters is stored in Latin; other scripts stay as printed."""

from __future__ import annotations

import unicodedata

import numpy as np
import pytest

from draftvision.ocr.engines import _CYRILLIC_AS_LATIN, AppleVisionEngine, OCRBox

T, U, X = "\u0422", "\u0443", "\u0425"  # Cyrillic letters that look like T, y and X


@pytest.mark.parametrize(
    ("read", "stored"),
    [
        (f"{T}{U}{U}", "Tyy"),
        (f"MORV{X}47", "MORVX47"),
        (f"{T}\u0438{U}", f"{T}\u0438{U}"),  # one letter only Cyrillic has
        ("\u30af\u30a4\u30ed", "\u30af\u30a4\u30ed"),
        ("Qu\u00eflo", "Qu\u00eflo"),
        ("4.5\u041a", "4.5\u041a"),  # an amount, not a name
    ],
)
def test_only_lookalike_cyrillic_becomes_latin(monkeypatch, read, stored):
    engine = AppleVisionEngine()
    for reader in ("_read_boxes_in_worker", "_read_boxes_in_process"):
        monkeypatch.setattr(engine, reader, lambda *_a, **_kw: [OCRBox(read, 0.9, (0, 0, 1, 1))])
    assert engine.read_boxes(np.zeros((8, 8, 3), np.uint8)) == [OCRBox(stored, 0.9, (0, 0, 1, 1))]


def test_the_table_only_holds_cyrillic_and_latin_letters():
    for cyrillic, latin in _CYRILLIC_AS_LATIN.items():
        assert unicodedata.name(chr(cyrillic)).startswith("CYRILLIC") and chr(latin).isascii()
