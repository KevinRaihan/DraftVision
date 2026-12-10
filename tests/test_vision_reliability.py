"""T-0213: Apple Vision repeatability, empty-read counting, retry, and incomplete-run flagging.

All player, team, and match names here are made up (handoff rule 0).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from draftvision import pipeline
from draftvision.ocr.engines import AppleVisionEngine, OCRBox
from draftvision.scene import SceneObservation
from draftvision.video import Frame

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_t0213_read_crops_parallel_runs_single_threaded_in_sorted_key_order():
    """read_crops_parallel must execute on the caller's thread in deterministic sorted key order
    so Vision output never varies with thread scheduling or dict insertion order."""

    class _StatefulVision(AppleVisionEngine):
        def __init__(self) -> None:
            super().__init__()
            self.calls: List[Tuple[int, int]] = []
            self.counter = 0

        def read_boxes(self, crop_bgr: np.ndarray, *, upscale: float = 1.0) -> List[OCRBox]:
            self.total_reads += 1
            idx = self.counter
            self.counter += 1
            self.calls.append((threading.get_ident(), idx))
            if idx % 2 == 1:
                self.empty_reads += 1
                return []
            return [OCRBox(text=f"V{idx}", confidence=0.95, bbox=(1.0, 1.0, 10.0, 10.0))]

    img = np.full((24, 60, 3), 120, dtype=np.uint8)
    main_tid = threading.get_ident()

    eng1 = _StatefulVision()
    res1 = eng1.read_crops_parallel({"z": img, "a": img, "m": img}, max_workers=4, upscale=2.0)

    eng2 = _StatefulVision()
    res2 = eng2.read_crops_parallel({"m": img, "z": img, "a": img}, max_workers=4, upscale=2.0)

    assert list(res1.keys()) == ["a", "m", "z"]
    assert res1 == res2
    assert [b.text for b in res1["a"]] == ["V0"]
    assert res1["m"] == []
    assert [b.text for b in res1["z"]] == ["V2"]
    assert all(tid == main_tid for tid, _ in eng1.calls)
    assert eng1.total_reads == 3 and eng1.empty_reads == 1


def test_t0213_apple_vision_engine_read_boxes_counts_empty_and_total(monkeypatch):
    """AppleVisionEngine.read_boxes itself tracks total_reads and empty_reads cleanly."""
    import sys
    import types

    responses = [[], [("V1PER", 0.95, (1.0, 2.0, 40.0, 14.0))], [("   ", 0.9, (0.0, 0.0, 5.0, 5.0))]]

    class _FakeOCR:
        def __init__(self, *args, **kwargs):
            pass

        def recognize(self, px=False):
            return responses.pop(0)

    fake_mod = types.SimpleNamespace(ocrmac=types.SimpleNamespace(OCR=_FakeOCR))
    monkeypatch.setitem(sys.modules, "ocrmac", fake_mod)

    eng = AppleVisionEngine()
    img = np.full((24, 60, 3), 120, dtype=np.uint8)
    assert eng.read_boxes(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    assert eng.total_reads == 0 and eng.empty_reads == 0
    assert eng.read_boxes(img) == []
    assert len(eng.read_boxes(img)) == 1
    assert eng.read_boxes(img) == []
    assert eng.total_reads == 3 and eng.empty_reads == 2


class _FakeRapid:
    """Deterministic fake RapidOCR that sees readable text on non-zero crops (or none if silent)."""

    def __init__(self, *, hits_per_table: int = 4, see_lines: bool = True) -> None:
        self.hits_per_table = hits_per_table
        self.see_lines = see_lines

    def read_line(self, crop_bgr) -> Tuple[Optional[str], float]:
        if not self.see_lines:
            return (None, 0.0)
        return ("Talen", 0.92)

    def detect_and_read(self, crop_bgr) -> List[OCRBox]:
        if not self.see_lines and self.hits_per_table <= 0:
            return []
        return [
            OCRBox(text=f"Row{i}", confidence=0.91, bbox=(10.0, 10.0 * i, 40.0, 12.0))
            for i in range(self.hits_per_table)
        ]


class _AlwaysEmptyVision:
    def read_boxes(self, crop_bgr, *, upscale: float = 1.0) -> List[OCRBox]:
        return []

    def read_crops_parallel(self, crops: Dict[str, np.ndarray], *, max_workers: int = 4, upscale: float = 1.0):
        return {k: [] for k in sorted(crops)}


class _FlakyVision:
    """Returns empty on the first N batch/table calls, then returns valid text on retry."""

    def __init__(self, fail_calls: int = 1) -> None:
        self.fail_calls = fail_calls
        self.calls = 0

    def read_boxes(self, crop_bgr, *, upscale: float = 1.0) -> List[OCRBox]:
        self.calls += 1
        if self.calls <= self.fail_calls:
            return []
        return [OCRBox(text="V1PER", confidence=0.96, bbox=(5.0, 5.0, 40.0, 14.0))]

    def read_crops_parallel(self, crops: Dict[str, np.ndarray], *, max_workers: int = 4, upscale: float = 1.0):
        self.calls += 1
        if self.calls <= self.fail_calls:
            return {k: [] for k in sorted(crops)}
        out: Dict[str, List[OCRBox]] = {}
        for k in sorted(crops):
            if k == "blue_footer_0":
                out[k] = [OCRBox(text="V1PER", confidence=0.97, bbox=(2.0, 2.0, 30.0, 10.0))]
            elif k == "red_footer_0":
                out[k] = [OCRBox(text="Talen", confidence=0.99, bbox=(2.0, 2.0, 30.0, 10.0))]
            elif k == "blue_team_name":
                out[k] = [OCRBox(text="ALPH", confidence=0.98, bbox=(2.0, 2.0, 30.0, 10.0))]
            elif k == "red_team_name":
                out[k] = [OCRBox(text="BETA", confidence=0.98, bbox=(2.0, 2.0, 30.0, 10.0))]
            elif k == "blue_0":
                out[k] = [
                    OCRBox(text="V1PER", confidence=0.97, bbox=(120.0, 75.0, 60.0, 18.0)),
                    OCRBox(text="5/1/4", confidence=0.95, bbox=(120.0, 40.0, 50.0, 16.0)),
                    OCRBox(text="12.4K", confidence=0.94, bbox=(220.0, 40.0, 50.0, 16.0)),
                ]
            elif k == "red_0":
                out[k] = [
                    OCRBox(text="Talen", confidence=0.99, bbox=(120.0, 75.0, 60.0, 18.0)),
                    OCRBox(text="1/5/2", confidence=0.95, bbox=(120.0, 40.0, 50.0, 16.0)),
                    OCRBox(text="9.1K", confidence=0.94, bbox=(220.0, 40.0, 50.0, 16.0)),
                ]
            else:
                out[k] = []
        return out


def _run_synthetic_pipeline(
    tmp_path: Path,
    monkeypatch,
    *,
    surface: str,
    vision_engine,
    rapid_engine,
    db_name: str = "out.db",
):
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": []}))
    blank = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    frames = [Frame(0, 0.0, blank), Frame(1, 5.0, blank), Frame(2, 10.0, blank)]

    def _fake_observe(img, profile, clock_reader, *, frame_idx, vod_time_s, text_reader=None, replay_reader=None):
        if surface == "draft":
            return SceneObservation(frame_idx=frame_idx, vod_time_s=vod_time_s, has_draft_ui=True)
        if surface == "postgame":
            return SceneObservation(frame_idx=frame_idx, vod_time_s=vod_time_s, has_postgame_ui=True)
        # hud_cards: frame 0 draft, frames 1..2 live gameplay
        if frame_idx == 0:
            return SceneObservation(frame_idx=frame_idx, vod_time_s=vod_time_s, has_draft_ui=True)
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            has_minimap=True,
            clock_s=60.0 + frame_idx * 5.0,
            clock_confidence=0.95,
        )

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _fake_observe)

    db_path = tmp_path / db_name
    summary = pipeline.analyze_match(
        "fake.mp4",
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db_path,
        match_id="m213",
        fps=0.2,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=True,
        vision_engine=vision_engine,
        rapid_engine=rapid_engine,
    )
    return summary, db_path


def test_t0213_empty_vision_when_other_reader_sees_text_retries_and_marks_incomplete(tmp_path, monkeypatch, caplog):
    """When Vision returns nothing on draft or results while RapidOCR sees text, retry twice,
    log an error, mark summary incomplete, count empty reads, and never write partial DB rows."""
    caplog.set_level(logging.ERROR, logger="draftvision.pipeline")

    for surface in ("draft", "postgame"):
        caplog.clear()
        summary, db_path = _run_synthetic_pipeline(
            tmp_path,
            monkeypatch,
            surface=surface,
            vision_engine=_AlwaysEmptyVision(),
            rapid_engine=_FakeRapid(hits_per_table=5, see_lines=True),
            db_name=f"empty_{surface}.db",
        )
        assert summary.incomplete is True, surface
        assert summary.error is not None and surface in summary.error
        assert summary.vision_retries == 2
        assert summary.vision_empty_reads > 0
        assert not db_path.exists(), f"{surface}: must not store partial DB on Vision failure"
        assert surface in caplog.text


def test_t0213_empty_vision_on_hud_cards_marks_incomplete(tmp_path, monkeypatch, caplog):
    """When Vision succeeds on draft then returns nothing on HUD cards while RapidOCR sees text,
    retries fail and the run is flagged incomplete instead of storing 0/10 HUD slots silently."""

    class _DraftOkHudEmptyVision:
        def read_boxes(self, crop_bgr, *, upscale: float = 1.0):
            return []

        def read_crops_parallel(self, crops, *, max_workers: int = 4, upscale: float = 1.0):
            # Draft calls have 'blue_footer_0'; HUD card calls have 'blue_0'.
            if "blue_footer_0" in crops:
                return {
                    k: ([OCRBox("V1PER", 0.97, (2.0, 2.0, 30.0, 10.0))] if k == "blue_footer_0" else [])
                    for k in sorted(crops)
                }
            return {k: [] for k in sorted(crops)}

    caplog.set_level(logging.ERROR, logger="draftvision.pipeline")
    # Need 3 live frames to anchor SceneStateMachine so dec.is_valid=True triggers hud_cards!
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": []}))
    blank = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    frames = [Frame(0, 0.0, blank), Frame(1, 5.0, blank), Frame(2, 10.0, blank), Frame(3, 15.0, blank)]

    def _obs(img, profile, clock_reader, *, frame_idx, vod_time_s, text_reader=None, replay_reader=None):
        if frame_idx == 0:
            return SceneObservation(frame_idx=0, vod_time_s=vod_time_s, has_draft_ui=True)
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            has_minimap=True,
            clock_s=60.0 + (frame_idx - 1) * 5.0,
            clock_confidence=0.95,
        )

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _obs)

    db_path = tmp_path / "hud_fail.db"
    summary = pipeline.analyze_match(
        "fake.mp4",
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db_path,
        match_id="m213_hud",
        fps=0.2,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        vision_engine=_DraftOkHudEmptyVision(),
        rapid_engine=_FakeRapid(hits_per_table=0, see_lines=True),
    )
    assert summary.incomplete is True
    assert summary.error is not None and "hud_cards" in summary.error
    assert summary.vision_retries == 2
    assert summary.vision_empty_reads >= 30
    assert not db_path.exists()
    assert "hud_cards" in caplog.text


def test_t0213_flaky_vision_recovers_on_retry_and_stores_complete_data(tmp_path, monkeypatch):
    """When a fake Vision engine returns empty on its first call and valid text on retry,
    the retry recovers the names, counts the empty reads, and completes without error."""
    flaky = _FlakyVision(fail_calls=1)
    summary, db_path = _run_synthetic_pipeline(
        tmp_path,
        monkeypatch,
        surface="draft",
        vision_engine=flaky,
        rapid_engine=_FakeRapid(hits_per_table=4, see_lines=True),
        db_name="flaky_draft.db",
    )
    assert summary.incomplete is False
    assert summary.error is None
    assert summary.vision_retries == 1
    assert summary.vision_empty_reads > 0
    conn = sqlite3.connect(db_path)
    igns = [r[0] for r in conn.execute("SELECT ign FROM vod_players WHERE ign IS NOT NULL ORDER BY ign").fetchall()]
    conn.close()
    assert igns == ["Talen", "V1PER"]


def test_t0213_genuinely_blank_frame_does_not_retry_or_flag_incomplete(tmp_path, monkeypatch):
    """Opposite case: when neither Vision nor RapidOCR sees text, no retry or incomplete error fires."""
    summary, db_path = _run_synthetic_pipeline(
        tmp_path,
        monkeypatch,
        surface="draft",
        vision_engine=_AlwaysEmptyVision(),
        rapid_engine=_FakeRapid(hits_per_table=0, see_lines=False),
        db_name="blank_ok.db",
    )
    assert summary.incomplete is False
    assert summary.error is None
    assert summary.vision_retries == 0
    assert summary.vision_empty_reads > 0
