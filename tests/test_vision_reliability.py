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
    """T-0213 / T-0247: When Vision succeeds on draft then returns nothing on HUD cards while
    RapidOCR sees text, retries and worker restarts fire, an error is logged, hud_cards stays NULL
    (0/10 slots), and the rest of the game (draft + gameplay) is kept in the DB per ADR-0007."""

    class _DraftOkHudEmptyVision:
        def __init__(self) -> None:
            self.restarts = 0

        def restart(self) -> None:
            self.restarts += 1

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

    eng = _DraftOkHudEmptyVision()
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
        vision_engine=eng,
        rapid_engine=_FakeRapid(hits_per_table=0, see_lines=True),
    )
    assert summary.incomplete is False
    assert summary.error is None
    assert summary.vision_retries == 2
    assert eng.restarts >= 2
    assert summary.vision_empty_reads >= 30
    assert summary.hud_slot_map_resolved == 0
    assert db_path.exists()
    conn = sqlite3.connect(db_path)
    igns = [r[0] for r in conn.execute("SELECT ign FROM vod_players WHERE ign IS NOT NULL").fetchall()]
    hud_slots = [r[0] for r in conn.execute("SELECT hud_slot FROM vod_players WHERE hud_slot IS NOT NULL").fetchall()]
    conn.close()
    assert igns == ["V1PER"]
    assert hud_slots == []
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


def test_t0247_apple_vision_engine_auto_restarts_after_consecutive_empty_reads(monkeypatch):
    """T-0247: AppleVisionEngine restarts its worker after `empty_restart_threshold` consecutive
    empty reads, and resets the streak whenever any read returns text."""
    import sys
    import types

    calls = {"n": 0}

    class _FakeOCR:
        def __init__(self, *args, **kwargs):
            pass

        def recognize(self, px=False):
            calls["n"] += 1
            # Calls 1..3 empty -> triggers restart at 3; call 4 returns text -> resets streak.
            if calls["n"] <= 3:
                return []
            if calls["n"] == 4:
                return [("Kaelen", 0.96, (1.0, 2.0, 40.0, 14.0))]
            return []

    fake_mod = types.SimpleNamespace(ocrmac=types.SimpleNamespace(OCR=_FakeOCR))
    monkeypatch.setitem(sys.modules, "ocrmac", fake_mod)

    eng = AppleVisionEngine(use_worker=False, empty_restart_threshold=3)
    img = np.full((24, 60, 3), 120, dtype=np.uint8)
    assert eng.read_boxes(img) == []
    assert eng.read_boxes(img) == []
    assert eng.restarts == 0
    assert eng.read_boxes(img) == []
    assert eng.restarts == 1
    assert eng.consecutive_empty_reads == 0
    assert len(eng.read_boxes(img)) == 1
    assert eng.consecutive_empty_reads == 0
    assert eng.read_boxes(img) == []
    assert eng.read_boxes(img) == []
    assert eng.restarts == 1


def test_t0247_silent_after_n_calls_recovers_on_restart_and_stores_postgame(tmp_path, monkeypatch):
    """T-0247: a fake Vision engine that goes silent after N calls recovers when restarted
    and stores postgame rows without discarding the game."""

    class _SilentAfterNVision:
        def __init__(self, silent_after: int) -> None:
            self.silent_after = silent_after
            self.calls_since_restart = 0
            self.restarts = 0

        def restart(self) -> None:
            self.restarts += 1
            self.calls_since_restart = 0

        def read_boxes(self, crop_bgr, *, upscale: float = 1.0) -> List[OCRBox]:
            self.calls_since_restart += 1
            if self.calls_since_restart > self.silent_after:
                return []
            return [
                OCRBox(text="V1PER", confidence=0.96, bbox=(120.0, 75.0, 60.0, 18.0)),
                OCRBox(text="6/1/5", confidence=0.95, bbox=(360.0, 75.0, 50.0, 16.0)),
                OCRBox(text="14.2K", confidence=0.94, bbox=(460.0, 75.0, 50.0, 16.0)),
            ]

        def read_crops_parallel(self, crops: Dict[str, np.ndarray], *, max_workers: int = 4, upscale: float = 1.0):
            self.calls_since_restart += 1
            if self.calls_since_restart > self.silent_after:
                return {k: [] for k in sorted(crops)}
            out: Dict[str, List[OCRBox]] = {}
            for k in sorted(crops):
                if k == "blue_footer_0":
                    out[k] = [OCRBox(text="V1PER", confidence=0.97, bbox=(2.0, 2.0, 30.0, 10.0))]
                elif k == "red_footer_0":
                    out[k] = [OCRBox(text="Talen", confidence=0.99, bbox=(2.0, 2.0, 30.0, 10.0))]
                elif k == "blue_team_name":
                    out[k] = [OCRBox(text="SOL", confidence=0.98, bbox=(2.0, 2.0, 30.0, 10.0))]
                elif k == "red_team_name":
                    out[k] = [OCRBox(text="LUN", confidence=0.98, bbox=(2.0, 2.0, 30.0, 10.0))]
                else:
                    out[k] = []
            return out

    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": []}))
    blank = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    frames = [
        Frame(0, 0.0, blank),
        Frame(1, 10.0, blank),
        Frame(2, 20.0, blank),
        Frame(3, 30.0, blank),
        Frame(4, 40.0, blank),
    ]

    def _obs(img, profile, clock_reader, *, frame_idx, vod_time_s, text_reader=None, replay_reader=None):
        if frame_idx == 0:
            return SceneObservation(frame_idx=0, vod_time_s=vod_time_s, has_draft_ui=True)
        if frame_idx == 4:
            return SceneObservation(frame_idx=4, vod_time_s=vod_time_s, has_postgame_ui=True)
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            has_minimap=True,
            clock_s=60.0 + frame_idx * 10.0,
            clock_confidence=0.95,
        )

    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult

    def _fake_parse_postgame(img, profile, *, vision_engine=None, **kw):
        boxes = vision_engine.read_boxes(img[:60, :60]) if vision_engine is not None else []
        if not boxes:
            return PostGameResult([], None, None, None, None, None, None)
        return PostGameResult(
            rows=[
                PostGamePlayerRow(
                    side="blue",
                    slot=0,
                    ign="V1PER",
                    hero=None,
                    kills=6,
                    deaths=1,
                    assists=5,
                    gold=14200,
                    confidence=0.95,
                    field_confidences={"ign": 0.96, "kills": 0.95, "deaths": 0.95, "assists": 0.95, "gold": 0.94},
                )
            ],
            winner_side="blue",
            blue_kills=6,
            red_kills=1,
            blue_gold=14200,
            red_gold=9100,
            reconciled_with_hud=None,
        )

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _obs)
    monkeypatch.setattr(pipeline, "parse_postgame_frame", _fake_parse_postgame)

    # Goes silent after 1 call (draft succeeds, then hud_cards/postgame go silent until restart() resets it).
    eng = _SilentAfterNVision(silent_after=1)
    db_path = tmp_path / "t0247_recover.db"
    summary = pipeline.analyze_match(
        "fake.mp4",
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db_path,
        match_id="m247_ok",
        fps=0.1,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=True,
        vision_engine=eng,
        rapid_engine=_FakeRapid(hits_per_table=5, see_lines=True),
    )
    assert summary.incomplete is False
    assert summary.error is None
    assert eng.restarts >= 1
    assert summary.postgame_frames_parsed == 1
    assert db_path.exists()
    conn = sqlite3.connect(db_path)
    pg_rows = conn.execute("SELECT kills, deaths, assists, gold FROM vod_player_postgame").fetchall()
    conn.close()
    assert pg_rows == [(6, 1, 5, 14200)]


def test_t0247_permanently_silent_postgame_stores_screen_null_and_keeps_rest_of_game(tmp_path, monkeypatch, caplog):
    """T-0247: if Vision stays silent on postgame even after restarting the worker and retrying,
    store postgame as NULL (0 postgame rows) and keep the rest of the game (draft + gameplay)."""

    class _PostgameDeadVision:
        def __init__(self) -> None:
            self.restarts = 0

        def restart(self) -> None:
            self.restarts += 1

        def read_boxes(self, crop_bgr, *, upscale: float = 1.0) -> List[OCRBox]:
            return []

        def read_crops_parallel(self, crops: Dict[str, np.ndarray], *, max_workers: int = 4, upscale: float = 1.0):
            if "blue_footer_0" in crops:
                return {
                    k: ([OCRBox(text="V1PER", confidence=0.97, bbox=(2.0, 2.0, 30.0, 10.0))] if k == "blue_footer_0" else [])
                    for k in sorted(crops)
                }
            return {k: [] for k in sorted(crops)}

    caplog.set_level(logging.ERROR, logger="draftvision.pipeline")
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": []}))
    blank = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    frames = [
        Frame(0, 0.0, blank),
        Frame(1, 10.0, blank),
        Frame(2, 20.0, blank),
        Frame(3, 30.0, blank),
        Frame(4, 40.0, blank),
    ]

    def _obs(img, profile, clock_reader, *, frame_idx, vod_time_s, text_reader=None, replay_reader=None):
        if frame_idx == 0:
            return SceneObservation(frame_idx=0, vod_time_s=vod_time_s, has_draft_ui=True)
        if frame_idx == 4:
            return SceneObservation(frame_idx=4, vod_time_s=vod_time_s, has_postgame_ui=True)
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            has_minimap=True,
            clock_s=60.0 + frame_idx * 10.0,
            clock_confidence=0.95,
        )

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _obs)

    eng = _PostgameDeadVision()
    db_path = tmp_path / "t0247_null_pg.db"
    summary = pipeline.analyze_match(
        "fake.mp4",
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db_path,
        match_id="m247_pg_null",
        fps=0.1,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=True,
        vision_engine=eng,
        rapid_engine=_FakeRapid(hits_per_table=5, see_lines=True),
    )
    assert summary.incomplete is False
    assert summary.error is None
    assert eng.restarts >= 2
    assert summary.postgame_frames_parsed == 0
    assert db_path.exists()
    conn = sqlite3.connect(db_path)
    pg_count = conn.execute("SELECT COUNT(*) FROM vod_player_postgame").fetchone()[0]
    draft_igns = [r[0] for r in conn.execute("SELECT ign FROM vod_players WHERE ign IS NOT NULL").fetchall()]
    hud_count = conn.execute("SELECT COUNT(*) FROM vod_hud_frames WHERE is_valid = 1").fetchone()[0]
    conn.close()
    assert pg_count == 0
    assert draft_igns == ["V1PER"]
    assert hud_count >= 1
    assert "postgame" in caplog.text


def test_t0274_vision_worker_restarts_on_error_and_resets_empty_streak_on_good_read(monkeypatch):
    """T-0274 / T-0247 guards:
    1) _read_boxes_in_worker calls restart() when the worker pipe raises an exception, then recovers.
    2) A good read resets consecutive_empty_reads from a non-zero streak back to 0 (preventing spurious restart)."""
    import io
    import pickle
    import struct
    import sys
    import types

    # 1. Worker IPC error on attempt 0 triggers restart() and succeeds on attempt 1.
    payload = pickle.dumps(("ok", [("Zelmar", 0.96, (2.0, 4.0, 50.0, 14.0))]), protocol=pickle.HIGHEST_PROTOCOL)
    framed = struct.pack(">I", len(payload)) + payload

    class _BrokenProc:
        def __init__(self) -> None:
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")  # Immediate EOF -> raises EOFError on read

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    class _GoodProc:
        def __init__(self) -> None:
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(framed)

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    eng_w = AppleVisionEngine(use_worker=True, empty_restart_threshold=5)
    start_calls = {"n": 0}

    def _fake_start_worker():
        start_calls["n"] += 1
        # Only after restart() clears self._proc (or increments restarts) return the healthy worker.
        if eng_w.restarts == 0:
            eng_w._proc = _BrokenProc()  # type: ignore[assignment]
        else:
            eng_w._proc = _GoodProc()  # type: ignore[assignment]
        return eng_w._proc

    monkeypatch.setattr(eng_w, "_start_worker", _fake_start_worker)
    img = np.full((24, 60, 3), 120, dtype=np.uint8)
    boxes = eng_w._read_boxes_in_worker(img, upscale=1.0)
    assert eng_w.restarts == 1
    assert len(boxes) == 1 and boxes[0].text == "Zelmar"

    # 2. Good read resets non-zero consecutive_empty_reads streak (2 empties -> 1 hit -> 2 empties -> 0 restarts).
    seq = iter([[], [], [("Kaelen", 0.95, (1.0, 2.0, 40.0, 14.0))], [], []])

    class _SeqOCR:
        def __init__(self, *args, **kwargs):
            pass

        def recognize(self, px=False):
            return next(seq)

    monkeypatch.setitem(sys.modules, "ocrmac", types.SimpleNamespace(ocrmac=types.SimpleNamespace(OCR=_SeqOCR)))
    eng_s = AppleVisionEngine(use_worker=False, empty_restart_threshold=3)
    assert eng_s.read_boxes(img) == []
    assert eng_s.read_boxes(img) == []
    assert eng_s.consecutive_empty_reads == 2 and eng_s.restarts == 0
    assert len(eng_s.read_boxes(img)) == 1
    assert eng_s.consecutive_empty_reads == 0
    assert eng_s.read_boxes(img) == []
    assert eng_s.read_boxes(img) == []
    assert eng_s.restarts == 0
    assert eng_s.consecutive_empty_reads == 2


def test_t0313_hung_worker_times_out_kills_restarts_retries_once_and_returns_empty(tmp_path: Path) -> None:
    """T-0313: a stuck Vision worker hits the per-request deadline, is killed & restarted, retried once, then returns []."""
    import os
    import sys
    import time

    import pytest

    from draftvision.ocr.engines import AppleVisionEngine

    pid_log = tmp_path / "worker_pids.txt"
    fake_worker = tmp_path / "hung_worker.py"
    fake_worker.write_text(
        "import os, pickle, struct, sys, time\n"
        f"with open({str(pid_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(f'{os.getpid()}\\n')\n"
        "    f.flush()\n"
        "hdr = sys.stdin.buffer.read(4)\n"
        "if len(hdr) == 4:\n"
        "    (n,) = struct.unpack('>I', hdr)\n"
        "    sys.stdin.buffer.read(n)\n"
        "# Simulate a hung VNRecognizeTextRequest (well past the 2 s deadline).\n"
        "time.sleep(60.0)\n"
        "resp = pickle.dumps(('ok', [('STALE_LATE', 0.99, (0.0, 0.0, 20.0, 10.0))]), protocol=pickle.HIGHEST_PROTOCOL)\n"
        "sys.stdout.buffer.write(struct.pack('>I', len(resp)) + resp)\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )

    eng = AppleVisionEngine(
        use_worker=True,
        request_timeout_s=2.0,
        worker_cmd=[sys.executable, str(fake_worker)],
    )
    img = np.full((24, 60, 3), 120, dtype=np.uint8)
    t0 = time.monotonic()
    try:
        boxes = eng.read_boxes(img)
    finally:
        eng.close(force_kill=True)
    elapsed = time.monotonic() - t0

    assert boxes == []
    assert elapsed < 30.0, f"Expected two 2 s deadlines, not the 60 s hang; took {elapsed:.2f}s"
    assert eng.timeouts == 2
    assert eng.restarts == 2

    pids = [int(line.strip()) for line in pid_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pids) == 2 and len(set(pids)) == 2, f"Expected 2 distinct worker PIDs (1 initial + 1 retry), got {pids}"
    for pid in pids:
        with pytest.raises(OSError):
            os.kill(pid, 0)


def test_t0313_hung_worker_recovers_on_single_retry_after_restart(tmp_path: Path) -> None:
    """T-0313: when the first worker hangs and is killed/restarted, the single retry succeeds and counts 1 timeout."""
    import sys

    from draftvision.ocr.engines import AppleVisionEngine

    marker = tmp_path / "hung_once.flag"
    fake_worker = tmp_path / "flaky_worker.py"
    fake_worker.write_text(
        "import os, pickle, struct, sys, time\n"
        "from pathlib import Path\n"
        f"marker = Path({str(marker)!r})\n"
        "hdr = sys.stdin.buffer.read(4)\n"
        "if len(hdr) == 4:\n"
        "    (n,) = struct.unpack('>I', hdr)\n"
        "    sys.stdin.buffer.read(n)\n"
        "if not marker.exists():\n"
        "    marker.write_text('hung', encoding='utf-8')\n"
        "    time.sleep(60.0)\n"
        "resp = pickle.dumps(('ok', [('Zelmar', 0.96, (2.0, 3.0, 44.0, 14.0))]), protocol=pickle.HIGHEST_PROTOCOL)\n"
        "sys.stdout.buffer.write(struct.pack('>I', len(resp)) + resp)\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )

    eng = AppleVisionEngine(
        use_worker=True,
        request_timeout_s=2.0,
        worker_cmd=[sys.executable, str(fake_worker)],
    )
    img = np.full((24, 60, 3), 120, dtype=np.uint8)
    try:
        boxes = eng.read_boxes(img)
    finally:
        eng.close(force_kill=True)

    assert len(boxes) == 1 and boxes[0].text == "Zelmar"
    assert eng.timeouts == 1
    assert eng.restarts == 1


def test_t0313_run_summary_and_batch_summary_count_vision_timeouts(tmp_path: Path, monkeypatch) -> None:
    """T-0313: vision_timeouts are surfaced in MatchAnalysisSummary and summed into BatchRunSummary / manifest.json."""
    import json
    import sys

    from draftvision.batch import run_batch
    from draftvision.ocr.engines import AppleVisionEngine
    from draftvision.pipeline import MatchAnalysisSummary
    from draftvision.schema import open_db

    # 1. Pipeline MatchAnalysisSummary reports vision_timeouts from a stuck Vision worker.
    fake_worker = tmp_path / "silent_worker.py"
    fake_worker.write_text(
        "import struct, sys, time\n"
        "hdr = sys.stdin.buffer.read(4)\n"
        "if len(hdr) == 4:\n"
        "    (n,) = struct.unpack('>I', hdr)\n"
        "    sys.stdin.buffer.read(n)\n"
        "time.sleep(2.0)\n",
        encoding="utf-8",
    )
    hung_eng = AppleVisionEngine(
        use_worker=True,
        request_timeout_s=0.10,
        worker_cmd=[sys.executable, str(fake_worker)],
    )

    try:
        m_summary, _ = _run_synthetic_pipeline(
            tmp_path,
            monkeypatch,
            surface="draft",
            vision_engine=hung_eng,
            rapid_engine=_FakeRapid(hits_per_table=0, see_lines=False),
            db_name="m_timeout.db",
        )
    finally:
        hung_eng.close(force_kill=True)
    assert m_summary.vision_timeouts >= 2

    # 2. BatchRunSummary sums vision_timeouts across games and persists them in manifest.json & summary.json.
    list_csv = tmp_path / "matches.csv"
    v1 = tmp_path / "g1.mp4"
    v2 = tmp_path / "g2.mp4"
    v1.write_bytes(b"fake")
    v2.write_bytes(b"fake")
    list_csv.write_text(f"match_id,source,profile\ng1,{v1},mpl_id_s16\ng2,{v2},mpl_id_s16\n", encoding="utf-8")

    timeouts_by_id = {"g1": 2, "g2": 1}

    def _fake_analyze(vod_path, *, db_path, match_id, **kw):
        conn = open_db(db_path)
        conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES (?, 'mpl_id_s16')", (match_id,))
        conn.commit()
        conn.close()
        return MatchAnalysisSummary(
            match_id=match_id,
            profile="mpl_id_s16",
            frames_decoded=10,
            valid_gameplay_frames=5,
            draft_frames_parsed=1,
            postgame_frames_parsed=1,
            hud_slot_map_resolved=10,
            core_events=0,
            spell_events=0,
            item_purchases=0,
            minimap_tracks=0,
            minimap_visible_tracks=0,
            turret_events=0,
            draftpicks_game_key=None,
            qa_out=None,
            elapsed_s=0.1,
            vision_timeouts=timeouts_by_id[match_id],
        )

    out_dir = tmp_path / "batch_out"
    b_summary = run_batch(list_csv, out_dir, runner_fn=_fake_analyze, free_bytes_fn=lambda _: 100 * (1024**3))
    assert b_summary.vision_timeouts == 3
    manifest_data = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["games"]["g1"]["vision_timeouts"] == 2
    assert manifest_data["games"]["g2"]["vision_timeouts"] == 1
    summary_data = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["vision_timeouts"] == 3




def test_t0330_worker_hung_before_reading_input_hits_deadline(tmp_path: Path) -> None:
    """T-0330: a worker that never reads its input fills the pipe; sending the request must time out too."""
    import sys
    import threading

    from draftvision.ocr.engines import AppleVisionEngine

    fake_worker = tmp_path / "deaf_worker.py"
    fake_worker.write_text("import time\ntime.sleep(60.0)\n", encoding="utf-8")
    eng = AppleVisionEngine(use_worker=True, request_timeout_s=0.5, worker_cmd=[sys.executable, str(fake_worker)])
    img = np.full((400, 600, 3), 120, dtype=np.uint8)  # far larger than any OS pipe buffer
    out: list = []
    reader = threading.Thread(target=lambda: out.append(eng.read_boxes(img)), daemon=True)
    reader.start()
    reader.join(30.0)
    hung = reader.is_alive()
    proc = eng._proc
    if proc is not None:
        proc.kill()
    assert not hung, "sending the request blocked past the deadline"
    assert out == [[]]
    assert eng.timeouts == 2


def test_t0330_large_request_reaches_a_slow_worker_whole(tmp_path: Path) -> None:
    """T-0330: a request larger than the pipe buffer is sent in pieces and arrives intact."""
    import sys

    from draftvision.ocr.engines import AppleVisionEngine

    fake_worker = tmp_path / "slow_worker.py"
    fake_worker.write_text(
        "import pickle, struct, sys, time\n"
        "time.sleep(0.2)\n"
        "(n,) = struct.unpack('>I', sys.stdin.buffer.read(4))\n"
        "req = pickle.loads(sys.stdin.buffer.read(n))\n"
        "resp = pickle.dumps(('ok', [(str(sum(req['bytes'])), 0.9, (0.0, 0.0, 9.0, 9.0))]))\n"
        "sys.stdout.buffer.write(struct.pack('>I', len(resp)) + resp)\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )
    eng = AppleVisionEngine(use_worker=True, request_timeout_s=20.0, worker_cmd=[sys.executable, str(fake_worker)])
    img = np.random.default_rng(7).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    try:
        boxes = eng.read_boxes(img)
    finally:
        eng.close(force_kill=True)
    assert [b.text for b in boxes] == [str(int(img.sum()))]
    assert eng.timeouts == 0
