import cv2
import numpy as np

from draftvision.events import extract_core_events, save_events_to_db
from draftvision.ocr.engines import FixedFontDigitMatcher
from draftvision.ocr.hud import HUDFrameReading, save_hud_frames_to_db
from draftvision.ocr.smoother import smooth_hud_series
from draftvision.schema import open_db


def _render_digit_crop(text: str) -> np.ndarray:
    canvas = np.zeros((40, 80, 3), dtype=np.uint8)
    cv2.putText(canvas, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def test_fixed_font_digit_matcher_learns_and_matches():
    matcher = FixedFontDigitMatcher()
    assert matcher.learn("m6:kills", _render_digit_crop("012"), "012")
    assert matcher.learn("m6:kills", _render_digit_crop("345"), "345")
    assert matcher.learn("m6:kills", _render_digit_crop("678"), "678")
    assert matcher.learn("m6:kills", _render_digit_crop("90"), "90")

    txt, conf = matcher.read("m6:kills", _render_digit_crop("37"))
    assert txt == "37" and conf >= 0.85

    # Unknown ROI returns (None, 0.0) cleanly.
    assert matcher.read("unseen:roi", _render_digit_crop("37")) == (None, 0.0)


def test_smooth_hud_series_filters_spikes_enforces_monotonic_and_rejects_gold_jumps():
    frames = [
        HUDFrameReading(0, 0.0, "IN_GAME", True, 60.0, 0.95, 1, 0, 0.9, 5000, 4800, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        # Single-frame OCR spike on kills (81) and gold (+40k in 1s)
        HUDFrameReading(1, 1.0, "IN_GAME", True, 61.0, 0.95, 81, 0, 0.9, 45000, 4900, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(2, 2.0, "IN_GAME", True, 62.0, 0.95, 1, 0, 0.9, 5300, 5000, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        # Replay frame must stay all-NULL
        HUDFrameReading(3, 3.0, "REPLAY", False),
        # Sustained drop in blue_kills (1 -> 0 -> 0) violates monotonic counter -> becomes NULL
        HUDFrameReading(4, 4.0, "IN_GAME", True, 64.0, 0.95, 0, 0, 0.9, 5600, 5200, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(5, 5.0, "IN_GAME", True, 65.0, 0.95, 0, 0, 0.9, 5800, 5300, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        # Sudden sustained gold jump (+20k in 1s) rejected by gold jump guard
        HUDFrameReading(6, 6.0, "IN_GAME", True, 66.0, 0.95, 2, 0, 0.9, 26000, 5400, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(7, 7.0, "IN_GAME", True, 67.0, 0.95, 2, 0, 0.9, 26200, 5500, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
    ]
    smoothed = smooth_hud_series(frames, window=3, max_gold_jump_per_s=5000.0)
    assert smoothed[1].blue_kills == 1
    assert smoothed[1].blue_gold == 5300
    assert smoothed[3].is_valid is False and smoothed[3].blue_gold is None
    assert smoothed[4].blue_kills is None and smoothed[5].blue_kills is None
    assert smoothed[6].blue_gold is None


def test_extract_core_events_and_idempotent_sqlite_persistence():
    frames = [
        HUDFrameReading(0, 0.0, "IN_GAME", True, 60.0, 0.95, 0, 0, 0.95, 4000, 4000, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        # First blood + blue kill 1 at 120s
        HUDFrameReading(1, 60.0, "IN_GAME", True, 120.0, 0.95, 1, 0, 0.95, 8000, 7500, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        # Teamfight burst within 10s + Turtle taken
        HUDFrameReading(2, 65.0, "IN_GAME", True, 125.0, 0.95, 2, 1, 0.95, 9200, 8000, 0.95, 0, 0, 0.95, 1, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(3, 70.0, "IN_GAME", True, 130.0, 0.95, 3, 1, 0.95, 10500, 8200, 0.95, 1, 0, 0.95, 1, 0, 0.95, 0, 0, 0.95),
        # Pause and resume
        HUDFrameReading(4, 75.0, "PAUSE", False),
        HUDFrameReading(5, 100.0, "IN_GAME", True, 160.0, 0.95, 3, 1, 0.95, 14500, 10500, 0.95, 1, 0, 0.95, 1, 0, 0.95, 1, 0, 0.95),
    ]
    events = extract_core_events(frames, gold_swing_window_s=60.0, gold_swing_threshold=2500)
    types = [e.event_type for e in events]
    assert "FIRST_BLOOD" in types
    assert types.count("KILL") == 4
    assert "TURTLE_TAKEN" in types
    assert "TURRET_DESTROYED" in types
    assert "LORD_TAKEN" in types
    assert "TEAMFIGHT_WINDOW" in types
    assert "GOLD_SWING" in types
    assert "PAUSE" in types and "RESUME" in types

    tf = next(e for e in events if e.event_type == "TEAMFIGHT_WINDOW")
    assert tf.side == "blue" and tf.payload["blue_kills"] == 3 and tf.payload["red_kills"] == 1

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('m_test')")
    assert save_hud_frames_to_db(conn, "m_test", frames) == len(frames)
    first_ins = save_events_to_db(conn, "m_test", events)
    second_ins = save_events_to_db(conn, "m_test", events)
    assert first_ins == len(events) and second_ins == 0
    conn.close()
