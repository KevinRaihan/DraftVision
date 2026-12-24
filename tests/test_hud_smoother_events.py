from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.events import extract_core_events, save_events_to_db
from draftvision.ocr.engines import FixedFontDigitMatcher
from draftvision.ocr.hud import (
    HUDFrameReading,
    HUDReader,
    ensure_match_row,
    save_hud_frames_to_db,
)
from draftvision.ocr.smoother import _confirm_monotonic_column, smooth_hud_series
from draftvision.profiles import load_profile
from draftvision.scene import SceneDecision
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
M6_FRAME_1200 = REPO_ROOT / "outputs" / "calibrate_m6_postgame" / "frame_1200s.png"


def _render_digit_crop(text: str) -> np.ndarray:
    canvas = np.zeros((40, 80, 3), dtype=np.uint8)
    cv2.putText(canvas, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def test_fixed_font_digit_matcher_requires_consensus_and_rejects_dissimilar_glyphs():
    matcher = FixedFontDigitMatcher(min_agree_reads=3)
    crop_1 = _render_digit_crop("1")
    crop_7 = _render_digit_crop("7")

    # 1 or 2 reads must NOT promote a template yet.
    matcher.learn("m6:counters", crop_1, "1", confidence=0.88)
    matcher.learn("m6:counters", crop_1, "1", confidence=0.91)
    assert matcher.has_template("m6:counters", "1") is False

    # 3rd agreeing read promotes '1' with confidence capped at min(0.88, 0.91, 0.95) = 0.88.
    matcher.learn("m6:counters", crop_1, "1", confidence=0.95)
    assert matcher.has_template("m6:counters", "1") is True
    txt, conf = matcher.read("m6:counters", crop_1)
    assert txt == "1" and conf <= 0.88

    # Misreading a real '7' as '1' must fail verify() and NOT corrupt stored '1'.
    assert matcher.verify("m6:counters", crop_7, "1") is False
    assert matcher.learn("m6:counters", crop_7, "1", confidence=0.98) is False
    assert matcher.read("m6:counters", crop_7) == (None, 0.0)


@pytest.mark.local
def test_frame_1200s_red_turret_never_reads_1_even_from_empty_bank():
    from tests._local import require_local_paths

    require_local_paths(M6_FRAME_1200)
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    im = cv2.imread(str(M6_FRAME_1200), cv2.IMREAD_COLOR)
    assert im is not None
    reader = HUDReader(prof)
    dec = SceneDecision(0, 1200.0, "IN_GAME", True, 852.0, 0.98, 852.0, "live")
    reading = reader.read_frame(im, dec)
    assert reading.red_turrets in (7, None)
    assert reading.red_turrets != 1
    assert reader.tier1.has_template(reader._font_bank_key("red_turret"), "1") is False


def test_smooth_hud_series_requires_3_reads_recovers_high_water_and_splits_games():
    frames = [
        # Edge spike at index 0 (15 kills) followed by real 5, 5, 5 -> 15 must NOT lock high_water!
        HUDFrameReading(0, 0.0, "IN_GAME", True, 60.0, 0.95, 15, 0, 0.99, 5000, 4800, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(1, 1.0, "IN_GAME", True, 61.0, 0.95, 5, 0, 0.90, 5100, 4900, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(2, 2.0, "IN_GAME", True, 62.0, 0.95, 5, 0, 0.90, 5200, 5000, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(3, 3.0, "IN_GAME", True, 63.0, 0.95, 5, 0, 0.90, 5300, 5100, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        # Spike beside an unread (None) frame must NOT invent 10 kills or block real kill 6!
        HUDFrameReading(4, 4.0, "IN_GAME", True, 64.0, 0.95, None, 0, 0.90, 5400, 5200, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(5, 5.0, "IN_GAME", True, 65.0, 0.95, 15, 0, 0.40, 45000, 5250, 0.4, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(6, 6.0, "IN_GAME", True, 66.0, 0.95, 6, 0, 0.92, 5600, 5300, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(7, 7.0, "IN_GAME", True, 67.0, 0.95, 6, 0, 0.92, 5700, 5350, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        HUDFrameReading(8, 8.0, "IN_GAME", True, 68.0, 0.95, 6, 0, 0.92, 5800, 5400, 0.9, 0, 0, 0.9, 0, 0, 0.9, 0, 0, 0.9),
        # Replay stays all-NULL
        HUDFrameReading(9, 9.0, "REPLAY", False),
    ]
    smoothed = smooth_hud_series(frames, window=3, max_gold_jump_per_s=5000.0)
    assert smoothed[0].blue_kills is None
    assert smoothed[1].blue_kills == 5
    assert smoothed[5].blue_kills is None  # spike beside None rejected
    assert smoothed[6].blue_kills == 6 and smoothed[7].blue_kills == 6 and smoothed[8].blue_kills == 6
    assert smoothed[9].is_valid is False and smoothed[9].blue_gold is None


def test_events_cutaway_intervals_first_blood_null_gold_and_overlapping_hud_reruns():
    frames = [
        # First frame has red_kills=None -> blue 0->1 must NOT fabricate FIRST_BLOOD!
        HUDFrameReading(0, 10.0, "IN_GAME", True, 60.0, 0.95, 0, None, 0.95, 4000, 4000, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(1, 11.0, "IN_GAME", True, 61.0, 0.95, 1, 0, 0.95, 4200, 4000, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        # Same-sample double kill isolated (>15s after kill 1) -> TEAMFIGHT_WINDOW has net_gold_swing=None (never 0!)
        HUDFrameReading(2, 45.0, "IN_GAME", True, 95.0, 0.95, 3, 0, 0.95, 5000, 4200, 0.95, 1, 0, 0.95, 1, 0, 0.95, 0, 0, 0.95),
        # Cutaway of 20s during which 2 kills happened -> stored as interval, NOT clustered into fake teamfight!
        HUDFrameReading(3, 50.0, "REPLAY", False),
        HUDFrameReading(4, 65.0, "IN_GAME", True, 115.0, 0.95, 5, 0, 0.95, 8500, 4800, 0.95, 1, 0, 0.95, 1, 0, 0.95, 1, 0, 0.95),
    ]
    events = extract_core_events(frames, gold_swing_window_s=60.0, gold_swing_threshold=2500)
    types = [e.event_type for e in events]
    assert "FIRST_BLOOD" not in types
    tfs = [e for e in events if e.event_type == "TEAMFIGHT_WINDOW"]
    assert len(tfs) == 1
    assert tfs[0].payload["net_gold_swing"] is None

    cutaway_kills = [e for e in events if e.event_type == "KILL" and e.payload and e.payload.get("uncertain_window")]
    assert len(cutaway_kills) == 2
    assert all(k.game_clock_s is None and k.payload["clock_min_s"] == 95.0 and k.payload["clock_max_s"] == 115.0 for k in cutaway_kills)

    turret_ev = next(e for e in events if e.event_type == "TURRET_DESTROYED")
    assert turret_ev.side == "blue" and turret_ev.payload["side_role"] == "taker"

    # Overlapping HUD windows keyed by absolute VOD time never overwrite valid rows with NULLs.
    conn = open_db(":memory:")
    ensure_match_row(conn, "m_overlap", source_url="https://example.com/vod1", profile_name="m6_world")
    with pytest.raises(ValueError, match="source_url"):
        ensure_match_row(conn, "m_overlap", source_url="https://example.com/vod2", profile_name="m6_world")

    win1 = [
        HUDFrameReading(0, 0.0, "IN_GAME", True, 60.0, 0.95, 1, 0, 0.95, 4000, 4000, 0.95),
        HUDFrameReading(1, 6.0, "IN_GAME", True, 66.0, 0.95, 2, 0, 0.95, 4500, 4100, 0.95),
    ]
    # Window 2 restarts frame_idx at 0 for vod_time_s=6.0 with an invalid frame at 6.0 and valid frame at 8.0!
    win2 = [
        HUDFrameReading(0, 6.0, "UNKNOWN", False),
        HUDFrameReading(1, 8.0, "IN_GAME", True, 68.0, 0.95, 2, 1, 0.95, 4700, 4300, 0.95),
    ]
    save_hud_frames_to_db(conn, "m_overlap", win1)
    save_hud_frames_to_db(conn, "m_overlap", win2)

    rows = conn.execute(
        "SELECT frame_idx, vod_time_s, is_valid, blue_kills FROM vod_hud_frames WHERE match_id='m_overlap' ORDER BY frame_idx"
    ).fetchall()
    assert [(r["frame_idx"], r["vod_time_s"], r["is_valid"], r["blue_kills"]) for r in rows] == [
        (0, 0.0, 1, 1),
        (6000, 6.0, 1, 2),  # Valid row at 6.0s preserved despite invalid rerun!
        (8000, 8.0, 1, 2),
    ]
    # Idempotent event save converges cleanly.
    save_events_to_db(conn, "m_overlap", events)
    assert save_events_to_db(conn, "m_overlap", events) == 0
    conn.close()


def test_restored_core_events_and_smoother_guards():
    # Restore explicit assertions for FIRST_BLOOD, TURTLE_TAKEN, LORD_TAKEN, GOLD_SWING,
    # PAUSE, RESUME, gold-jump rejection, and falling monotonic counters (T-0123).
    raw_series = [
        HUDFrameReading(0, 0.0, "IN_GAME", True, 60.0, 0.95, 2, 0, 0.95, 5000, 4800, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(1, 1.0, "IN_GAME", True, 61.0, 0.95, 2, 0, 0.95, 5100, 4900, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(2, 2.0, "IN_GAME", True, 62.0, 0.95, 2, 0, 0.95, 5200, 5000, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        # Falling counter (2 -> 1 -> 1 -> 1) must be nulled by monotonic guard
        HUDFrameReading(3, 3.0, "IN_GAME", True, 63.0, 0.95, 1, 0, 0.95, 5300, 5100, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(4, 4.0, "IN_GAME", True, 64.0, 0.95, 1, 0, 0.95, 5400, 5200, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        # Implausible gold jump (+25k in 1s) rejected by gold jump guard
        HUDFrameReading(5, 5.0, "IN_GAME", True, 65.0, 0.95, 2, 0, 0.95, 30400, 5300, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(6, 6.0, "IN_GAME", True, 66.0, 0.95, 2, 0, 0.95, 30600, 5400, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
    ]
    sm = smooth_hud_series(raw_series, window=3, max_gold_jump_per_s=5000.0)
    assert sm[3].blue_kills is None and sm[4].blue_kills is None
    assert sm[5].blue_gold is None and sm[6].blue_gold is None

    clean_frames = [
        HUDFrameReading(0, 0.0, "IN_GAME", True, 60.0, 0.95, 0, 0, 0.95, 4000, 4000, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(1, 30.0, "IN_GAME", True, 90.0, 0.95, 1, 0, 0.95, 6500, 5200, 0.95, 0, 0, 0.95, 1, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(2, 45.0, "IN_GAME", True, 105.0, 0.95, 2, 1, 0.95, 9200, 5600, 0.95, 1, 0, 0.95, 1, 0, 0.95, 0, 0, 0.95),
        HUDFrameReading(3, 50.0, "PAUSE", False, pause_started_vod_s=46.0),
        HUDFrameReading(4, 70.0, "IN_GAME", True, 110.0, 0.95, 2, 1, 0.95, 10500, 6000, 0.95, 1, 0, 0.95, 1, 0, 0.95, 1, 0, 0.95),
    ]
    evs = extract_core_events(clean_frames, gold_swing_window_s=60.0, gold_swing_threshold=2500)
    ev_types = {e.event_type for e in evs}
    assert {"FIRST_BLOOD", "KILL", "TURTLE_TAKEN", "TURRET_DESTROYED", "LORD_TAKEN", "GOLD_SWING", "PAUSE", "RESUME"}.issubset(ev_types)
    fb = next(e for e in evs if e.event_type == "FIRST_BLOOD")
    assert fb.side == "blue" and fb.game_clock_s == 90.0
    p_ev = next(e for e in evs if e.event_type == "PAUSE")
    assert p_ev.vod_time_s == 46.0


def test_first_counter_reading_never_invents_preclip_events_and_subsequent_rises_still_emit():
    """T-0141: a counter's first readable value is ALWAYS a baseline (even after an unread start), never an invented event."""
    # Counters unread for 8 s, then first read as blue=1, red=4 turrets, red=1 lord, blue=2 turtles -> 0 pre-clip events;
    # subsequent real rise red_turrets 4 -> 5 at t=672 DOES emit 1 event!
    frames = [
        HUDFrameReading(i, float(i), "IN_GAME", True, float(665 + i), 0.95, 9, 10, 0.9, 30000, 33000, 0.9,
                        None, None, None, None, None, None, None, None, None)
        for i in range(8)
    ] + [
        HUDFrameReading(8, 8.0, "IN_GAME", True, 671.0, 0.95, 9, 10, 0.9, 30000, 33000, 0.9,
                        1, 4, 0.99, 2, 1, 0.99, 0, 1, 0.96),
        HUDFrameReading(9, 9.0, "IN_GAME", True, 672.0, 0.95, 9, 10, 0.9, 30000, 33000, 0.9,
                        1, 5, 0.95, 2, 1, 0.99, 0, 1, 0.96),
    ]
    events = extract_core_events(frames)
    obj_events = [e for e in events if e.event_type in ("TURRET_DESTROYED", "TURTLE_TAKEN", "LORD_TAKEN")]
    assert len(obj_events) == 1
    assert obj_events[0].event_type == "TURRET_DESTROYED"
    assert obj_events[0].side == "red"
    assert obj_events[0].game_clock_s == 672.0
    assert obj_events[0].payload["count"] == 5

    # Baseline right at start also emits nothing.
    baseline = [
        HUDFrameReading(i, float(i), "IN_GAME", True, float(665 + i), 0.95, 9, 10, 0.9, 30000, 33000, 0.9,
                        1, 3, 0.9, 2, 1, 0.9, 0, 1, 0.9)
        for i in range(4)
    ]
    assert [e for e in extract_core_events(baseline) if e.event_type == "TURRET_DESTROYED"] == []


@pytest.mark.local
def test_t0141_reused_hud_reader_reads_red_turret_and_lord_zero_across_real_m6_clip():
    """T-0141: one reused HUDReader must keep reading red_turret=0 and red_lord=0 after learning blue's '0'."""
    from tests._local import require_local_paths

    clip = REPO_ROOT / "outputs" / "clips" / "m6_g5_700_790.mp4"
    require_local_paths(clip)
    from draftvision.video import stream_frames

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    reader = HUDReader(prof)
    frames = list(stream_frames(str(clip), fps=2.0, start_s=0.0, duration_s=10.0))
    assert len(frames) >= 10
    results = []
    for f in frames:
        dec = SceneDecision(f.index, f.vod_time_s, "IN_GAME", True, 355.0 + f.vod_time_s, 0.98, 355.0 + f.vod_time_s, "live")
        r = reader.read_frame(f.image_bgr, dec)
        results.append((r.red_turrets, r.red_lords))
    # Every sampled frame in the first 10s of m6_g5_700_790 has red_turrets=0 and red_lords=0.
    assert results[0] == (0, 0)
    assert all(pair == (0, 0) for pair in results), f"Reused reader dropped 0s: {results}"


def test_t0163_impossible_jump_low_conf_rise_and_later_lower_withdrawal_with_controls():
    """T-0163: reject impossible jumps, weak low-conf rises, and reverted plateaus; keep real rises and valid cutaways."""
    def _series(col: str, conf_col: str, vals_confs: list[tuple[int | None, float | None]], clocks: list[float] | None = None):
        out = []
        for i, (v, c) in enumerate(vals_confs):
            clk = (700.0 + i) if clocks is None else clocks[i]
            kw = {col: v, conf_col: c}
            out.append(
                HUDFrameReading(
                    i, 1000.0 + i, "IN_GAME", True, clk, 0.99,
                    0, 0, 0.99, 40000, 40000, 0.99,
                    **kw,
                )
            )
        return out

    def _obj_events(frames):
        return [
            e for e in extract_core_events(smooth_hud_series(frames))
            if e.event_type in ("LORD_TAKEN", "TURRET_DESTROYED", "TURTLE_TAKEN")
        ]

    # 1. Impossible jump: 0 -> 8 Lords in 1s (even at high conf 0.95 followed by None) -> 0 events.
    imp = _series("red_lords", "lords_confidence", [(0, 0.95)] * 20 + [(8, 0.95)] * 6 + [(None, None)] * 20)
    assert _obj_events(imp) == []

    # Opposite control: +2 Lords across a 200s cutaway IS physically possible -> 2 windowed events.
    cut_clocks = [700.0 + i for i in range(10)] + [905.0 + i for i in range(10)]
    valid_cut = _series("red_lords", "lords_confidence", [(0, 0.95)] * 10 + [(2, 0.92)] * 10, clocks=cut_clocks)
    assert len(_obj_events(valid_cut)) == 2

    # 2. Low-confidence (0.57) turret rise for 6s or 10s followed by None -> 0 events.
    for secs in (6, 10):
        weak = _series("red_turrets", "turrets_confidence", [(0, 0.95)] * 20 + [(1, 0.57)] * secs + [(None, None)] * 20)
        assert _obj_events(weak) == [], f"Weak {secs}s rise at 0.57 should produce 0 events"

    # Opposite control A: low-conf rise later confirmed by high-conf (0.85) -> 1 event!
    confirmed_later = _series("red_turrets", "turrets_confidence", [(0, 0.95)] * 20 + [(1, 0.57)] * 4 + [(1, 0.88)] * 10)
    assert len(_obj_events(confirmed_later)) == 1

    # Opposite control B: real Lord 0 -> 1 at 0.90 stays -> 1 event!
    ctrl = _series("red_lords", "lords_confidence", [(0, 0.95)] * 20 + [(1, 0.90)] * 20)
    evs_ctrl = _obj_events(ctrl)
    assert len(evs_ctrl) == 1 and evs_ctrl[0].event_type == "LORD_TAKEN"

    # 3. Later lower reading withdraws even a high-conf (0.90) 10s false plateau (0x20 -> 1x10 -> 0x20) -> 0 events!
    reverted = _series("red_turrets", "turrets_confidence", [(0, 0.95)] * 20 + [(1, 0.90)] * 10 + [(0, 0.95)] * 20)
    assert _obj_events(reverted) == []

    # False early plateau (t=720) followed by 0s then a REAL rise (t=746) -> 1 event at ~746, NOT 720!
    early_false_then_real = _series(
        "red_turrets", "turrets_confidence",
        [(0, 0.95)] * 20 + [(1, 0.90)] * 6 + [(0, 0.95)] * 20 + [(1, 0.92)] * 20,
    )
    evs_efr = _obj_events(early_false_then_real)
    assert len(evs_efr) == 1 and evs_efr[0].game_clock_s >= 745.0

    # Opposite control C: real rise (1x25) with brief 2-frame OCR glitch (0,0) then 1x25 -> NOT withdrawn!
    real_with_glitch = _series(
        "red_turrets", "turrets_confidence",
        [(0, 0.95)] * 20 + [(1, 0.92)] * 25 + [(0, 0.80)] * 2 + [(1, 0.92)] * 25,
    )
    evs_gl = _obj_events(real_with_glitch)
    assert len(evs_gl) == 1 and evs_gl[0].game_clock_s == 720.0


def test_eval_matches_window_timed_events_by_containment():
    from draftvision.eval import _match_events_1to1

    gt = [{"event_type": "TURRET_DESTROYED", "side": "red", "game_clock_s": 400.0}]
    pred = [
        {
            "side": "red",
            "game_clock_s": None,
            "clock_min_s": 355.0,
            "clock_max_s": 403.0,
        }
    ]
    assert _match_events_1to1(gt, pred)[0] == 1
    outside = [{"event_type": "TURRET_DESTROYED", "side": "red", "game_clock_s": 410.0}]
    assert _match_events_1to1(outside, pred) == (0, 1, 1, None)


def test_t0168_smoother_rejects_counter_values_above_game_maximums():
    """T-0163/T-0168: counters above MLBB physical maximums (3 turtles, 9 turrets) stay NULL even after long gaps."""
    def _build(col: str, conf_col: str, segments: list[tuple[int, float, int]]):
        # segments: list of (value, start_clock_s, count_at_1fps)
        out = []
        idx = 0
        for val, clk0, cnt in segments:
            for k in range(cnt):
                clk = clk0 + k
                kw = {
                    "frame_idx": idx,
                    "vod_time_s": clk,
                    "scene": "IN_GAME",
                    "is_valid": True,
                    "game_clock_s": clk,
                    "clock_confidence": 0.99,
                    "blue_kills": 5,
                    "red_kills": 5,
                    "kills_confidence": 0.99,
                    "blue_gold": 25000,
                    "red_gold": 25000,
                    "gold_confidence": 0.99,
                    "blue_turrets": 0,
                    "red_turrets": 0,
                    "turrets_confidence": 0.99,
                    "blue_turtles": 0,
                    "red_turtles": 0,
                    "turtles_confidence": 0.99,
                    "blue_lords": 0,
                    "red_lords": 0,
                    "lords_confidence": 0.99,
                }
                kw[col] = val
                kw[conf_col] = 0.99
                out.append(HUDFrameReading(**kw))
                idx += 1
        return out

    # Turtles: valid 0 -> 1 -> 2 -> 3 (spaced 120s apart so max_step allows +1), then impossible 4 (120s later, 6x 0.99).
    turtle_frames = _build(
        "blue_turtles",
        "turtles_confidence",
        [(0, 100.0, 5), (1, 220.0, 5), (2, 340.0, 5), (3, 460.0, 5), (4, 580.0, 6)],
    )
    smoothed_t = smooth_hud_series(turtle_frames)
    assert all((f.blue_turtles is None or f.blue_turtles <= 3) for f in smoothed_t)
    assert max(f.blue_turtles for f in smoothed_t if f.blue_turtles is not None) == 3
    turtle_evs = [e for e in extract_core_events(smoothed_t) if e.event_type == "TURTLE_TAKEN"]
    assert len(turtle_evs) == 3

    # Turrets: valid baseline 9 (800s), then impossible 10 (60s later -> max_step=4 allows +1, 6x 0.99) -> 0 new events.
    turret_frames = _build(
        "red_turrets",
        "turrets_confidence",
        [(8, 700.0, 5), (9, 760.0, 5), (10, 820.0, 6)],
    )
    smoothed_r = smooth_hud_series(turret_frames)
    assert all((f.red_turrets is None or f.red_turrets <= 9) for f in smoothed_r)
    assert max(f.red_turrets for f in smoothed_r if f.red_turrets is not None) == 9
    turret_evs = [e for e in extract_core_events(smoothed_r) if e.event_type == "TURRET_DESTROYED"]
    assert len(turret_evs) == 1  # only 8 -> 9; 9 -> 10 is rejected!


def test_t0177_sparse_end_of_game_tail_confirms_final_push_and_rejects_1fps_glitch():

    # Sparse (0.25 fps = 4s/frame) established game: final 2 frames climb 9 -> 10 -> 11 at high conf.
    vals_sparse = [9] * 12 + [10, 11]
    confs_high = [0.95] * 14
    clocks_sparse = [600.0 + 4.0 * i for i in range(14)]
    confirmed = _confirm_monotonic_column(
        vals_sparse, min_agree=3, confs=confs_high, clocks=clocks_sparse, col_kind="kills"
    )
    assert confirmed[-2:] == [10, 11]

    # Single final-frame turret +1 at 4s spacing and high conf is also kept.
    turrets_sparse = [7] * 12 + [8]
    clocks_t = [600.0 + 4.0 * i for i in range(13)]
    confirmed_t = _confirm_monotonic_column(
        turrets_sparse, min_agree=3, confs=[0.95] * 13, clocks=clocks_t, col_kind="turrets"
    )
    assert confirmed_t[-1] == 8

    # At 1 fps (1s/frame), a 2-frame glitch at the end of a clip must STILL be rejected.
    clocks_1fps = [600.0 + 1.0 * i for i in range(14)]
    rejected_1fps = _confirm_monotonic_column(
        vals_sparse, min_agree=3, confs=confs_high, clocks=clocks_1fps, col_kind="kills"
    )
    assert rejected_1fps[-2:] == [None, None]

    # Low-confidence tail jump at sparse fps must STILL be rejected.
    confs_low_tail = [0.95] * 12 + [0.60, 0.60]
    rejected_low = _confirm_monotonic_column(
        vals_sparse, min_agree=3, confs=confs_low_tail, clocks=clocks_sparse, col_kind="kills"
    )
    assert rejected_low[-2:] == [None, None]


def test_t0254_tail_confirm_requires_history_and_rejects_tail_reverts():
    """T-0254 / T-0177 guards: tail confirmation must require n >= 10 frames of history
    and reject any tail sequence that reverts below the proposed jump value."""

    # 1. Short clip (n = 6 < 10) with sparse 4s spacing and single high-conf jump at end -> rejected!
    vals_short = [5, 5, 5, 5, 5, 6]
    clocks_short = [100.0 + 4.0 * i for i in range(6)]
    out_short = _confirm_monotonic_column(
        vals_short, min_agree=3, confs=[0.95] * 6, clocks=clocks_short, col_kind="kills"
    )
    assert out_short[-1] is None

    # 2. Established clip (n = 14 >= 10) where tail climbs 5 -> 7 then REVERTS 7 -> 6 -> 7 must be rejected!
    vals_revert = [5] * 12 + [7, 6]
    clocks_long = [100.0 + 4.0 * i for i in range(14)]
    out_revert = _confirm_monotonic_column(
        vals_revert, min_agree=3, confs=[0.95] * 14, clocks=clocks_long, col_kind="kills"
    )
    assert out_revert[-2] is None




def _counted(*runs):
    """`(count, reads, seconds between reads)` runs in a row as the counter's values and clocks."""
    values, clocks, t = [], [], 0.0
    for value, reads, step in runs:
        for _ in range(reads):
            values.append(value)
            clocks.append(t)
            t += step
    return values, clocks


def test_t0322_a_brief_late_misread_does_not_undo_minutes_of_a_count():
    """The last seconds of a game are sampled densely, so a few seconds of misreads are many reads."""
    values, clocks = _counted((1, 10, 4.0), (2, 100, 4.0), (1, 6, 0.5))
    out = _confirm_monotonic_column(values, clocks=clocks, col_kind="kills")
    assert out == [1] * 10 + [2] * 100 + [None] * 6


@pytest.mark.parametrize(
    "rise,lower",
    [
        ((2, 100, 4.0), (1, 6, 4.0)),  # lower reads that last
        ((2, 10, 4.0), (1, 6, 0.5)),  # a count that stood for less than a minute
        ((2, 5, 20.0), (1, 6, 0.5)),  # a count read less often than what undoes it
    ],
)
def test_t0322_other_late_lower_reads_still_undo_a_count(rise, lower):
    values, clocks = _counted((1, 10, 4.0), rise, lower)
    out = _confirm_monotonic_column(values, clocks=clocks, col_kind="kills")
    assert out == [1] * 10 + [None] * rise[1] + [1] * lower[1]


def test_t0322_a_count_that_comes_back_was_right_all_along():
    """A top bar that shows 11 as 1 now and then must not cost the kills counted before it."""
    values, clocks = _counted((0, 10, 4.0), (5, 30, 4.0), (1, 8, 5.0), (8, 20, 4.0))
    out = _confirm_monotonic_column(values, clocks=clocks, col_kind="kills")
    assert out == [0] * 10 + [5] * 30 + [None] * 8 + [8] * 20


@pytest.mark.parametrize(
    "rise,lower,later",
    [
        ((3, 30, 4.0), (1, 8, 5.0), (3, 8, 4.0)),  # it comes back for no longer than it was away
        ((3, 14, 4.0), (1, 8, 5.0), (3, 20, 4.0)),  # it stood for less than a minute
        ((3, 7, 20.0), (1, 8, 5.0), (3, 20, 4.0)),  # it was read less often than what undoes it
    ],
)
def test_t0322_other_counts_that_come_back_are_still_undone(rise, lower, later):
    values, clocks = _counted((1, 10, 4.0), rise, lower, later)
    out = _confirm_monotonic_column(values, clocks=clocks, col_kind="kills")
    assert out[10 : 10 + rise[1]] == [None] * rise[1]
