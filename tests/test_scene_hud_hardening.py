"""Hardening tests for T-0121 (scene/game boundaries), T-0122 (transactional event rebuild), T-0124 (OCR eviction)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.detectors.spells import SpellEvent, save_spell_events_to_db
from draftvision.events import (
    VodEvent,
    extract_core_events,
    rebuild_derived_events,
    save_events_to_db,
)
from draftvision.ocr.engines import FixedFontDigitMatcher
from draftvision.ocr.hud import HUDFrameReading, HUDReader, save_hud_frames_to_db
from draftvision.ocr.smoother import smooth_hud_series
from draftvision.profiles import load_profile
from draftvision.scene import (
    SceneDecision,
    SceneObservation,
    SceneStateMachine,
    detect_draft_banner_heuristic,
    detect_postgame_ui,
    detect_replay_badge_text,
    detect_scoreboard_overlay,
)
from draftvision.schema import open_db


REPO_ROOT = Path(__file__).resolve().parent.parent
M6_1140 = REPO_ROOT / "outputs" / "calibrate_m6_postgame" / "frame_1140s.png"
M6_300 = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_300s.png"


def _hud(
    vod_s: float,
    clk: float | None,
    *,
    scene: str = "IN_GAME",
    valid: bool = True,
    bk: int | None = None,
    rk: int | None = None,
    kc: float | None = 0.95,
    bg: int | None = None,
    rg: int | None = None,
    gc: float | None = 0.95,
    bt: int | None = None,
    rt: int | None = None,
    tc: float | None = 0.95,
    game_index: int = 0,
) -> HUDFrameReading:
    if not valid:
        return HUDFrameReading(
            frame_idx=int(round(vod_s * 10)),
            vod_time_s=vod_s,
            scene=scene,
            is_valid=False,
            game_index=game_index,
        )
    return HUDFrameReading(
        frame_idx=int(round(vod_s * 10)),
        vod_time_s=vod_s,
        scene=scene,
        is_valid=True,
        game_clock_s=clk,
        clock_confidence=0.95 if clk is not None else None,
        blue_kills=bk,
        red_kills=rk,
        kills_confidence=kc if (bk is not None or rk is not None) else None,
        blue_gold=bg,
        red_gold=rg,
        gold_confidence=gc if (bg is not None or rg is not None) else None,
        blue_turrets=bt,
        red_turrets=rt,
        turrets_confidence=tc if (bt is not None or rt is not None) else None,
        game_index=game_index,
    )


def test_t0121_short_early_replay_never_triggers_game2_and_long_steady_low_clock_does():
    """T-0121: a 2s early-fight replay without badge must NOT start Game 2; sustained >=10s low clock DOES."""
    fsm = SceneStateMachine()
    # Anchor and advance Game 1 to 600s
    for i in range(6):
        dec = fsm.step(SceneObservation(i, 100.0 + i * 0.5, clock_s=600.0 + i * 0.5, clock_confidence=0.95, has_minimap=True))
    assert dec.is_valid and dec.game_index == 0 and fsm.high_water_clock_s >= 602.0

    # 2s early-fight replay (4 frames at clock 40..41.5s) WITHOUT replay badge -> must stay REPLAY in game 0!
    for j in range(4):
        d_rep = fsm.step(SceneObservation(10 + j, 104.0 + j * 0.5, clock_s=40.0 + j * 0.5, clock_confidence=0.95, has_minimap=True))
        assert d_rep.is_valid is False
        assert d_rep.game_index == 0
        assert d_rep.scene == "REPLAY"

    # Real Game 2 starts at clock 10..22s across 13 frames (12s span) -> resets cleanly to game_index=1!
    decisions = [
        fsm.step(SceneObservation(20 + k, 200.0 + k * 1.0, clock_s=10.0 + k * 1.0, clock_confidence=0.95, has_minimap=True))
        for k in range(13)
    ]
    assert any(d.reason == "new_game_clock_reset" and d.game_index == 1 for d in decisions)
    assert decisions[-1].is_valid and decisions[-1].game_index == 1


def test_t0121_single_false_draft_frame_does_not_split_game_and_real_m6_1140_not_draft():
    """T-0121: 1 false DRAFT frame never resets game_index; 3 consecutive DRAFT frames do; M6 1140s is not draft."""
    fsm = SceneStateMachine()
    for i in range(4):
        dec = fsm.step(SceneObservation(i, 10.0 + i, clock_s=300.0 + i, clock_confidence=0.95, has_minimap=True))
    assert dec.is_valid and dec.game_index == 0

    # 1 false DRAFT frame -> does NOT reset high_water or increment game_index!
    d_glitch = fsm.step(SceneObservation(4, 14.0, has_minimap=False, has_draft_ui=True))
    assert d_glitch.scene == "DRAFT" and d_glitch.is_valid is False and d_glitch.game_index == 0
    d_resume = fsm.step(SceneObservation(5, 15.0, clock_s=305.0, clock_confidence=0.95, has_minimap=True))
    assert d_resume.is_valid is True and d_resume.game_index == 0

    # 3 consecutive DRAFT frames -> resets cleanly to game_index=1!
    for j in range(3):
        d_draft = fsm.step(SceneObservation(10 + j, 50.0 + j, has_minimap=False, has_draft_ui=True))
    assert d_draft.game_index == 1 and fsm.high_water_clock_s is None


@pytest.mark.local
def test_t0121_real_m6_1140_not_draft_even_with_masked_minimap():
    """T-0121 local check: real M6 frame_1140s.png never triggers draft heuristic even if minimap is masked."""
    from tests._local import require_local_paths

    require_local_paths(M6_1140, M6_300)
    m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    img1140 = cv2.imread(str(M6_1140), cv2.IMREAD_COLOR)
    img300 = cv2.imread(str(M6_300), cv2.IMREAD_COLOR)
    assert detect_draft_banner_heuristic(img300, m6) is True
    assert detect_draft_banner_heuristic(img1140, m6) is False
    # Even if the minimap ROI is blacked out on a live glitch frame, ult pips prevent false DRAFT!
    masked = img1140.copy()
    h, w = masked.shape[:2]
    x1, y1, x2, y2 = m6.get("spatial", "minimap").to_pixels(w, h)
    masked[y1:y2, x1:x2] = 0
    assert detect_draft_banner_heuristic(masked, m6) is False


def test_t0121_poisoned_4frame_clock_anchor_undone_when_true_clock_advances_and_detectors_work():
    """T-0121: 4-frame bad forward jump is undone when true clock resumes; forward cut & detectors verified."""
    fsm = SceneStateMachine()
    # Anchor at 300..303s
    for i in range(4):
        d = fsm.step(SceneObservation(i, 10.0 + i, clock_s=300.0 + i, clock_confidence=0.95, has_minimap=True))
    assert d.is_valid and d.game_clock_s == 303.0

    # Poisoned OCR jump: 4 frames read 900..903s -> triggers forward_cut_confirmed!
    for j in range(4):
        d_jump = fsm.step(SceneObservation(4 + j, 14.0 + j, clock_s=900.0 + j, clock_confidence=0.95, has_minimap=True))
    assert d_jump.reason == "forward_cut_confirmed" and fsm.high_water_clock_s == 903.0

    # True clock keeps advancing at 308..312s -> bad anchor must be UNDONE without splitting game!
    recovered = None
    for k in range(5):
        recovered = fsm.step(SceneObservation(10 + k, 18.0 + k, clock_s=308.0 + k, clock_confidence=0.95, has_minimap=True))
    assert recovered is not None and recovered.is_valid is True
    assert recovered.game_index == 0
    assert recovered.game_clock_s == 312.0

    # Explicit replay/scoreboard/postgame detector unit coverage (Round 10 mutation audit).
    dummy = np.zeros((100, 200, 3), dtype=np.uint8)
    assert detect_replay_badge_text(dummy, lambda _: ("INSTANT REPLAY", 0.90)) is True
    assert detect_replay_badge_text(dummy, lambda _: ("LIVE", 0.95)) is False
    m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    assert detect_postgame_ui(np.zeros((1080, 1920, 3), dtype=np.uint8), m6, lambda _: ("VICTORY", 0.95)) is True
    assert detect_postgame_ui(np.zeros((1080, 1920, 3), dtype=np.uint8), m6, lambda _: ("GAME 1", 0.95)) is False
    sb = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    x1, y1, x2, y2 = m6.get("hud_cards", "scoreboard_panel").to_pixels(1920, 1080)
    for row_i in range(6):
        ry = y1 + 15 + row_i * 30
        if ry < y2:
            sb[ry : ry + 2, x1:x2] = 220
    assert detect_scoreboard_overlay(sb, m6) is True


def test_t0122_windowed_vs_whole_match_identical_events_and_rerun_removes_wrong_event():
    """T-0122: adjacent windows + rebuild_derived_events give IDENTICAL events to whole match, and bad events vanish."""
    frames = []
    # Build a 44-frame match with 12 kills (6 blue + 6 red, each held >=3 frames) across window boundary t=20s and a gold swing!
    for i in range(44):
        t = float(i)
        bk = min(6, i // 6)
        rk = min(6, max(0, (i - 3) // 6))
        bg = 5000 + i * 400 + (3500 if i >= 25 else 0)
        rg = 5000 + i * 300
        frames.append(_hud(t, t, bk=bk, rk=rk, bg=bg, rg=rg, bt=0, rt=0))

    # Whole-match DB
    conn_whole = open_db(":memory:")
    conn_whole.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'm6_world')")
    save_hud_frames_to_db(conn_whole, "m1", frames)
    evs_whole = rebuild_derived_events(conn_whole, "m1")

    # Adjacent windows DB (0..19 then 20..39)
    conn_win = open_db(":memory:")
    conn_win.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'm6_world')")
    save_hud_frames_to_db(conn_win, "m1", frames[:20])
    rebuild_derived_events(conn_win, "m1")
    save_hud_frames_to_db(conn_win, "m1", frames[20:])
    evs_win = rebuild_derived_events(conn_win, "m1")

    sig_whole = [(e.event_type, e.side, e.game_clock_s, e.dedup_key) for e in evs_whole]
    sig_win = [(e.event_type, e.side, e.game_clock_s, e.dedup_key) for e in evs_win]
    assert sig_win == sig_whole
    assert sum(1 for e in evs_win if e.event_type == "KILL") == 12

    # Rerun with corrected higher-confidence frames removes a previously wrong event!
    conn_fix = open_db(":memory:")
    conn_fix.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m2', 'm6_world')")
    bad_frames = [_hud(float(i), float(i), bk=0 if i < 5 else 2, rk=0, kc=0.70) for i in range(10)]
    save_hud_frames_to_db(conn_fix, "m2", bad_frames)
    evs_bad = rebuild_derived_events(conn_fix, "m2")
    assert sum(1 for e in evs_bad if e.event_type == "KILL") == 2

    # Corrected rerun (higher confidence 0.96, kills actually stayed 0) -> wrong KILLs & FIRST_BLOOD deleted!
    good_frames = [_hud(float(i), float(i), bk=0, rk=0, kc=0.96) for i in range(10)]
    save_hud_frames_to_db(conn_fix, "m2", good_frames)
    evs_good = rebuild_derived_events(conn_fix, "m2")
    assert [e for e in evs_good if e.event_type in ("KILL", "FIRST_BLOOD")] == []
    assert conn_fix.execute("SELECT COUNT(*) FROM vod_events WHERE match_id='m2'").fetchone()[0] == 0
    conn_whole.close()
    conn_win.close()
    conn_fix.close()


def test_t0122_alternating_none_gaps_cutaway_unread_return_atomic_upsert_and_simultaneous_fb():
    """T-0122: alternating None gaps keep kills, cutaway unread return stays uncertain, atomic ON CONFLICT, 0-0->1-1."""
    # 1. Alternating None gaps (5, None, 5, None, 5) must NOT drop kills!
    seq = [
        _hud(0, 0, bk=0, rk=0),
        _hud(1, 1, bk=0, rk=0),
        _hud(2, 2, bk=0, rk=0),
        _hud(3, 3, bk=5, rk=0),
        _hud(4, 4, bk=None, rk=0),
        _hud(5, 5, bk=5, rk=0),
        _hud(6, 6, bk=None, rk=0),
        _hud(7, 7, bk=5, rk=0),
    ]
    sm = smooth_hud_series(seq, window=3, min_agree=3)
    evs = extract_core_events(sm)
    assert sum(1 for e in evs if e.event_type == "KILL" and e.side == "blue") == 5

    # 2. Cutaway where kills counter is UNREAD on first return frame must still mark cutaway kills uncertain (no teamfight!).
    cut_seq = [
        _hud(10, 100, bk=1, rk=1),
        _hud(11, None, scene="REPLAY", valid=False),
        _hud(25, 115, bk=None, rk=None),  # first return frame: counter unread!
        _hud(26, 116, bk=4, rk=1),        # kills finally read +3!
    ]
    cut_evs = extract_core_events(cut_seq)
    cut_kills = [e for e in cut_evs if e.event_type == "KILL"]
    assert len(cut_kills) == 3
    assert all(e.game_clock_s is None and e.payload["uncertain_window"] is True for e in cut_kills)
    assert not any(e.event_type == "TEAMFIGHT_WINDOW" for e in cut_evs)

    # 3. 0-0 -> 1-1 in one sample must NEVER credit Blue with FIRST_BLOOD!
    sim_seq = [_hud(1, 10, bk=0, rk=0), _hud(2, 11, bk=1, rk=1)]
    sim_evs = extract_core_events(sim_seq)
    fb = [e for e in sim_evs if e.event_type == "FIRST_BLOOD"]
    assert len(fb) == 1 and fb[0].side is None and fb[0].payload["ambiguous_simultaneous"] is True

    # 4. Atomic confidence-gated ON CONFLICT: 0.56 read must NEVER overwrite 0.95 read or mix values/confidences!
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m3', 'm6_world')")
    save_hud_frames_to_db(conn, "m3", [_hud(10.0, 100.0, bk=3, rk=4, kc=0.95)])
    save_hud_frames_to_db(conn, "m3", [_hud(10.0, 100.0, bk=9, rk=None, kc=0.56)])
    row = conn.execute(
        "SELECT blue_kills, red_kills, kills_confidence FROM vod_hud_frames WHERE match_id='m3'"
    ).fetchone()
    assert tuple(row) == (3, 4, 0.95)
    conn.close()


def test_t0124_recheck_disagreement_evicts_bad_template_spread_learning_and_padded_7_guard():
    """T-0124: Tier-2 recheck disagreement deletes bad template; still-HUD burst doesn't learn; padded 7 blocks 1."""
    m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    x1, y1, x2, y2 = m6.get("top_bar", "blue_turret").to_pixels(1920, 1080)
    roi_h, roi_w = y2 - y1, x2 - x1

    def _digit_crop(ch: str) -> np.ndarray:
        img = np.full((roi_h, roi_w, 3), 20, dtype=np.uint8)
        cv2.putText(img, ch, (3, max(16, roi_h - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 240, 240), 2, cv2.LINE_AA)
        return img

    crop6 = _digit_crop("6")
    matcher = FixedFontDigitMatcher(min_agree_reads=3)

    # 1. Three reads in 1.5s on the exact same field must NOT promote a template!
    for t in (10.0, 10.5, 11.0):
        matcher.learn("m6_world:counters", crop6, "8", confidence=0.92, field_key="blue_turret", vod_time_s=t)
    assert not matcher.has_template("m6_world:counters", "8")

    # 2. Spread across >= 3.0s DOES promote a template, and Tier-2 recheck disagreement EVICTS it!
    for t in (10.0, 12.0, 14.0):
        matcher.learn("m6_world:counters", crop6, "8", confidence=0.92, field_key="blue_turret", vod_time_s=t)
    assert matcher.has_template("m6_world:counters", "8")

    class _StubRapid:
        def __init__(self, raw_resp, pad_resp=None):
            self.raw_resp = raw_resp
            self.pad_resp = pad_resp or raw_resp

        def read_line(self, crop):
            if crop.shape[0] > 64:
                return self.pad_resp
            return self.raw_resp

    # Build a 1080p frame with crop6 placed at blue_turret ROI
    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    frame[y1:y2, x1:x2] = crop6

    reader = HUDReader(m6, rapid_engine=_StubRapid(("6", 0.94)), digit_matcher=matcher, reverify_interval=1)
    # First read hits Tier-1 ('8'), sets counter=1 -> next read triggers reverify -> Tier-2 reads '6' -> EVICTS '8'!
    assert reader._read_text(frame, "blue_turret", vod_time_s=20.0)[0] == "8"
    txt_recheck, _ = reader._read_text(frame, "blue_turret", vod_time_s=21.0)
    assert txt_recheck == "6"
    assert not matcher.has_template("m6_world:counters", "8")

    # 3. Padded upscale reading '7' at low confidence (0.40) when raw reads '1' (0.95) must return None, NEVER '1'!
    reader_7_low = HUDReader(
        m6,
        rapid_engine=_StubRapid(("1", 0.95), ("7", 0.40)),
        digit_matcher=FixedFontDigitMatcher(),
    )
    txt_low, _ = reader_7_low._read_text(frame, "blue_turret", vod_time_s=30.0)
    assert txt_low is None

    reader_7_hi = HUDReader(
        m6,
        rapid_engine=_StubRapid(("1", 0.95), ("7", 0.72)),
        digit_matcher=FixedFontDigitMatcher(),
    )
    txt_hi, _ = reader_7_hi._read_text(frame, "blue_turret", vod_time_s=31.0)
    assert txt_hi == "7"


def test_t0134_game2_splits_without_5min_or_90s_assumptions_and_stores_run_independent_game_index():
    """T-0134 (W2b/W2c): Game 2 splits cleanly with g1: keys and run-independent vod_hud_frames.game_index."""
    def _live_seq(v0: float, c0: float, n: int, bk_fn, rk_fn):
        out = []
        for i in range(n):
            v = v0 + i * 0.5
            c = float(int(c0 + i * 0.5))
            out.append(_hud(v, c, bk=bk_fn(c), rk=rk_fn(c), bt=0, rt=0, bg=20000, rg=20000, game_index=0))
        return out

    # W2b: Game 1 stops at 4:00 (240s < 300s), Game 2 starts at 0:30 after a VOD gap (separate runs, both game_index=0).
    g1_short = _live_seq(0.0, 90.0, 300, lambda c: sum(c >= t for t in (110, 150, 200)), lambda c: int(c >= 130))
    g2_early = _live_seq(2000.0, 30.0, 300, lambda c: sum(c >= t for t in (45, 60)), lambda c: int(c >= 90))
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('w2b', 'm6_world')")
    save_hud_frames_to_db(conn, "w2b", g1_short)
    rebuild_derived_events(conn, "w2b")
    save_hud_frames_to_db(conn, "w2b", g2_early)
    evs_b = rebuild_derived_events(conn, "w2b")
    keys_b = {e.dedup_key for e in evs_b if e.event_type in ("FIRST_BLOOD", "KILL")}
    assert {"first_blood", "kill:blue:1", "kill:red:1", "g1:first_blood", "g1:kill:blue:1", "g1:kill:blue:2", "g1:kill:red:1"} <= keys_b
    stored_g_b = {
        r[0] for r in conn.execute("SELECT DISTINCT game_index FROM vod_hud_frames WHERE match_id='w2b' AND vod_time_s >= 2000")
    }
    assert stored_g_b == {1}

    # W2c: Game 1 to 5:20, Game 2 starts at 2:00 (120s > 90s) with 0-0 -> kills at 140, 160.
    g1_full = _live_seq(0.0, 90.0, 460, lambda c: sum(c >= t for t in (110, 150, 200)), lambda c: int(c >= 130))
    g2_late = _live_seq(2000.0, 120.0, 200, lambda c: sum(c >= t for t in (140, 160)), lambda _: 0)
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('w2c', 'm6_world')")
    save_hud_frames_to_db(conn, "w2c", g1_full)
    rebuild_derived_events(conn, "w2c")
    save_hud_frames_to_db(conn, "w2c", g2_late)
    evs_c = rebuild_derived_events(conn, "w2c")
    keys_c = {e.dedup_key for e in evs_c if e.event_type in ("FIRST_BLOOD", "KILL")}
    assert {"first_blood", "g1:first_blood", "g1:kill:blue:1", "g1:kill:blue:2"} <= keys_c
    stored_g_c = {
        r[0] for r in conn.execute("SELECT DISTINCT game_index FROM vod_hud_frames WHERE match_id='w2c' AND vod_time_s >= 2000")
    }
    assert stored_g_c == {1}
    conn.close()


def test_t0134_rebuild_preserves_minimap_turrets_smooths_vod_hud_frames_and_rejects_p8_spike():
    """T-0134 (S1, W4, P8): minimap turrets survive rebuild, raw 15 spike is smoothed in DB, 3-frame spike rejected."""
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_s1', 'm6_world')")

    # S1: Pre-existing minimap TURRET_DESTROYED row MUST survive rebuild_derived_events!
    save_events_to_db(
        conn,
        "m_s1",
        [
            VodEvent(
                "TURRET_DESTROYED",
                300.0,
                210.0,
                side="red",
                confidence=0.9,
                dedup_key="turret_destroyed:blue_top_outer",
                payload={"lane": "top"},
            )
        ],
    )
    # W4: One-frame misread 5 -> 15 -> 5 at 0.95 confidence must be smoothed out of vod_hud_frames!
    frames_w4 = (
        [_hud(i * 0.5, float(int(95 + i * 0.5)), bk=5, rk=0, bt=0, rt=0) for i in range(10)]
        + [_hud(5.0, 100.0, bk=15, rk=0, bt=0, rt=0)]
        + [_hud(5.5 + i * 0.5, float(int(100.5 + i * 0.5)), bk=5, rk=0, bt=0, rt=0) for i in range(20)]
    )
    save_hud_frames_to_db(conn, "m_s1", frames_w4)
    evs = rebuild_derived_events(conn, "m_s1")
    assert evs == []
    assert conn.execute(
        "SELECT COUNT(*) FROM vod_events WHERE match_id='m_s1' AND dedup_key='turret_destroyed:blue_top_outer'"
    ).fetchone()[0] == 1
    rows_w4 = [
        tuple(r)
        for r in conn.execute(
            "SELECT vod_time_s, blue_kills FROM vod_hud_frames WHERE match_id='m_s1' AND vod_time_s BETWEEN 4.5 AND 5.5 ORDER BY vod_time_s"
        )
    ]
    assert rows_w4 == [(4.5, 5), (5.0, 5), (5.5, 5)]

    # P8: 3-frame misread (5 -> 8,8,8 -> 5) must emit 0 fake kills and preserve all 4 real kills at 110, 120, 130, 140!
    frames_p8 = (
        [_hud(i * 0.5, float(int(95 + i * 0.5)), bk=5, rk=0, bt=0, rt=0) for i in range(10)]
        + [_hud(5.0 + i * 0.5, float(int(100 + i * 0.5)), bk=8, rk=0, bt=0, rt=0) for i in range(3)]
        + [
            _hud(
                6.5 + i * 0.5,
                float(int(101.5 + i * 0.5)),
                bk=5 + sum(int(101.5 + i * 0.5) >= t for t in (110, 120, 130, 140)),
                rk=0,
                bt=0,
                rt=0,
            )
            for i in range(100)
        ]
    )
    sm_p8 = smooth_hud_series(frames_p8, window=3, min_agree=3)
    kills_p8 = [e for e in extract_core_events(sm_p8) if e.event_type == "KILL"]
    assert [(e.game_clock_s, e.dedup_key) for e in kills_p8] == [
        (110.0, "kill:blue:6"),
        (120.0, "kill:blue:7"),
        (130.0, "kill:blue:8"),
        (140.0, "kill:blue:9"),
    ]
    conn.close()


def test_t0134_midgame_unbadged_replays_15s_20s_never_marked_live_or_start_game2_and_g2_spells_separate():
    """T-0134 (S2 & G3): 8s/15s/20s mid-game replays without badge stay REPLAY in game 0; Game 2 spells keep g1: keys."""
    for sec, clk0 in ((8, 290.0), (15, 290.0), (20, 290.0), (15, 60.0)):
        fsm = SceneStateMachine()
        decisions = []
        # 540 live frames from clock 90..359s (vod 0..269.5s)
        for i in range(540):
            decisions.append(
                fsm.step(SceneObservation(i, i * 0.5, clock_s=float(int(90 + i * 0.5)), clock_confidence=0.95, has_minimap=True))
            )
        # Mid-game replay with visible clock and NO replay badge at vod 270..270+sec
        rep_decisions = []
        for j in range(sec * 2):
            d = fsm.step(
                SceneObservation(
                    540 + j,
                    270.0 + j * 0.5,
                    clock_s=float(int(clk0 + j * 0.5)),
                    clock_confidence=0.95,
                    has_minimap=True,
                )
            )
            rep_decisions.append(d)
            decisions.append(d)
        # Resume live at 360+sec
        for k in range(40):
            decisions.append(
                fsm.step(
                    SceneObservation(
                        1000 + k,
                        270.0 + sec + k * 0.5,
                        clock_s=float(int(360 + sec + k * 0.5)),
                        clock_confidence=0.95,
                        has_minimap=True,
                    )
                )
            )
        assert sum(d.is_valid for d in rep_decisions) == 0, f"Replay ({sec}s @ {clk0}s) leaked live frames!"
        assert {d.game_index for d in decisions} == {0}, f"Replay ({sec}s @ {clk0}s) falsely split game!"

    # G3: Same player + spell + clock in Game 1 vs Game 2 must both persist in vod_spell_events!
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_g2s', 'm6_world')")
    e_g1 = SpellEvent(
        side="blue", slot=0, hud_slot=0, hero="Chou", spell_name="Flicker", event_type="SPELL_USED",
        vod_time_s=100.0, game_clock_s=60.0, t_cast_s=60.0, t_cast_min_s=59.0, t_cast_max_s=61.0,
        observed_cd_s=119.0, estimated_ready_s=179.0, cooldown_source="observed_edge", confidence=0.90, game_index=0,
    )
    e_g2 = SpellEvent(
        side="blue", slot=0, hud_slot=0, hero="Chou", spell_name="Flicker", event_type="SPELL_USED",
        vod_time_s=2100.0, game_clock_s=60.0, t_cast_s=60.0, t_cast_min_s=59.0, t_cast_max_s=61.0,
        observed_cd_s=119.0, estimated_ready_s=179.0, cooldown_source="observed_edge", confidence=0.90, game_index=1,
    )
    assert e_g2.resolved_dedup_key().startswith("g1:")
    save_spell_events_to_db(conn, "m_g2s", [e_g1, e_g2])
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events WHERE match_id='m_g2s'").fetchone()[0] == 2
    conn.close()
