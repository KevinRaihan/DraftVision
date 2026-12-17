from draftvision.ocr.engines import parse_game_clock, parse_gold_value
from draftvision.scene import SceneObservation, SceneStateMachine


def test_clock_and_gold_parsers():
    assert parse_game_clock("06:12") == 372.0
    assert parse_game_clock("06 : 12") == 372.0
    assert parse_game_clock("14.12") == 852.0
    assert parse_game_clock("99:99") is None
    assert parse_game_clock("not a clock") is None

    assert parse_gold_value("16.3K") == 16300
    assert parse_gold_value("44k") == 44000
    assert parse_gold_value("12,450") == 12450
    assert parse_gold_value("abc") is None


def test_scene_state_machine_replay_clock_guard_spike_and_pause():
    fsm = SceneStateMachine(backward_jump_s=5.0, pause_hold_s=6.0, anchor_confirm_frames=3)

    # 1. Draft screen
    d0 = fsm.step(SceneObservation(0, 10.0, has_draft_ui=True))
    assert d0.scene == "DRAFT" and d0.is_valid is False

    # 2. Bad first clock (7:00 = 420s) must NOT poison anchor; 3 real agreeing frames anchor cleanly.
    d_bad = fsm.step(SceneObservation(1, 99.0, clock_s=420.0, clock_confidence=0.95, has_minimap=True))
    assert d_bad.is_valid is False and d_bad.high_water_clock_s is None

    fsm.step(SceneObservation(2, 100.0, clock_s=300.0, clock_confidence=0.95, has_minimap=True))
    fsm.step(SceneObservation(3, 101.0, clock_s=301.0, clock_confidence=0.95, has_minimap=True))
    d_anc = fsm.step(SceneObservation(4, 102.0, clock_s=302.0, clock_confidence=0.95, has_minimap=True))
    assert d_anc.scene == "IN_GAME" and d_anc.is_valid is True and d_anc.high_water_clock_s == 302.0

    # 3. Single-frame +80s forward spike bounded by elapsed VOD time (0.5s) is rejected cleanly.
    d_spike = fsm.step(SceneObservation(5, 102.5, clock_s=382.0, clock_confidence=0.95, has_minimap=True))
    assert d_spike.is_valid is False and d_spike.high_water_clock_s == 302.0

    # 4. Small rewind (< 5s, e.g. 300s < 302s) is NEVER valid.
    d_small_back = fsm.step(SceneObservation(6, 103.0, clock_s=300.0, clock_confidence=0.95, has_minimap=True))
    assert d_small_back.is_valid is False and d_small_back.high_water_clock_s == 302.0

    # 5. Sudden backward jump (> 5s) triggers REPLAY and freezes high_water_clock_s.
    d_rep1 = fsm.step(SceneObservation(7, 105.0, clock_s=285.0, clock_confidence=0.95, has_minimap=True))
    assert d_rep1.scene == "REPLAY" and d_rep1.is_valid is False and d_rep1.high_water_clock_s == 302.0

    # 6. Replay 1s below high_water (301s < 302s) STILL stays invalid (no replay_resume_tolerance leak!).
    d_rep2 = fsm.step(SceneObservation(8, 108.0, clock_s=301.0, clock_confidence=0.95, has_minimap=True))
    assert d_rep2.scene == "REPLAY" and d_rep2.is_valid is False

    # 7. Live clock resumes >= high_water_clock_s (310 >= 302, within elapsed VOD bound) -> IN_GAME valid again.
    d_live = fsm.step(SceneObservation(9, 110.0, clock_s=310.0, clock_confidence=0.95, has_minimap=True))
    assert d_live.scene == "IN_GAME" and d_live.is_valid is True and d_live.high_water_clock_s == 310.0

    # 8. Scoreboard overlay stays valid.
    d_sb = fsm.step(SceneObservation(10, 111.0, clock_s=311.0, clock_confidence=0.95, has_minimap=True, has_scoreboard=True))
    assert d_sb.scene == "SCOREBOARD" and d_sb.is_valid is True

    # 9. Frozen clock for >= 6s transitions to PAUSE with NULL clock and pause_started_vod_s recorded.
    fsm.step(SceneObservation(11, 112.0, clock_s=311.0, clock_confidence=0.95, has_minimap=True))
    d_pause = fsm.step(SceneObservation(12, 118.0, clock_s=311.0, clock_confidence=0.95, has_minimap=True))
    assert d_pause.scene == "PAUSE" and d_pause.is_valid is False and d_pause.game_clock_s is None
    assert d_pause.pause_started_vod_s == 111.0

    # 10. Post-game stats screen resets guard so Game 2 starts fresh!
    for idx_pg in range(3):
        d_pg = fsm.step(SceneObservation(13 + idx_pg, 150.0 + idx_pg, has_postgame_ui=True))
    assert d_pg.scene == "POST_GAME" and d_pg.is_valid is False and d_pg.high_water_clock_s is None
    assert d_pg.game_index == 1

    # Game 2 clock at 00:30 anchors cleanly without being stuck in REPLAY!
    fsm.step(SceneObservation(14, 200.0, clock_s=30.0, clock_confidence=0.95, has_minimap=True))
    fsm.step(SceneObservation(15, 201.0, clock_s=31.0, clock_confidence=0.95, has_minimap=True))
    d_g2 = fsm.step(SceneObservation(16, 202.0, clock_s=32.0, clock_confidence=0.95, has_minimap=True))
    assert d_g2.scene == "IN_GAME" and d_g2.is_valid is True and d_g2.game_index == 1 and d_g2.high_water_clock_s == 32.0


def test_t0177_draft_banner_heuristic_handles_busy_one_side_with_grayscale_bans():
    """T-0177: bottom-dock draft screen with busy hero splashes dipping one side's edge score below 1.15
    is still detected via the opposite 5-card dock + grayscale ban strips, while colorful non-draft frames fail."""
    from pathlib import Path
    import cv2
    import numpy as np
    from draftvision.profiles import load_profile
    from draftvision.scene import detect_draft_banner_heuristic

    prof = load_profile(Path(__file__).resolve().parent.parent / "profiles" / "m6_world.yaml")
    frame = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    bp = prof.get("draft", "blue_picks").to_pixels(1920, 1080)
    rp = prof.get("draft", "red_picks").to_pixels(1920, 1080)

    # Blue panel: crisp 5-card vertical dividers (high edge score > 1.5).
    left = frame[bp[1]:bp[3], bp[0]:bp[2]]
    left[: int(left.shape[0] * 0.78), :] = (120, 110, 100)
    for k in range(1, 5):
        cx = int(round(left.shape[1] * k / 5.0))
        cv2.line(left, (cx, 0), (cx, int(left.shape[0] * 0.78)), (250, 250, 250), 3)

    # Red panel: busy uniform alternating vertical stripes (edge ratio ~ 1.0 < 1.15, >= 0.75).
    right = frame[rp[1]:rp[3], rp[0]:rp[2]]
    top_r = right[: int(right.shape[0] * 0.78), :]
    for x in range(0, top_r.shape[1], 4):
        top_r[:, x : x + 2] = (200, 160, 120)

    # Grayscale ban strips -> detected as DRAFT.
    for bk in ("blue_bans", "red_bans"):
        x1, y1, x2, y2 = prof.get("draft", bk).to_pixels(1920, 1080)
        frame[y1:y2, x1:x2] = (140, 140, 140)
    assert detect_draft_banner_heuristic(frame, prof) is True

    # Opposite case: saturated colorful ban strip region (intermission/lineup) -> NOT detected as DRAFT.
    for bk in ("blue_bans", "red_bans"):
        x1, y1, x2, y2 = prof.get("draft", bk).to_pixels(1920, 1080)
        frame[y1:y2, x1:x2] = (20, 200, 240)
    assert detect_draft_banner_heuristic(frame, prof) is False


def test_t0254_bottom_dock_draft_detect_requires_strong_side_edge_ratio():
    """T-0254 / T-0177 guard: grayscale ban strip + dark footer alone must NOT trigger DRAFT when
    neither side has strong 5-card divider edges (max(le, re) < 1.30)."""
    from pathlib import Path
    import numpy as np
    from draftvision.profiles import load_profile
    from draftvision.scene import detect_draft_banner_heuristic

    prof = load_profile(Path(__file__).resolve().parent.parent / "profiles" / "m6_world.yaml")
    frame = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    for key in ("blue_picks", "red_picks"):
        x1, y1, x2, y2 = prof.get("draft", key).to_pixels(1920, 1080)
        panel = frame[y1:y2, x1:x2]
        top = panel[: int(panel.shape[0] * 0.78), :]
        # Uniform repeating vertical stripes on BOTH sides: edge ratio ~ 1.0 (min >= 0.75, max < 1.30).
        for x in range(0, top.shape[1], 4):
            top[:, x : x + 2] = (190, 150, 110)
    for bk in ("blue_bans", "red_bans"):
        x1, y1, x2, y2 = prof.get("draft", bk).to_pixels(1920, 1080)
        frame[y1:y2, x1:x2] = (140, 140, 140)
    assert detect_draft_banner_heuristic(frame, prof) is False


def test_t0274_minimap_terrain_hue_upper_lower_and_saturation_bounds():
    """T-0274 / T-0253 guards: detect_minimap_present enforces terrain hue [55..103] and saturation >= 25
    even when edges and red/blue base corners are present."""
    from pathlib import Path
    import cv2
    import numpy as np
    from draftvision.profiles import load_profile
    from draftvision.scene import detect_minimap_present

    prof = load_profile(Path(__file__).resolve().parent.parent / "profiles" / "m6_world.yaml")
    x1, y1, x2, y2 = prof.get("spatial", "minimap").to_pixels(1920, 1080)
    mh, mw = y2 - y1, x2 - x1

    def _frame_with_minimap_hsv(h_val: int, s_val: int, v_val: int) -> np.ndarray:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        hsv = np.zeros((mh, mw, 3), dtype=np.uint8)
        hsv[:, :, 0] = h_val
        hsv[:, :, 1] = s_val
        hsv[:, :, 2] = v_val
        # Alternating grid bands to guarantee Canny edge_frac >> 0.04 while keeping HSV inside target hue/sat.
        hsv[::6, :, 2] = max(30, v_val - 45)
        hsv[:, ::6, 2] = min(175, v_val + 45)
        # Top-right red base marker (tr_red >= 0.015) and bottom-left blue base marker (bl_blue >= 0.02).
        hsv[: int(mh * 0.25), int(mw * 0.75) :] = (2, 220, 220)
        hsv[int(mh * 0.75) :, : int(mw * 0.25)] = (110, 220, 220)
        frame[y1:y2, x1:x2] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return frame

    # Valid green-teal terrain (H=78 in [55..103], S=110 >= 25) -> True.
    assert detect_minimap_present(_frame_with_minimap_hsv(78, 110, 110), prof) is True
    # Studio blue/indigo LED wall (H=118 > 103) -> False (catches upper-hue widening).
    assert detect_minimap_present(_frame_with_minimap_hsv(118, 160, 110), prof) is False
    # Desaturated neutral grey (H=78, S=8 < 25) -> False (catches saturation-floor drop).
    assert detect_minimap_present(_frame_with_minimap_hsv(78, 8, 110), prof) is False
    # Warm amber/orange lighting (H=25 < 55) -> False (catches lower-hue widening).
    assert detect_minimap_present(_frame_with_minimap_hsv(25, 150, 110), prof) is False



