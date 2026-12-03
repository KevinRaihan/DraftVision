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
