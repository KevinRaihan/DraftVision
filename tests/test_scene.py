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
    fsm = SceneStateMachine(backward_jump_s=5.0, pause_hold_s=6.0)

    # 1. Draft screen
    d0 = fsm.step(SceneObservation(0, 10.0, has_draft_ui=True))
    assert d0.scene == "DRAFT" and d0.is_valid is False

    # 2. Live gameplay advancing monotonically
    d1 = fsm.step(SceneObservation(1, 100.0, clock_s=300.0, clock_confidence=0.95, has_minimap=True))
    assert d1.scene == "IN_GAME" and d1.is_valid is True and d1.high_water_clock_s == 300.0

    d2 = fsm.step(SceneObservation(2, 110.0, clock_s=310.0, clock_confidence=0.95, has_minimap=True))
    assert d2.scene == "IN_GAME" and d2.is_valid is True and d2.high_water_clock_s == 310.0

    # 3. Single-frame absurd forward OCR spike must be rejected without poisoning high_water_clock_s
    d_spike = fsm.step(SceneObservation(3, 110.5, clock_s=910.0, clock_confidence=0.95, has_minimap=True))
    assert d_spike.is_valid is False and d_spike.high_water_clock_s == 310.0

    # 4. Sudden backward jump (> 5s) triggers REPLAY and freezes high_water_clock_s
    d_rep1 = fsm.step(SceneObservation(4, 115.0, clock_s=285.0, clock_confidence=0.95, has_minimap=True))
    assert d_rep1.scene == "REPLAY" and d_rep1.is_valid is False and d_rep1.high_water_clock_s == 310.0

    # 5. Replay continues while clock is still below high_water_clock_s
    d_rep2 = fsm.step(SceneObservation(5, 120.0, clock_s=290.0, clock_confidence=0.95, has_minimap=True))
    assert d_rep2.scene == "REPLAY" and d_rep2.is_valid is False

    # 6. Live clock resumes >= high_water_clock_s -> IN_GAME valid again
    d_live = fsm.step(SceneObservation(6, 125.0, clock_s=325.0, clock_confidence=0.95, has_minimap=True))
    assert d_live.scene == "IN_GAME" and d_live.is_valid is True and d_live.high_water_clock_s == 325.0

    # 7. Scoreboard overlay stays valid
    d_sb = fsm.step(SceneObservation(7, 126.0, clock_s=326.0, clock_confidence=0.95, has_minimap=True, has_scoreboard=True))
    assert d_sb.scene == "SCOREBOARD" and d_sb.is_valid is True

    # 8. Frozen clock for >= 6s transitions to PAUSE
    fsm.step(SceneObservation(8, 127.0, clock_s=326.0, clock_confidence=0.95, has_minimap=True))
    d_pause = fsm.step(SceneObservation(9, 133.0, clock_s=326.0, clock_confidence=0.95, has_minimap=True))
    assert d_pause.scene == "PAUSE" and d_pause.is_valid is False

    # 9. Post-game stats screen
    d_pg = fsm.step(SceneObservation(10, 150.0, has_postgame_ui=True))
    assert d_pg.scene == "POST_GAME" and d_pg.is_valid is False
