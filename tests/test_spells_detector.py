"""Behavior tests for battle spell and ultimate cooldown tracking (T-0091)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.catalog.spells import BATTLE_SPELLS
from draftvision.detectors.spells import (
    MatchSpellTracker,
    PlayerSpellTracker,
    SpellEvent,
    SpellSlotReading,
    SpellTemplateMatcher,
    detect_ult_ready,
    extract_slot_boxes,
    get_player_strip_boxes,
    is_countdown_consistent_with_radial,
    measure_spell_cooldown_signals,
    parse_countdown_text,
    save_spell_events_to_db,
)
from draftvision.profiles import LayoutProfile, ROI, load_profile
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
SPELLS_DIR = REPO_ROOT / "data" / "assets" / "spells"
M6_FRAME = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_720s.png"
MPL_FRAME = REPO_ROOT / "outputs" / "calibrate_mpl_s16" / "frame_2700s.png"


def _reading(
    *,
    side: str = "blue",
    slot: int = 0,
    spell_name: str | None = "Flicker",
    spell_conf: float = 0.85,
    on_cd: bool | None = False,
    step_ratio: float = 1.02,
    v_mean: float = 120.0,
    rem_cd: int | None = None,
    ocr_conf: float = 0.90,
    ult_ready: bool | None = True,
    ult_green: float = 0.55,
    occluded: bool = False,
) -> SpellSlotReading:
    return SpellSlotReading(
        side=side,
        slot=slot,
        spell_name=spell_name,
        spell_variant=None,
        spell_confidence=spell_conf,
        is_on_cooldown=on_cd,
        step_ratio=step_ratio,
        v_mean=v_mean,
        remaining_cd_s=rem_cd,
        ocr_confidence=ocr_conf,
        ult_ready=ult_ready,
        ult_green_ratio=ult_green,
        occluded=occluded,
    )


def test_strip_boxes_align_with_1080p_profiles_and_fallback() -> None:
    m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    boxes = get_player_strip_boxes(m6, 1920, 1080)
    assert len(boxes["blue_ult_pips"]) == 5
    assert len(boxes["red_spell_icons"]) == 5

    # First and last blue spell icons must be 38x38 centered near (99, 415) and (99, 772).
    x1, y1, x2, y2 = boxes["blue_spell_icons"][0]
    assert (x2 - x1, y2 - y1) == (38, 38)
    assert abs((x1 + x2) / 2 - 99.0) <= 1.5
    assert abs((y1 + y2) / 2 - 415.0) <= 1.5

    # Minimal profile without hud_cards strip keys still falls back cleanly.
    minimal = LayoutProfile(
        name="minimal",
        description="test",
        reference_resolution=(1920, 1080),
        groups={"top_bar": {"game_clock": ROI(0.48, 0.01, 0.04, 0.03)}},
    )
    fb = get_player_strip_boxes(minimal, 1920, 1080)
    assert len(fb["blue_ult_pips"]) == 5
    assert fb["blue_spell_icons"] == boxes["blue_spell_icons"]


def test_detect_ult_ready_distinguishes_neon_green_from_dark_and_other_hues() -> None:
    green_hsv = np.full((12, 12, 3), (60, 220, 220), dtype=np.uint8)
    green_bgr = cv2.cvtColor(green_hsv, cv2.COLOR_HSV2BGR)
    ready, ratio = detect_ult_ready(green_bgr)
    assert ready is True
    assert ratio >= 0.99

    dark_bgr = np.full((12, 12, 3), 18, dtype=np.uint8)
    ready_dark, ratio_dark = detect_ult_ready(dark_bgr)
    assert ready_dark is False
    assert ratio_dark == 0.0

    # Bright gold/yellow must not trigger green ult pip.
    gold_hsv = np.full((12, 12, 3), (25, 220, 220), dtype=np.uint8)
    ready_gold, _ = detect_ult_ready(cv2.cvtColor(gold_hsv, cv2.COLOR_HSV2BGR))
    assert ready_gold is False


def test_measure_spell_cooldown_signals_radial_seam_and_early_dim_fallback() -> None:
    uniform = np.full((38, 38, 3), (120, 160, 180), dtype=np.uint8)
    on_cd, ratio, v_mean = measure_spell_cooldown_signals(uniform)
    assert on_cd is False
    assert ratio == pytest.approx(1.0, abs=0.05)
    assert v_mean == pytest.approx(180.0, abs=1.0)

    # Simulate MLBB 12-o'clock sweep seam: dark left of x=19, bright right of x=19.
    swept = uniform.copy()
    swept[2:18, 2:19] = (40, 55, 65)
    on_cd_sw, ratio_sw, _ = measure_spell_cooldown_signals(swept)
    assert on_cd_sw is True
    assert ratio_sw > 2.0

    # Simulate 0.2s after cast (entire circle dimmed before bright elapsed arc widens).
    early_dim = np.full((38, 38, 3), (55, 75, 85), dtype=np.uint8)
    on_cd_no_base, _, _ = measure_spell_cooldown_signals(early_dim)
    assert on_cd_no_base is False
    on_cd_with_base, _, _ = measure_spell_cooldown_signals(early_dim, ready_v_baseline=180.0)
    assert on_cd_with_base is True


def test_parse_countdown_text_bounds_and_noise_rejection() -> None:
    assert parse_countdown_text("7") == 7
    assert parse_countdown_text("53") == 53
    assert parse_countdown_text("120") == 120
    assert parse_countdown_text("l5") == 15
    assert parse_countdown_text("O9") == 9
    assert parse_countdown_text("0") is None
    assert parse_countdown_text("121") is None
    assert parse_countdown_text("497") is None
    assert parse_countdown_text("M") is None
    assert parse_countdown_text("Gri") is None
    assert parse_countdown_text("36", max_cd_s=35) is None


def test_live_observed_edge_cast_and_ready_recovery() -> None:
    tracker = PlayerSpellTracker("blue", 0, hero="Fanny", spell_name="Flicker")
    events: list[SpellEvent] = []

    # 3 READY frames arm the tracker.
    for i, t in enumerate((100.0, 100.5, 101.0)):
        events.extend(tracker.update(_reading(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    assert events == []

    # Single 1-frame glitch does not emit a cast.
    events.extend(
        tracker.update(_reading(on_cd=True, step_ratio=2.4, rem_cd=119), scene="IN_GAME", vod_time_s=101.5, game_clock_s=101.5)
    )
    events.extend(
        tracker.update(_reading(on_cd=False), scene="IN_GAME", vod_time_s=102.0, game_clock_s=102.0)
    )
    assert events == []

    # Real cast at t=110.0: frame 1 OCR misses (None), frame 2 OCR reads 119 at t=110.5.
    # One countdown reading stores the cast with no ready time (ADR-0007).
    events.extend(
        tracker.update(_reading(on_cd=True, step_ratio=2.1, rem_cd=None), scene="IN_GAME", vod_time_s=210.0, game_clock_s=110.0)
    )
    assert events == []
    events.extend(
        tracker.update(_reading(on_cd=True, step_ratio=2.4, rem_cd=119, ocr_conf=0.92), scene="IN_GAME", vod_time_s=210.5, game_clock_s=110.5)
    )
    assert len(events) == 1
    cast = events[0]
    assert cast.event_type == "SPELL_USED"
    assert cast.spell_name == "Flicker"
    assert cast.cooldown_source == "observed_edge"
    assert cast.t_cast_s == 110.0
    assert cast.t_cast_min_s == 102.0
    assert cast.t_cast_max_s == 111.0
    assert cast.observed_cd_s is None
    assert cast.estimated_ready_s is None

    # A second agreeing reading fills the same cast in place instead of adding a row.
    events.extend(
        tracker.update(_reading(on_cd=True, step_ratio=2.4, rem_cd=118), scene="IN_GAME", vod_time_s=211.0, game_clock_s=111.0)
    )
    assert len(events) == 1
    assert cast.observed_cd_s == 119.25
    assert cast.estimated_ready_s == 229.25

    # Returns to READY at t=230.0 (2-frame debounce).
    evs_r1 = tracker.update(_reading(on_cd=False), scene="IN_GAME", vod_time_s=330.0, game_clock_s=230.0)
    assert evs_r1 == []
    evs_r2 = tracker.update(_reading(on_cd=False), scene="IN_GAME", vod_time_s=330.5, game_clock_s=230.5)
    assert len(evs_r2) == 1
    assert evs_r2[0].event_type == "SPELL_READY"
    assert evs_r2[0].game_clock_s == 230.0
    assert evs_r2[0].t_cast_s is None


def test_mid_countdown_after_replay_uses_slope_gate_and_adr0007_brackets() -> None:
    # Execute mid-countdown after REPLAY: unknown PYT + unknown kill reset.
    tracker = PlayerSpellTracker("red", 2, hero="Chou", spell_name="Execute", has_pyt=None, pyt_mode="scaling")

    # Arm READY, then enter REPLAY (must freeze and clear READY state!).
    tracker.update(_reading(on_cd=False, spell_name="Execute"), scene="IN_GAME", vod_time_s=10.0, game_clock_s=300.0)
    tracker.update(_reading(on_cd=False, spell_name="Execute"), scene="IN_GAME", vod_time_s=10.5, game_clock_s=300.5)
    tracker.update(_reading(on_cd=True, spell_name="Execute", rem_cd=50), scene="REPLAY", vod_time_s=15.0, game_clock_s=None)
    assert tracker.spell_state == "OCCLUDED"

    # Resume IN_GAME mid-countdown: must NOT emit observed_edge! Must confirm dr/dt ~ -1 over 3 ticks.
    evs: list[SpellEvent] = []
    for vod_t, clk, rem in ((30.0, 350.0, 40), (31.0, 351.0, 39), (32.0, 352.0, 38)):
        evs.extend(
            tracker.update(
                _reading(on_cd=True, step_ratio=2.5, spell_name="Execute", rem_cd=rem),
                scene="IN_GAME",
                vod_time_s=vod_t,
                game_clock_s=clk,
            )
        )
    assert len(evs) == 1
    e = evs[0]
    assert e.event_type == "SPELL_USED"
    assert e.t_cast_s is None
    assert e.cooldown_source == "back_projected_pyt_range"
    # ready = 352 + 38 = 390; Execute max CD = 90s -> min cast 300 - 1 = 299; min CD = 43.2s -> max cast 346.8 + 1 = 347.8.
    assert e.estimated_ready_s == 390.0
    assert e.t_cast_min_s == 299.0
    assert e.t_cast_max_s == 347.8


def test_mid_countdown_rejects_flat_noise_and_impossible_cast() -> None:
    # Flat OCR noise (50, 50, 50) fails dr/dt = -1 slope check.
    t_noise = PlayerSpellTracker("blue", 1, spell_name="Flicker")
    evs = []
    for clk in (200.0, 201.0, 202.0, 203.0):
        evs.extend(
            t_noise.update(_reading(on_cd=True, step_ratio=2.2, rem_cd=50), scene="IN_GAME", vod_time_s=clk, game_clock_s=clk)
        )
    assert evs == []

    # Impossible cast: Flicker remaining=118 at t=2s -> ready=120; even 20% PYT (96s) is ok (120-96=24),
    # so test t=2s with remaining=30 on Flicker (ready=32 < min CD 96 -> impossible_cast=True!).
    t_imp = PlayerSpellTracker("blue", 1, spell_name="Flicker", has_pyt=None)
    evs_imp = []
    for clk, rem in ((2.0, 30), (3.0, 29), (4.0, 28)):
        evs_imp.extend(
            t_imp.update(_reading(on_cd=True, step_ratio=2.2, rem_cd=rem), scene="IN_GAME", vod_time_s=clk, game_clock_s=clk)
        )
    assert evs_imp == []


def test_ult_pip_debounce_and_sqlite_v020_persistence() -> None:
    tracker = PlayerSpellTracker("red", 4, hero="Tigreal", spell_name="Flicker")
    # Arm ult READY (2 frames)
    tracker.update(_reading(ult_ready=True), scene="IN_GAME", vod_time_s=1.0, game_clock_s=400.0)
    tracker.update(_reading(ult_ready=True), scene="IN_GAME", vod_time_s=1.5, game_clock_s=400.5)
    # 1-frame blink must not fire
    assert tracker.update(_reading(ult_ready=False, ult_green=0.02), scene="IN_GAME", vod_time_s=2.0, game_clock_s=401.0) == []
    assert tracker.update(_reading(ult_ready=True), scene="IN_GAME", vod_time_s=2.5, game_clock_s=401.5) == []
    # 2 consecutive off frames emit ULT_USED at first off frame (405.0)
    assert tracker.update(_reading(ult_ready=False, ult_green=0.0), scene="IN_GAME", vod_time_s=6.0, game_clock_s=405.0) == []
    evs = tracker.update(_reading(ult_ready=False, ult_green=0.0), scene="IN_GAME", vod_time_s=6.5, game_clock_s=405.5)
    assert len(evs) == 1
    ult = evs[0]
    assert ult.event_type == "ULT_USED"
    assert ult.spell_name is None
    assert ult.cooldown_source == "ult_pip"
    assert ult.t_cast_s == 405.0

    # Verify v0.2.0 SQLite CHECK constraints accept SPELL_USED, SPELL_READY, and ULT_USED cleanly.
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, source_url, profile_name) VALUES ('m1', 'x', 'm6_world')")
    sample_events = [
        ult,
        SpellEvent(
            side="red",
            slot=4,
            hero="Tigreal",
            spell_name="Flicker",
            event_type="SPELL_USED",
            vod_time_s=6.0,
            game_clock_s=405.0,
            t_cast_s=405.0,
            t_cast_min_s=405.0,
            t_cast_max_s=405.0,
            observed_cd_s=120.0,
            estimated_ready_s=525.0,
            cooldown_source="observed_edge",
            confidence=0.95,
        ),
        SpellEvent(
            side="red",
            slot=4,
            hero="Tigreal",
            spell_name="Flicker",
            event_type="SPELL_READY",
            vod_time_s=126.0,
            game_clock_s=525.0,
            t_cast_s=None,
            t_cast_min_s=None,
            t_cast_max_s=None,
            observed_cd_s=0.0,
            estimated_ready_s=525.0,
            cooldown_source=None,
            confidence=0.90,
        ),
    ]
    n = save_spell_events_to_db(conn, "m1", sample_events)
    assert n == 3
    # Second save with identical events deduplicates cleanly via dedup_key.
    assert save_spell_events_to_db(conn, "m1", sample_events) == 0
    rows = conn.execute("SELECT event_type, spell_name, cooldown_source FROM vod_spell_events ORDER BY spell_event_id").fetchall()
    assert [(r["event_type"], r["spell_name"], r["cooldown_source"]) for r in rows] == [
        ("ULT_USED", None, "ult_pip"),
        ("SPELL_USED", "Flicker", "observed_edge"),
        ("SPELL_READY", "Flicker", None),
    ]
    conn.close()


@pytest.mark.skipif(not SPELLS_DIR.exists(), reason="Synced battle spell icons not present")
def test_spell_template_matcher_all_12_canonical_icons() -> None:
    matcher = SpellTemplateMatcher(SPELLS_DIR)
    assert matcher.template_count == 17  # 12 canonical + 5 Retribution variants
    for spec in BATTLE_SPELLS:
        img = cv2.imread(str(SPELLS_DIR / f"{spec.skill_id}.png"), cv2.IMREAD_COLOR)
        assert img is not None
        down = cv2.resize(img, (38, 38), interpolation=cv2.INTER_AREA)
        res = matcher.match(down, on_cooldown=False)
        assert res.spell_name == spec.name
        assert res.confidence >= 0.98


@pytest.mark.skipif(
    not (SPELLS_DIR.exists() and M6_FRAME.exists() and MPL_FRAME.exists()),
    reason="Live calibration frames or spell assets not present",
)
def test_live_m6_and_mpl_s16_frames_exact_ult_cooldown_and_spell_identity() -> None:
    matcher = SpellTemplateMatcher(SPELLS_DIR)

    expectations = [
        (
            M6_FRAME,
            load_profile(REPO_ROOT / "profiles" / "m6_world.yaml"),
            {
                ("blue", 0): ("Flicker", False, True),
                ("blue", 1): ("Revitalize", True, True),
                ("blue", 2): ("Flicker", True, True),
                ("blue", 3): ("Retribution", False, True),
                ("blue", 4): ("Flicker", False, True),
                ("red", 0): ("Sprint", True, False),
                ("red", 1): ("Flicker", True, True),
                ("red", 2): ("Flicker", True, True),
                ("red", 3): ("Retribution", True, False),
                ("red", 4): ("Flicker", True, True),
            },
        ),
        (
            MPL_FRAME,
            load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml"),
            {
                ("blue", 0): ("Vengeance", True, False),
                ("blue", 1): ("Flicker", True, False),
                ("blue", 2): ("Inspire", True, False),
                ("blue", 3): ("Retribution", False, True),
                ("blue", 4): ("Flicker", True, False),
                ("red", 0): ("Flicker", True, False),
                ("red", 1): ("Inspire", True, False),
                ("red", 2): ("Retribution", False, True),
                ("red", 3): ("Sprint", False, True),
                ("red", 4): ("Flicker", True, True),
            },
        ),
    ]

    for frame_path, profile, expected in expectations:
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        assert frame is not None
        tracker = MatchSpellTracker(profile, matcher=matcher)
        readings = tracker.read_frame_slots(frame)
        assert len(readings) == 10
        for r in readings:
            exp_spell, exp_on_cd, exp_ult = expected[(r.side, r.slot)]
            assert r.is_on_cooldown is exp_on_cd, f"{frame_path.name} {r.side}[{r.slot}] cd={r.is_on_cooldown} ratio={r.step_ratio}"
            assert r.ult_ready is exp_ult, f"{frame_path.name} {r.side}[{r.slot}] ult={r.ult_ready} green={r.ult_green_ratio}"
            assert r.spell_name == exp_spell, f"{frame_path.name} {r.side}[{r.slot}] spell={r.spell_name} conf={r.spell_confidence}"

    # Verify polar radial sweep cross-check rejects the real 15s -> "75" Flicker OCR confusion.
    assert is_countdown_consistent_with_radial(15, "Flicker", 0.125) is True
    assert is_countdown_consistent_with_radial(75, "Flicker", 0.125) is False
    assert is_countdown_consistent_with_radial(53, "Flicker", 0.4167) is True
    assert is_countdown_consistent_with_radial(1, "Inspire", 0.0) is True


@pytest.mark.skipif(
    not (SPELLS_DIR.exists() and M6_FRAME.exists()),
    reason="Live calibration frame or spell assets not present",
)
def test_t0118_real_m6_720_countdown_digits_arbitrated_by_radial() -> None:
    from draftvision.ocr.engines import RapidOCREngine

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    tracker = MatchSpellTracker(
        profile,
        matcher=SpellTemplateMatcher(SPELLS_DIR),
        read_line_fn=RapidOCREngine().read_line,
    )
    readings = {(r.side, r.slot): r for r in tracker.read_frame_slots(cv2.imread(str(M6_FRAME)))}
    expected = {
        ("blue", 1): 7,
        ("blue", 2): 53,
        ("red", 0): 22,
        ("red", 1): None,
        ("red", 2): 49,
        ("red", 3): 3,
        ("red", 4): 15,
    }
    for key, value in expected.items():
        assert readings[key].remaining_cd_s == value, f"{key} rem={readings[key].remaining_cd_s} want {value}"


def test_t0135_edge_misread_pair_is_corrected_by_later_agreeing_reads() -> None:
    tracker = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    events: list[SpellEvent] = []
    for t in (90.0, 95.0):
        events.extend(tracker.update(_reading(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    assert events == []
    for t in (100.0, 100.5):
        events.extend(
            tracker.update(_reading(on_cd=True, step_ratio=2.4, rem_cd=105), scene="IN_GAME", vod_time_s=t, game_clock_s=t)
        )
    assert len(events) == 1
    assert events[0].estimated_ready_s is None
    assert events[0].observed_cd_s is None
    for t, rem in ((101.0, 114), (101.5, 114), (102.0, 113)):
        assert tracker.update(_reading(on_cd=True, step_ratio=2.4, rem_cd=rem), scene="IN_GAME", vod_time_s=t, game_clock_s=t) == []
    assert len(events) == 1
    assert events[0].estimated_ready_s == 215.25
    assert events[0].observed_cd_s == 115.25
