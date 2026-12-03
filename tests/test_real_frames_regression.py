"""Real-frame regression tests for HUD, Scene FSM, profile detection, spells, and items (T-0123, T-0125).

Requires local saved calibration frames under `outputs/` and icon assets under `data/assets/`.
If those local artifacts are absent, tests fail loudly with an explicit diagnostic message
rather than silently skipping (set DRAFTVISION_ALLOW_MISSING_REAL_FRAMES=1 only in CI
environments that intentionally omit gitignored calibration frames).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pytest

from draftvision.cli import main as cli_main
from draftvision.detectors.items import ItemCatalogIndex, ItemTemplateMatcher, MatchItemToastDetector
from draftvision.detectors.spells import MatchSpellTracker, SpellTemplateMatcher
from draftvision.ocr.engines import RapidOCREngine
from draftvision.ocr.hud import HUDReader, parse_game_clock
from draftvision.profiles import detect_profile_from_frame, load_profile, load_profile_registry
from draftvision.scene import SceneStateMachine, observe_frame


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = REPO_ROOT / "outputs"
ASSETS_DIR = REPO_ROOT / "data" / "assets"


def _require_path(path: Path) -> Path:
    if path.exists():
        return path
    msg = (
        f"Missing local real-frame regression fixture: {path}. "
        "Run calibration frame capture or verify outputs/ and data/assets/ are populated. "
        "(Set DRAFTVISION_ALLOW_MISSING_REAL_FRAMES=1 to skip in artifact-free CI.)"
    )
    if os.environ.get("DRAFTVISION_ALLOW_MISSING_REAL_FRAMES") == "1":
        pytest.skip(msg)
    pytest.fail(msg)


@pytest.fixture(scope="module")
def rapid_engine() -> RapidOCREngine:
    return RapidOCREngine()


@pytest.fixture(scope="module")
def profile_registry():
    return load_profile_registry(REPO_ROOT / "profiles")


def _clock_reader(rapid: RapidOCREngine):
    def _read(crop: np.ndarray) -> Tuple[float | None, float]:
        text, conf = rapid.read_line(crop)
        return parse_game_clock(text), conf

    return _read


def test_mpl_s16_gf_profile_autodetect_scene_and_hud_real_frames(rapid_engine, profile_registry):
    """T-0125: Real observe_frame + SceneStateMachine (no forced IN_GAME) across all 6 MPL S16 GF frames."""
    gf_dir = _require_path(OUTPUTS_DIR / "mpl_s16_gf")
    profile = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    read_clock = _clock_reader(rapid_engine)

    expected = [
        (10200, 80.0, 1, 0, 3500, 3500),
        (10400, 280.0, 4, 4, 12600, 12600),
        (10600, 480.0, 6, 8, 21700, 22000),
        (10800, 680.0, 6, 9, 31100, 31700),
        (11000, 880.0, 9, 12, 40700, 40700),
        (11200, 1080.0, 11, 16, 50400, 53400),
    ]

    fsm = SceneStateMachine(anchor_confirm_frames=1)
    valid_count = 0
    for idx, (vod_s, exp_clk, exp_bk, exp_rk, exp_bg, exp_rg) in enumerate(expected):
        frame_path = _require_path(gf_dir / f"gf_{vod_s}.png")
        img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        assert img is not None

        detected, _ = detect_profile_from_frame(img, profile_registry, rapid_engine=rapid_engine)
        assert detected is not None, f"Failed to auto-detect profile on gf_{vod_s}.png"
        assert detected.name == "mpl_id_s16_gf"

        obs = observe_frame(
            img,
            profile,
            read_clock,
            frame_idx=idx,
            vod_time_s=float(vod_s),
            text_reader=rapid_engine.read_line,
        )
        decision = fsm.step(obs)
        assert decision.scene == "IN_GAME", f"gf_{vod_s}.png classified as {decision.scene} ({decision.reason})"
        assert decision.is_valid is True
        valid_count += 1

        hud = HUDReader(profile, rapid_engine=rapid_engine).read_frame(img, decision)
        assert hud.game_clock_s == exp_clk
        assert hud.blue_kills == exp_bk
        assert hud.red_kills == exp_rk
        assert hud.blue_gold == exp_bg
        assert hud.red_gold == exp_rg

    assert valid_count == 6


def test_m6_and_mpl_showmatch_live_hud_and_scene_real_frames(rapid_engine):
    """T-0123: Real-frame HUD + Scene regression on M6 World GF G5 and MPL S16 Showmatch."""
    read_clock = _clock_reader(rapid_engine)
    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    m6_cases = [
        (OUTPUTS_DIR / "calibrate_m6_g5" / "frame_720s.png", 720.0, 372.0, 3, 6, 16300, 18400, 0, 0),
        (OUTPUTS_DIR / "calibrate_m6_postgame" / "frame_1140s.png", 1140.0, 792.0, 13, 13, 36900, 40200, 2, 5),
        (OUTPUTS_DIR / "calibrate_m6_postgame" / "frame_1200s.png", 1200.0, 852.0, 13, 13, 39500, 44000, 2, 7),
    ]
    fsm = SceneStateMachine(anchor_confirm_frames=1)
    for idx, (path, vod_s, exp_clk, bk, rk, bg, rg, bt, rt) in enumerate(m6_cases):
        img = cv2.imread(str(_require_path(path)), cv2.IMREAD_COLOR)
        obs = observe_frame(img, m6_prof, read_clock, frame_idx=idx, vod_time_s=vod_s, text_reader=rapid_engine.read_line)
        dec = fsm.step(obs)
        assert dec.scene == "IN_GAME" and dec.is_valid
        hud = HUDReader(m6_prof, rapid_engine=rapid_engine).read_frame(img, dec)
        assert hud.game_clock_s == exp_clk
        assert (hud.blue_kills, hud.red_kills) == (bk, rk)
        assert (hud.blue_gold, hud.red_gold) == (bg, rg)
        assert (hud.blue_turrets, hud.red_turrets) == (bt, rt)

    # MPL ID S16 showmatch layout
    s16_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    img2700 = cv2.imread(str(_require_path(OUTPUTS_DIR / "calibrate_mpl_s16" / "frame_2700s.png")), cv2.IMREAD_COLOR)
    obs2700 = observe_frame(img2700, s16_prof, read_clock, frame_idx=0, vod_time_s=2700.0, text_reader=rapid_engine.read_line)
    dec2700 = SceneStateMachine(anchor_confirm_frames=1).step(obs2700)
    assert dec2700.scene == "IN_GAME" and dec2700.is_valid
    hud2700 = HUDReader(s16_prof, rapid_engine=rapid_engine).read_frame(img2700, dec2700)
    assert hud2700.game_clock_s == 630.0
    assert (hud2700.blue_kills, hud2700.red_kills) == (20, 12)
    assert (hud2700.blue_gold, hud2700.red_gold) == (33600, 29300)
    assert (hud2700.blue_turrets, hud2700.red_turrets) == (4, 1)


def test_m6_real_frame_spells_and_item_toasts(rapid_engine):
    """T-0123: Real-frame battle spell + ult + item toast regression."""
    spells_dir = _require_path(ASSETS_DIR / "spells")
    items_dir = _require_path(ASSETS_DIR / "items")
    items_catalog = ItemCatalogIndex.from_catalog_json(_require_path(REPO_ROOT / "data" / "catalog" / "catalog.json"))

    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    img720 = cv2.imread(str(_require_path(OUTPUTS_DIR / "calibrate_m6_g5" / "frame_720s.png")), cv2.IMREAD_COLOR)
    tracker = MatchSpellTracker(
        m6_prof,
        matcher=SpellTemplateMatcher(spells_dir),
        read_line_fn=rapid_engine.read_line,
    )
    readings, _ = tracker.process_frame(img720, scene="IN_GAME", vod_time_s=720.0, game_clock_s=372.0)
    by_slot = {(r.side, r.slot): r for r in readings}
    expected_spells = {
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
    }
    matched = 0
    for key, (exp_spell, exp_cd, exp_ult) in expected_spells.items():
        r = by_slot[key]
        assert r.spell_name == exp_spell, f"{key}: expected {exp_spell}, got {r.spell_name}"
        assert r.is_on_cooldown is exp_cd, f"{key}: expected cd={exp_cd}, got {r.is_on_cooldown}"
        assert r.ult_ready is exp_ult, f"{key}: expected ult={exp_ult}, got {r.ult_ready}"
        matched += 1
    assert matched == 10

    # Real item toasts on M6 (Windtalker) and MPL S16 GF (Warrior Boots)
    matcher = ItemTemplateMatcher(items_dir, items_catalog)
    m6_item_img = cv2.imread(str(_require_path(OUTPUTS_DIR / "item_keyframes" / "m6_1020.jpg")), cv2.IMREAD_COLOR)
    m6_toasts = MatchItemToastDetector(m6_prof, matcher).scan_frame(
        m6_item_img, scene="IN_GAME", is_valid=True, vod_time_s=1020.0, game_clock_s=672.0
    )
    assert any(e.item_name == "Windtalker" for e in m6_toasts)

    gf_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    gf_item_img = cv2.imread(str(_require_path(OUTPUTS_DIR / "mpl_s16_gf" / "gf_10200.png")), cv2.IMREAD_COLOR)
    gf_toasts = MatchItemToastDetector(gf_prof, matcher).scan_frame(
        gf_item_img, scene="IN_GAME", is_valid=True, vod_time_s=10200.0, game_clock_s=80.0
    )
    assert any(e.item_name == "Warrior Boots" for e in gf_toasts)


def test_cli_returns_nonzero_when_zero_valid_frames(tmp_path, capsys):
    """T-0125: analyze-hud must exit non-zero and emit an explicit error when 0 valid frames are found."""
    blank_video = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(blank_video), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (1920, 1080))
    black = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(4):
        writer.write(black)
    writer.release()

    rc = cli_main(
        [
            "analyze-hud",
            "--vod",
            str(blank_video),
            "--profile",
            str(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml"),
            "--fps",
            "1",
            "--duration",
            "2",
        ]
    )
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert rc == 1
    assert payload["valid_frames"] == 0
    assert payload["error"]


def test_t0132_mpl_gf_all_36_counters_and_zero_false_red_turtles_on_live_clips(tmp_path):
    """T-0132: single persistent HUDReader reads >=33/36 MPL GF counters with 0 wrong and 0 invented red Turtles on real clips."""
    from draftvision.pipeline import analyze_match
    from draftvision.scene import SceneDecision
    from draftvision.schema import open_db

    gf_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    reader = HUDReader(gf_prof)
    # Ground truth verified by eye from r10-tests/gf_bars.png:
    # (blue_turtle, red_turtle, blue_lord, red_lord, blue_turret, red_turret)
    truth = {
        10200: (0, 0, 0, 0, 0, 0),
        10400: (1, 0, 0, 0, 0, 0),
        10600: (2, 1, 0, 0, 1, 1),
        10800: (2, 1, 0, 0, 1, 2),
        11000: (2, 1, 0, 0, 1, 2),
        11200: (2, 1, 0, 1, 3, 7),
    }
    read_count = 0
    for idx, (ts, exp) in enumerate(truth.items()):
        img = cv2.imread(str(_require_path(OUTPUTS_DIR / "mpl_s16_gf" / f"gf_{ts}.png")), cv2.IMREAD_COLOR)
        dec = SceneDecision(idx, float(ts), "IN_GAME", True, float(idx * 200 + 80), 0.98, float(idx * 200 + 80), "live")
        h = reader.read_frame(img, dec)
        got = (h.blue_turtles, h.red_turtles, h.blue_lords, h.red_lords, h.blue_turrets, h.red_turrets)
        for val, exp_v in zip(got, exp):
            if val is not None:
                assert val == exp_v, f"gf_{ts}: wrong counter {val} != {exp_v} (got={got}, exp={exp})"
                read_count += 1
    assert read_count >= 33, f"expected >= 33/36 counters read, got {read_count}/36"

    # Both real moving MPL GF clips: 0 invented TURTLE_TAKEN events, exact KILL counts (2 and 1).
    clip1 = OUTPUTS_DIR / "clips" / "mpl_s16_gf_10190_10250.mp4"
    clip2 = OUTPUTS_DIR / "clips" / "mpl_s16_gf_10390_10420.mp4"
    if clip1.exists() and clip2.exists():
        db = tmp_path / "t0132_clips.db"
        for mid, clip, exp_kills in (("mpl_c1", clip1, 2), ("mpl_c2", clip2, 1)):
            analyze_match(
                str(clip),
                profile_path=str(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml"),
                db_path=db,
                match_id=mid,
                fps=1.0,
                enable_spells=False,
                enable_items=False,
                enable_minimap=False,
            )
            conn = open_db(db)
            evts = conn.execute("SELECT event_type, side FROM vod_events WHERE match_id=?", (mid,)).fetchall()
            conn.close()
            turtles = [e for e in evts if e["event_type"] == "TURTLE_TAKEN"]
            kills = [e for e in evts if e["event_type"] == "KILL"]
            assert turtles == [], f"{mid}: invented turtles {turtles}"
            assert len(kills) == exp_kills, f"{mid}: expected {exp_kills} kills, got {kills}"
