"""Hardening tests for T-0116: cutaway/rerun dedup, 60% fade guard, no fabricated ready_s, 4000-cast bracket sweep."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest

from draftvision.detectors.spells import (
    MatchSpellTracker,
    PlayerSpellTracker,
    SpellEvent,
    SpellSlotReading,
    SpellTemplateMatcher,
    save_spell_events_to_db,
)
from tests._local import require_local_paths
from draftvision.ocr.engines import RapidOCREngine
from draftvision.profiles import load_profile
from draftvision.schema import open_db


REPO_ROOT = Path(__file__).resolve().parent.parent
M6_720 = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_720s.png"
M6_1140 = REPO_ROOT / "outputs" / "calibrate_m6_postgame" / "frame_1140s.png"
M6_1200 = REPO_ROOT / "outputs" / "calibrate_m6_postgame" / "frame_1200s.png"
SPELLS_DIR = REPO_ROOT / "data" / "assets" / "spells"


def _r(
    *,
    on_cd: bool | None,
    rem: int | None = None,
    ocr_c: float = 0.90,
    ult_ready: bool | None = True,
    ult_green: float = 0.60,
    step: float = 2.5,
    sconf: float = 0.85,
    occluded: bool = False,
) -> SpellSlotReading:
    return SpellSlotReading(
        side="blue",
        slot=0,
        spell_name="Flicker",
        spell_variant=None,
        spell_confidence=sconf,
        is_on_cooldown=on_cd,
        step_ratio=step if on_cd else 1.05,
        v_mean=100.0 if on_cd else 140.0,
        remaining_cd_s=rem,
        ocr_confidence=ocr_c if rem is not None else 0.0,
        ult_ready=ult_ready,
        ult_green_ratio=ult_green if ult_ready else 0.0,
        occluded=occluded,
    )


def test_t0116_one_cast_plus_four_cutaways_and_overlapping_rerun_gives_one_row():
    """T-0116: 1 cast + 4 cutaways/pauses/unreadable clocks produces 1 SPELL_USED, and overlapping reruns stay 1 DB row."""
    tr = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    events = []
    # Establish READY at t=100, 101
    for t in (100.0, 101.0):
        events.extend(tr.update(_r(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    # Cast observed at t=102, 103 with countdown 119, 118 -> ready ~221
    events.extend(tr.update(_r(on_cd=True, rem=119), scene="IN_GAME", vod_time_s=102.0, game_clock_s=102.0))
    events.extend(tr.update(_r(on_cd=True, rem=118), scene="IN_GAME", vod_time_s=103.0, game_clock_s=103.0))

    # 4 cutaways/pauses/unreadable clocks during the SAME cooldown cycle!
    for cut_t in (115.0, 135.0, 155.0, 175.0):
        events.extend(tr.update(_r(on_cd=None, occluded=True), scene="REPLAY", vod_time_s=cut_t, game_clock_s=None))
        for dt in (1.0, 2.0, 3.0, 4.0):
            t_cur = cut_t + dt
            rem_cur = int(round(221.0 - t_cur))
            events.extend(tr.update(_r(on_cd=True, rem=rem_cur), scene="IN_GAME", vod_time_s=t_cur, game_clock_s=t_cur))

    used = [e for e in events if e.event_type == "SPELL_USED"]
    assert len(used) == 1

    # Overlapping rerun starting mid-cooldown at t=140s sees countdown 81..78 -> DB stays at 1 row!
    tr2 = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    ev2 = []
    for t in (140.0, 141.0, 142.0, 143.0):
        ev2.extend(tr2.update(_r(on_cd=True, rem=int(221 - t)), scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    assert sum(1 for e in ev2 if e.event_type == "SPELL_USED") == 1

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'm6_world')")
    save_spell_events_to_db(conn, "m1", used)
    save_spell_events_to_db(conn, "m1", ev2)
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events WHERE match_id='m1' AND event_type='SPELL_USED'").fetchone()[0] == 1
    conn.close()


@pytest.mark.local
def test_t0116_60_percent_darkened_real_frame_and_covered_card_emit_zero_fake_events():
    """T-0116: darkening real M6 frame_720s.png to 60% for 2 frames produces 0 fake casts and 0 fake ults."""
    require_local_paths(M6_720, SPELLS_DIR)
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    img = cv2.imread(str(M6_720), cv2.IMREAD_COLOR)
    assert img is not None
    dark60 = np.clip(img.astype(np.float32) * 0.60, 0, 255).astype(np.uint8)

    tracker = MatchSpellTracker(prof, matcher=SpellTemplateMatcher(SPELLS_DIR))
    # Establish clean baseline on 3 frames of real M6 720s
    for i in range(3):
        tracker.process_frame(img, scene="IN_GAME", vod_time_s=720.0 + i, game_clock_s=372.0 + i)

    # 2 frames darkened to 60% -> MUST emit 0 events (previously emitted 9 casts and 8 ults!)
    fade_events = []
    for i in range(2):
        _, evs = tracker.process_frame(dark60, scene="IN_GAME", vod_time_s=723.0 + i, game_clock_s=375.0 + i)
        fade_events.extend(evs)
    assert fade_events == []

    # Cover single blue slot 0 card with a solid black rectangle for 2 frames -> 0 fake casts, 0 fake ults!
    covered = img.copy()
    covered[310:425, 0:215] = 0
    cov_events = []
    for i in range(2):
        _, evs = tracker.process_frame(covered, scene="IN_GAME", vod_time_s=726.0 + i, game_clock_s=378.0 + i)
        cov_events.extend(evs)
    assert cov_events == []


def test_t0116_no_fabricated_ready_time_mid_cd_ready_glitch_guard_real_conf_and_game_reset():
    """T-0116: unread countdown keeps estimated_ready_s=None, mid-CD READY glitch blocked, no conf floors, votes reset."""
    # 1. Cast with NO countdown OCR read -> estimated_ready_s MUST be None and confidence derived from real signal!
    tr = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    for t in (50.0, 51.0):
        tr.update(_r(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t)
    evs = []
    for t in (52.0, 53.0):
        evs.extend(tr.update(_r(on_cd=True, rem=None, step=1.4, sconf=0.60), scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    assert len(evs) == 1
    assert evs[0].estimated_ready_s is None
    assert evs[0].observed_cd_s is None
    assert evs[0].confidence < 0.50  # no hardcoded 0.75 floor!

    # 2. Two READY misreads mid-cooldown (remaining=40s) MUST NOT fabricate an observed_edge exact cast!
    tr2 = PlayerSpellTracker("blue", 1, spell_name="Flicker")
    for t in (100.0, 101.0):
        tr2.update(_r(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t)
    # Suddenly sees on_cd=True with remaining=40s (clearly mid-CD for 120s Flicker!)
    glitch_evs = []
    for t, rem in ((102.0, 40), (103.0, 39)):
        glitch_evs.extend(tr2.update(_r(on_cd=True, rem=rem), scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    assert not any(e.cooldown_source == "observed_edge" for e in glitch_evs)

    # 3. reset_game clears spell votes so Game 2 does not inherit Game 1's spell!
    tr3 = PlayerSpellTracker("blue", 2)
    for t in (10.0, 11.0, 12.0):
        tr3.update(_r(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t)
    assert tr3.spell_name == "Flicker"
    tr3.reset_game()
    assert tr3.spell_name is None and len(tr3._spell_votes) == 0


def test_t0116_4000_floored_clock_casts_zero_misses_for_both_spell_and_ult():
    """T-0116: across 4,000 simulated casts on floored integer HUD clocks, 0 true casts fall outside [t_min, t_max]."""
    rng = np.random.default_rng(42)
    misses_spell = 0
    misses_ult = 0
    total = 4000

    for i in range(total):
        dt = 0.5 if i % 2 == 0 else 1.0
        t0 = 100.0 + float(rng.uniform(0.0, 1.0))
        t_true = t0 + 2.0 * dt + float(rng.uniform(0.01, dt))

        tr = PlayerSpellTracker("blue", 0, spell_name="Flicker")
        spell_ev = None
        ult_ev = None
        for step_k in range(6):
            t_sample = t0 + step_k * dt
            clk_floored = float(int(t_sample))
            is_cast = t_sample >= t_true
            rem = int(max(1, 120.0 - (t_sample - t_true))) if is_cast else None
            out = tr.update(
                _r(on_cd=is_cast, rem=rem, ult_ready=not is_cast),
                scene="IN_GAME",
                vod_time_s=t_sample,
                game_clock_s=clk_floored,
            )
            for e in out:
                if e.event_type == "SPELL_USED" and spell_ev is None:
                    spell_ev = e
                if e.event_type == "ULT_USED" and ult_ev is None:
                    ult_ev = e

        assert spell_ev is not None and ult_ev is not None
        if not (spell_ev.t_cast_min_s <= t_true <= spell_ev.t_cast_max_s):
            misses_spell += 1
        if not (ult_ev.t_cast_min_s <= t_true <= ult_ev.t_cast_max_s):
            misses_ult += 1
        assert ult_ev.t_cast_max_s > ult_ev.t_cast_min_s  # never zero-width!

    assert misses_spell == 0
    assert misses_ult == 0


@pytest.mark.local
def test_t0116_round10_real_frames_m6_1140_and_1200_spells_and_ults():
    """Round 10 audit check: verify real spell & ult detection on M6 1140s and 1200s (beyond tuned 720s)."""
    require_local_paths(M6_1140, M6_1200, SPELLS_DIR)
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    matcher = SpellTemplateMatcher(SPELLS_DIR)
    rapid = RapidOCREngine()

    # M6 1200s: all 10 spells and ult pip states match visually verified ground truth!
    st1200 = MatchSpellTracker(prof, matcher=matcher, read_line_fn=rapid.read_line)
    r1200, _ = st1200.process_frame(cv2.imread(str(M6_1200)), scene="IN_GAME", vod_time_s=1200.0, game_clock_s=852.0)
    by1200 = {(r.side, r.slot): r for r in r1200}
    exp1200 = {
        ("blue", 0): ("Flicker", False, True),
        ("blue", 1): ("Revitalize", False, True),
        ("blue", 2): ("Flicker", False, True),
        ("blue", 3): ("Retribution", False, True),
        ("blue", 4): ("Flicker", False, True),
        ("red", 0): ("Sprint", False, True),
        ("red", 1): ("Flicker", False, True),
        ("red", 2): ("Flicker", False, True),
        ("red", 3): ("Retribution", False, False),
        ("red", 4): ("Flicker", True, False),
    }
    for k, (sp, cd, ult) in exp1200.items():
        assert (by1200[k].spell_name, by1200[k].is_on_cooldown, by1200[k].ult_ready) == (sp, cd, ult)

    # M6 1140s: 8 identified spells + 2 abstentions (0 wrong!) and exact ult pip states!
    st1140 = MatchSpellTracker(prof, matcher=matcher, read_line_fn=rapid.read_line)
    r1140, _ = st1140.process_frame(cv2.imread(str(M6_1140)), scene="IN_GAME", vod_time_s=1140.0, game_clock_s=792.0)
    by1140 = {(r.side, r.slot): r for r in r1140}
    assert by1140[("blue", 0)].spell_name == "Flicker" and by1140[("blue", 0)].ult_ready is True
    assert by1140[("blue", 1)].spell_name == "Revitalize" and by1140[("blue", 1)].is_on_cooldown is True
    assert by1140[("red", 0)].spell_name == "Sprint" and by1140[("red", 0)].remaining_cd_s == 47
    assert by1140[("red", 3)].spell_name in (None, "Retribution")  # abstains or right, never wrong!
    assert by1140[("red", 4)].spell_name in (None, "Flicker")


def test_t0135_unread_countdown_fills_open_cast_in_memory_and_db_g2_g3_and_transition_conf():
    """T-0135 (G2, G3, S4) + T-0118: later countdown fills open cast without duplicating, G3 keeps G2 spells, real conf."""
    # G2: One cast at t=100, countdown unreadable for 0s, 1s, 2s, 5s, or 25s (past cutaway at 120..125) -> ALWAYS 1 row with ready=220!
    for blind_s in (0, 1, 2, 5, 25):
        tr = PlayerSpellTracker("blue", 0, spell_name="Flicker")
        events = []
        t = 90.0
        while t < 160.0:
            on = 100.0 <= t < 220.0
            rem = int(np.ceil(220.0 - t)) if (on and t >= 100.0 + blind_s) else None
            cut = 120.0 <= t < 125.0
            events.extend(
                tr.update(
                    _r(on_cd=on, rem=rem, step=1.02 if (on and t < 102.0) else 2.5, sconf=0.90),
                    scene="INTERMISSION" if cut else "IN_GAME",
                    vod_time_s=t,
                    game_clock_s=None if cut else float(int(t)),
                )
            )
            t += 0.5
        used = [e for e in events if e.event_type == "SPELL_USED"]
        assert len(used) == 1, f"blind={blind_s}s emitted {len(used)} rows: {used}"
        assert used[0].cooldown_source == "observed_edge"
        assert used[0].estimated_ready_s is not None and abs(used[0].estimated_ready_s - 220.0) <= 2.0
        assert used[0].confidence >= 0.50

    # S4: Cast observed at 100%-dark (step_ratio ~ 1.01, brightness dropped to 40% of READY) with NO countdown
    # must reflect the real ready-to-cooldown brightness drop (not 0.005)!
    tr_dark = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    for t in (50.0, 51.0):
        tr_dark.update(
            SpellSlotReading("blue", 0, "Flicker", None, 0.92, False, 1.02, 140.0, None, 0.0, True, 0.6),
            scene="IN_GAME",
            vod_time_s=t,
            game_clock_s=t,
        )
    dark_evs = []
    for t in (52.0, 52.5):
        dark_evs.extend(
            tr_dark.update(
                SpellSlotReading("blue", 0, "Flicker", None, 0.35, True, 1.01, 55.0, None, 0.0, True, 0.6),
                scene="IN_GAME",
                vod_time_s=t,
                game_clock_s=float(int(t)),
            )
        )
    assert len(dark_evs) == 1 and dark_evs[0].estimated_ready_s is None
    assert dark_evs[0].confidence >= 0.70

    # DB open-cast enrichment + G3 (same player + spell + clock in Game 1 vs Game 2 at vod +2000s -> 2 rows!).
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_s135', 'm6_world')")
    # Save open cast (ready=None) at clk=100, then overlapping window saves mid-CD (ready=220) -> DB updates to 1 row!
    from draftvision.detectors.spells import SpellEvent

    open_ev = SpellEvent(
        "blue", None, None, "Flicker", "SPELL_USED", 100.0, 100.0, 100.0, 99.0, 101.0, None, None, "observed_edge", 0.75, hud_slot=0
    )
    mid_ev = SpellEvent(
        "blue", None, None, "Flicker", "SPELL_USED", 126.0, 126.0, None, 95.0, 106.0, 94.0, 220.0, "back_projected_pyt_range", 0.92, hud_slot=0
    )
    g2_ev = SpellEvent(
        "blue", None, None, "Flicker", "SPELL_USED", 2098.0, 98.0, 98.0, 97.0, 99.0, 120.0, 218.0, "observed_edge", 0.92, hud_slot=0
    )
    save_spell_events_to_db(conn, "m_s135", [open_ev])
    save_spell_events_to_db(conn, "m_s135", [mid_ev])
    rows_g1 = conn.execute("SELECT observed_cd_s, estimated_ready_s FROM vod_spell_events WHERE match_id='m_s135'").fetchall()
    assert len(rows_g1) == 1 and tuple(rows_g1[0]) == (120.0, 220.0)
    save_spell_events_to_db(conn, "m_s135", [g2_ev])
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events WHERE match_id='m_s135'").fetchone()[0] == 2
    conn.close()


def test_t0135_g1_covered_card_recovers_on_darker_real_m6_frames_and_t0118_two_agreeing_and_unresolved():
    """T-0135 (G1): darker M6 frame recovers in <=2s (0 stuck covered); T-0118: 2-agreeing countdowns, 109 kept, unresolved counted."""
    # T-0118: Single noisy OCR countdown digit is NOT stored; 2 agreeing readings ARE stored; unresolved cooldown counted.
    tr_two = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    for t in (10.0, 11.0):
        tr_two.update(_r(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t)
    # First two cast frames disagree wildly (47 vs 119) -> emits observed_edge with estimated_ready_s=None!
    evs = []
    evs.extend(tr_two.update(_r(on_cd=True, rem=47), scene="IN_GAME", vod_time_s=12.0, game_clock_s=12.0))
    evs.extend(tr_two.update(_r(on_cd=True, rem=119), scene="IN_GAME", vod_time_s=13.0, game_clock_s=13.0))
    assert len(evs) == 1 and evs[0].estimated_ready_s is None
    # Next frame reads 118 at t=14.0 (agrees with 119 at t=13.0 -> ready=132.0!) -> fills open cast in place!
    evs2 = tr_two.update(_r(on_cd=True, rem=118), scene="IN_GAME", vod_time_s=14.0, game_clock_s=14.0)
    assert evs2 == []
    assert evs[0].estimated_ready_s == 132.0 and evs[0].observed_cd_s == 120.0

    # T-0118: Unresolved cooldown (unknown spell stays on cooldown >=2 frames) is counted!
    tr_unres = PlayerSpellTracker("red", 1, spell_name=None)
    for t in (20.0, 21.0, 22.0):
        tr_unres.update(
            SpellSlotReading("red", 1, None, None, 0.0, True, 2.2, 80.0, None, 0.0, False, 0.0),
            scene="IN_GAME",
            vod_time_s=t,
            game_clock_s=t,
        )
    assert tr_unres.has_open_unresolved_cooldown is True


@pytest.mark.local
def test_t0135_real_m6_1140_countdown_and_g1_darker_frame_recovery():
    """T-0118/T-0135 local check: M6 1140s seeded countdowns kept and darker M6 770s recovers cleanly (G1)."""
    m6_770 = REPO_ROOT / "outputs" / "item_scan" / "m6_770s.png"
    require_local_paths(M6_1140, M6_1200, m6_770, SPELLS_DIR)
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    matcher = SpellTemplateMatcher(SPELLS_DIR)
    rapid = RapidOCREngine()
    st_seed = MatchSpellTracker(
        prof,
        matcher=matcher,
        read_line_fn=rapid.read_line,
        seeded_spells={("red", 4): "Flicker", ("red", 3): "Retribution"},
    )
    by_s = {(r.side, r.slot): r for r in st_seed.read_frame_slots(cv2.imread(str(M6_1140)))}
    assert by_s[("red", 4)].remaining_cd_s == 109
    assert by_s[("red", 4)].radial_remaining_frac is not None and by_s[("red", 4)].radial_remaining_frac >= 0.85
    assert by_s[("red", 3)].remaining_cd_s == 19

    # T-0135 (G1): M6 1200s (5s) -> darker real M6 770s (30s) must NOT leave any readable player stuck covered!
    im1200 = cv2.imread(str(M6_1200))
    im770 = cv2.imread(str(m6_770))
    t_g1 = MatchSpellTracker(prof, matcher=matcher)
    occ = []
    for k in range(40):
        im = im1200 if k < 10 else im770
        rd, _ = t_g1.process_frame(im, scene="IN_GAME", vod_time_s=k * 0.5, game_clock_s=float(300 + k // 2))
        occ.append(sum(r.occluded for r in rd))
    assert occ[15:] == [0] * len(occ[15:]), f"Readable player stayed covered: {occ[10:]}"


@pytest.mark.local
def test_t0135_cli_e2e_single_cast_with_unreadable_clock_and_overlapping_reruns_stays_one_row(tmp_path):
    """T-0135 (cli_e2e): real analyze-spells CLI on 2fps clip with unreadable clock + rerun + overlap stores 1 row."""
    require_local_paths(M6_1200, SPELLS_DIR)
    import contextlib
    import io
    import json
    import math
    import subprocess
    from PIL import Image, ImageDraw, ImageFont
    import draftvision.cli as dv_cli
    from draftvision.detectors import spells as sp_mod

    prof_path = REPO_ROOT / "profiles" / "m6_world.yaml"
    pr = load_profile(prof_path)
    base = cv2.imread(str(M6_1200))
    boxes = sp_mod.get_player_strip_boxes(pr, 1920, 1080)
    x1, y1, x2, y2 = boxes["blue_spell_icons"][0]
    cx = pr.get("top_bar", "game_clock").to_pixels(1920, 1080)
    # Replace red4 (already on CD) with ready red2 so only blue0 Flicker casts.
    a, c = boxes["red_spell_icons"][4], boxes["red_spell_icons"][2]
    base[a[1]:a[3], a[0]:a[2]] = base[c[1]:c[3], c[0]:c[2]]

    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    font_clk = ImageFont.truetype(font_path, 28) if Path(font_path).exists() else ImageFont.load_default()
    font_cd = ImageFont.truetype(font_path, 15) if Path(font_path).exists() else ImageFont.load_default()

    def _draw(im, box, txt, fnt):
        pil = Image.fromarray(im[:, :, ::-1].copy())
        ImageDraw.Draw(pil).text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), txt, font=fnt, fill=(255, 255, 255), anchor="mm")
        return np.array(pil)[:, :, ::-1].copy()

    mp4 = tmp_path / "clip.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1920x1080", "-r", "2", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(mp4),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(56):
        v = i / 2.0
        im = base.copy()
        im[cx[1]:cx[3], cx[0]:cx[2]] = 30
        if v != 12.0:
            g = int(850 + v)
            im = _draw(im, cx, f"{g // 60:02d}:{g % 60:02d}", font_clk)
        if v >= 4.0:
            rem = 120.0 - (v - 4.0)
            ic = im[y1:y2, x1:x2].astype(np.float32)
            ic[(sp_mod._CCW_ANGLE < rem / 120.0 * 2 * np.pi) & (sp_mod._RR_GRID <= 15.5)] *= 0.35
            im[y1:y2, x1:x2] = ic.astype(np.uint8)
            im = _draw(im, (x1, y1, x2, y2), str(math.ceil(rem)), font_cd)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    db_file = tmp_path / "e2e.db"
    for start, dur in ((0, 28), (0, 28), (14, 14)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = dv_cli.main([
                "analyze-spells", "--vod", str(mp4), "--profile", str(prof_path),
                "--spells-dir", str(SPELLS_DIR), "--start", str(start), "--duration", str(dur),
                "--db", str(db_file), "--match-id", "m_e2e",
            ])
        assert rc == 0
        payload = json.loads(buf.getvalue())
        assert "unresolved_cooldowns" in payload

    conn = open_db(db_file)
    rows = conn.execute(
        "SELECT spell_name, observed_cd_s, estimated_ready_s, cooldown_source, confidence FROM vod_spell_events WHERE match_id='m_e2e'"
    ).fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == "Flicker"
    assert rows[0][2] is not None and abs(float(rows[0][2]) - 974.0) <= 2.0
    assert float(rows[0][4]) >= 0.70


@pytest.mark.local
def test_t0143_broadcast_panels_and_wipes_never_invent_casts_on_real_clips():
    """T-0143: broadcast panels & full-screen wipes over player cards emit 0 invented casts while keeping true casts."""
    from draftvision.video import stream_frames

    gf_clip = REPO_ROOT / "outputs" / "clips" / "mpl_s16_gf_10390_10420.mp4"
    m6_clip = REPO_ROOT / "outputs" / "clips" / "m6_g5_700_790.mp4"
    require_local_paths(gf_clip, m6_clip, SPELLS_DIR)

    matcher = SpellTemplateMatcher(SPELLS_DIR)

    # 1. MPL GF 10390-10420 at 2 fps: TURTLE SPAWNED panel (red0 ~14s), Kairi item panel (blue1 ~18.5s),
    # Arfy item panel (red4 ~26.5s) -> ZERO invented casts; true ults (red4 ~7.5s, blue0 ~24.5s) preserved!
    gf_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    gf_tr = MatchSpellTracker(gf_prof, matcher=matcher)
    gf_evs = []
    for f in stream_frames(str(gf_clip), fps=2.0):
        _, evs = gf_tr.process_frame(
            f.image_bgr, scene="IN_GAME", vod_time_s=f.vod_time_s, game_clock_s=270.0 + f.vod_time_s
        )
        gf_evs.extend(evs)
    for side, slot, bad_t in (("red", 0, 14.0), ("blue", 1, 18.5), ("red", 4, 26.5)):
        invented = [
            e for e in gf_evs
            if e.side == side and e.hud_slot == slot and e.event_type != "SPELL_READY" and abs(e.vod_time_s - bad_t) <= 1.0
        ]
        assert invented == [], f"GF panel invented cast at {side}{slot} t={bad_t}: {invented}"
    assert any(e.side == "red" and e.hud_slot == 4 and e.event_type == "ULT_USED" and abs(e.vod_time_s - 7.5) <= 1.0 for e in gf_evs)
    assert any(e.side == "blue" and e.hud_slot == 0 and e.event_type == "ULT_USED" and abs(e.vod_time_s - 24.5) <= 1.0 for e in gf_evs)

    # 2. M6 700-790 at 2 fps: FIRST ITEM PRIORITY panel (red1 ~11.5s) and full-screen wipe (red0/red1 ~61s) ->
    # ZERO invented casts; true ults (red0 ~11s, blue0 ~12.5s, red1 ~25s) preserved!
    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    m6_tr = MatchSpellTracker(m6_prof, matcher=matcher)
    m6_evs = []
    for f in stream_frames(str(m6_clip), fps=2.0, start_s=0.0, duration_s=68.0):
        _, evs = m6_tr.process_frame(
            f.image_bgr, scene="IN_GAME", vod_time_s=f.vod_time_s, game_clock_s=355.0 + f.vod_time_s
        )
        m6_evs.extend(evs)
    for side, slot, bad_t in (("red", 1, 11.5), ("red", 0, 61.0), ("red", 1, 61.0)):
        invented = [
            e for e in m6_evs
            if e.side == side and e.hud_slot == slot and e.event_type != "SPELL_READY" and abs(e.vod_time_s - bad_t) <= 1.0
        ]
        assert invented == [], f"M6 panel/wipe invented cast at {side}{slot} t={bad_t}: {invented}"
    assert any(e.side == "red" and e.hud_slot == 0 and e.event_type == "ULT_USED" and abs(e.vod_time_s - 11.0) <= 1.0 for e in m6_evs)
    assert any(e.side == "red" and e.hud_slot == 1 and e.event_type == "ULT_USED" and abs(e.vod_time_s - 25.0) <= 1.0 for e in m6_evs)


def test_t0148_db_covering_row_dedups_and_enriches_overlapping_cast():
    """A later overlapping-window cast inside an already-stored cooldown merges onto the covering DB row (T-0148)."""
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_cov', 'm6_world')")
    ev1 = SpellEvent(
        side="blue",
        slot=None,
        hud_slot=0,
        hero=None,
        spell_name="Flicker",
        event_type="SPELL_USED",
        vod_time_s=200.0,
        game_clock_s=100.0,
        t_cast_s=100.0,
        t_cast_min_s=99.0,
        t_cast_max_s=101.0,
        observed_cd_s=120.0,
        estimated_ready_s=220.0,
        cooldown_source="observed_edge",
        confidence=0.92,
        game_index=0,
    )
    ev2 = SpellEvent(
        side="blue",
        slot=2,
        hud_slot=0,
        hero="Carmilla",
        spell_name="Flicker",
        event_type="SPELL_USED",
        vod_time_s=240.0,
        game_clock_s=140.0,
        t_cast_s=140.0,
        t_cast_min_s=139.0,
        t_cast_max_s=141.0,
        observed_cd_s=None,
        estimated_ready_s=None,
        cooldown_source="observed_edge",
        confidence=0.88,
        game_index=0,
    )
    save_spell_events_to_db(conn, "m_cov", [ev1])
    save_spell_events_to_db(conn, "m_cov", [ev2])
    rows = conn.execute(
        "SELECT slot, hero, t_cast_s, estimated_ready_s FROM vod_spell_events WHERE match_id='m_cov'"
    ).fetchall()
    conn.close()
    assert len(rows) == 1
    assert tuple(rows[0]) == (2, "Carmilla", 100.0, 220.0)


def test_t0148_two_agreeing_countdowns_reject_decreasing_disagreement():
    """Decreasing readings whose implied ready times differ by > ready_tol_s must NOT confirm (T-0148)."""
    tr = PlayerSpellTracker("blue", 0, spell_name="Flicker")
    for t in (10.0, 11.0):
        tr.update(_r(on_cd=False), scene="IN_GAME", vod_time_s=t, game_clock_s=t)
    # Emit open cast with unread countdown first.
    evs = []
    evs.extend(tr.update(_r(on_cd=True, rem=None), scene="IN_GAME", vod_time_s=12.0, game_clock_s=12.0))
    evs.extend(tr.update(_r(on_cd=True, rem=None), scene="IN_GAME", vod_time_s=13.0, game_clock_s=13.0))
    assert len(evs) == 1 and evs[0].estimated_ready_s is None
    # 100 at t=14 -> ready=114; 70 at t=15 -> ready=85 (decreasing, so neither is pruned, but |85-114|=29 > 2s!).
    tr.update(_r(on_cd=True, rem=100), scene="IN_GAME", vod_time_s=14.0, game_clock_s=14.0)
    tr.update(_r(on_cd=True, rem=70), scene="IN_GAME", vod_time_s=15.0, game_clock_s=15.0)
    assert evs[0].estimated_ready_s is None
    # Next frame 69 at t=16 -> ready=85 (agrees with 70 at t=15 within 2s) -> fills open cast!
    tr.update(_r(on_cd=True, rem=69), scene="IN_GAME", vod_time_s=16.0, game_clock_s=16.0)
    assert evs[0].estimated_ready_s == 85.0


def test_t0148_unresolved_cooldown_cycle_increments_count_on_close():
    """Finishing an unknown-spell cooldown cycle (>=2 frames on CD) increments unresolved_cooldown_count (T-0148)."""
    tr = PlayerSpellTracker("red", 1, spell_name=None)
    for t in (20.0, 21.0, 22.0):
        tr.update(
            SpellSlotReading("red", 1, None, None, 0.0, True, 2.2, 80.0, None, 0.0, False, 0.0),
            scene="IN_GAME",
            vod_time_s=t,
            game_clock_s=t,
        )
    assert tr.has_open_unresolved_cooldown is True
    assert tr.unresolved_cooldown_count == 0
    # Spell returns to ready -> closes the open unresolved cycle and increments counter.
    for t in (23.0, 24.0):
        tr.update(
            SpellSlotReading("red", 1, None, None, 0.0, False, 1.0, 120.0, None, 0.0, False, 0.0),
            scene="IN_GAME",
            vod_time_s=t,
            game_clock_s=t,
        )
    assert tr.has_open_unresolved_cooldown is False
    assert tr.unresolved_cooldown_count == 1


def test_t0148_covered_card_blocks_fake_cast_and_recovers_for_real_cast():
    """Covering a live player card marks it occluded with 0 fake casts, and uncovering recovers detection (T-0148)."""
    from draftvision.detectors.spells import get_player_strip_boxes

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    rng = np.random.default_rng(7)
    base = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    # Give every player strip textured portrait/name regions, green ult pips, and bright icons.
    boxes = get_player_strip_boxes(prof, 1920, 1080)
    for side in ("blue", "red"):
        for slot in range(5):
            px1, py1, px2, py2 = boxes[f"{side}_ult_pips"][slot]
            sx1, sy1, sx2, sy2 = boxes[f"{side}_spell_icons"][slot]
            # Textured card region around portrait + name strip.
            cx1 = max(0, min(px1, sx1) - 80)
            cx2 = min(1920, max(px2, sx2) + 80)
            cy1 = max(0, min(py1, sy1) - 35)
            cy2 = min(1080, max(py2, sy2) + 45)
            base[cy1:cy2, cx1:cx2] = rng.integers(50, 210, size=(cy2 - cy1, cx2 - cx1, 3), dtype=np.uint8)
            # Bright green ult pip.
            base[py1:py2, px1:px2] = (30, 230, 30)
            # Bright spell icon.
            base[sy1:sy2, sx1:sx2] = (180, 190, 200)

    tracker = MatchSpellTracker(prof, seeded_spells={("blue", 0): "Flicker"})
    for t in range(4):
        rd, evs = tracker.process_frame(base, scene="IN_GAME", vod_time_s=float(t), game_clock_s=100.0 + t)
        assert evs == []
        assert all(not r.occluded for r in rd)

    # Cover blue 0 card with a solid broadcast panel (destroys ult pip too) -> occluded=True, 0 fake events!
    covered = base.copy()
    px1, py1, px2, py2 = boxes["blue_ult_pips"][0]
    sx1, sy1, sx2, sy2 = boxes["blue_spell_icons"][0]
    covered[max(0, sy1 - 40) : sy2 + 50, max(0, sx1 - 60) : sx2 + 120] = (140, 90, 60)
    for k in range(5):
        rd, evs = tracker.process_frame(covered, scene="IN_GAME", vod_time_s=10.0 + k, game_clock_s=110.0 + k)
        b0 = next(r for r in rd if r.side == "blue" and r.slot == 0)
        assert b0.occluded is True
        assert evs == []

    # Uncover at 88% brightness -> blue 0 recovers immediately (occluded=False), and dropping ult pip emits ULT_USED!
    recovered = np.clip(base.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    for k in range(2):
        rd_rec, evs_rec = tracker.process_frame(recovered, scene="IN_GAME", vod_time_s=20.0 + k, game_clock_s=120.0 + k)
        assert next(r for r in rd_rec if r.side == "blue" and r.slot == 0).occluded is False
        assert evs_rec == []

    ult_down = recovered.copy()
    ult_down[py1:py2, px1:px2] = (35, 35, 35)
    emitted = []
    for k in range(3):
        _, evs = tracker.process_frame(ult_down, scene="IN_GAME", vod_time_s=22.0 + k, game_clock_s=122.0 + k)
        emitted.extend(evs)
    assert any(e.side == "blue" and e.hud_slot == 0 and e.event_type == "ULT_USED" for e in emitted)


def test_t0162_covered_start_blue_and_red_replaces_poisoned_ref_and_keeps_casts():
    """Message over name strip at start (short 3s and long 5s) must not kill later casts for blue or red (T-0162)."""
    from draftvision.detectors.spells import get_player_strip_boxes

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    rng = np.random.default_rng(162)
    base = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    boxes = get_player_strip_boxes(prof, 1920, 1080)
    for side in ("blue", "red"):
        for slot in range(5):
            px1, py1, px2, py2 = boxes[f"{side}_ult_pips"][slot]
            sx1, sy1, sx2, sy2 = boxes[f"{side}_spell_icons"][slot]
            cx1 = max(0, min(px1, sx1) - 80)
            cx2 = min(1920, max(px2, sx2) + 80)
            cy1 = max(0, min(py1, sy1) - 35)
            cy2 = min(1080, max(py2, sy2) + 45)
            base[cy1:cy2, cx1:cx2] = rng.integers(50, 210, size=(cy2 - cy1, cx2 - cx1, 3), dtype=np.uint8)
            base[py1:py2, px1:px2] = (30, 230, 30)
            base[sy1:sy2, sx1:sx2] = (180, 190, 200)

    def _paint_name_message(img: np.ndarray, side: str, slot: int) -> np.ndarray:
        out = img.copy()
        px1, py1, px2, _ = boxes[f"{side}_ult_pips"][slot]
        sx1, _, sx2, _ = boxes[f"{side}_spell_icons"][slot]
        x1 = px1 if side == "blue" else sx1
        x2 = sx2 if side == "blue" else px2
        y1 = max(0, py1 - 28)
        y2 = y1 + 26
        out[y1:y2, x1:x2] = (120, 30, 10)
        for j in range(0, max(1, x2 - x1), 12):
            out[y1 + 4 : y2 - 4, x1 + j : min(x2, x1 + j + 6)] = (230, 220, 40)
        return out

    # Test BOTH short cover (3s -> never locks poisoned ref) and long cover (5s -> locks poisoned ref then replaces it!)
    # across both a blue player (blue 0) and a red player (red 1).
    for cover_secs in (3, 5):
        for side, slot in (("blue", 0), ("red", 1)):
            tracker = MatchSpellTracker(prof, seeded_spells={(side, slot): "Flicker"})
            msg_frame = _paint_name_message(base, side, slot)
            for t in range(cover_secs):
                tracker.process_frame(msg_frame, scene="IN_GAME", vod_time_s=float(t), game_clock_s=100.0 + t)
            if cover_secs == 3:
                # 3 frames (2s span) must not lock the poisoned reference prematurely.
                assert (side, slot) not in tracker._card_name_refs
            else:
                assert (side, slot) in tracker._card_name_refs

            # Message disappears -> real card runs for 6s so reference locks/replaces and ult baseline confirms.
            for k in range(6):
                t = float(cover_secs + k)
                rd, evs = tracker.process_frame(base, scene="IN_GAME", vod_time_s=t, game_clock_s=100.0 + t)
                assert evs == []
            assert next(r for r in rd if r.side == side and r.slot == slot).occluded is False

            # Real ult drop after recovery must be detected!
            px1, py1, px2, py2 = boxes[f"{side}_ult_pips"][slot]
            ult_down = base.copy()
            ult_down[py1:py2, px1:px2] = (35, 35, 35)
            emitted = []
            for k in range(3):
                t = float(cover_secs + 6 + k)
                _, evs = tracker.process_frame(ult_down, scene="IN_GAME", vod_time_s=t, game_clock_s=100.0 + t)
                emitted.extend(evs)
            assert any(
                e.side == side and e.hud_slot == slot and e.event_type == "ULT_USED" for e in emitted
            ), f"Lost ULT_USED for {side}[{slot}] after {cover_secs}s covered start"


def test_t0153_spell_rerun_clears_window_even_when_empty_keeps_outside_and_preserves_window_edges():
    """T-0153: rerun replaces casts in its window (including 0-cast reruns), keeps outside casts, and preserves edge-clipped casts."""
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m153', 'm6_world')")

    def _ev(vod_s: float, clk_s: float, key: str, etype: str = "ULT_USED") -> SpellEvent:
        return SpellEvent(
            side="red",
            slot=1,
            hud_slot=1,
            hero="Khaleed",
            spell_name=None if etype == "ULT_USED" else "Flicker",
            event_type=etype,
            vod_time_s=vod_s,
            game_clock_s=clk_s,
            t_cast_s=clk_s,
            t_cast_min_s=clk_s - 1.0,
            t_cast_max_s=clk_s + 1.0,
            observed_cd_s=None,
            estimated_ready_s=None,
            cooldown_source="observed_edge",
            confidence=0.85,
            dedup_key=key,
        )

    # Seed casts: before window (10s), start edge (42s), interior false (55s), end edge (78s), after window (95s).
    seed = [
        _ev(10.0, 360.0, "before-win"),
        _ev(42.0, 392.0, "start-edge-true"),
        _ev(55.0, 405.0, "interior-false"),
        _ev(78.0, 428.0, "end-edge-true"),
        _ev(95.0, 445.0, "after-win"),
    ]
    save_spell_events_to_db(conn, "m153", seed)
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events WHERE match_id='m153'").fetchone()[0] == 5

    # 1. Windowed rerun [40, 80) that finds 0 casts clears ONLY the interior false cast (55s),
    #    keeping casts outside [40, 80) AND true casts cut by start (42s) and end (78s) edges!
    save_spell_events_to_db(conn, "m153", [], vod_span=(40.0, 80.0))
    keys_after_empty = {
        r[0] for r in conn.execute("SELECT dedup_key FROM vod_spell_events WHERE match_id='m153'").fetchall()
    }
    assert keys_after_empty == {"before-win", "start-edge-true", "end-edge-true", "after-win"}

    # 2. Windowed rerun [40, 80) with a replacement interior cast (60s) inserts the new cast while preserving edges/outside.
    save_spell_events_to_db(conn, "m153", [_ev(60.0, 410.0, "interior-true")], vod_span=(40.0, 80.0))
    keys_after_replace = {
        r[0] for r in conn.execute("SELECT dedup_key FROM vod_spell_events WHERE match_id='m153'").fetchall()
    }
    assert keys_after_replace == {"before-win", "start-edge-true", "interior-true", "end-edge-true", "after-win"}

    # 3. Full-video rerun [0, inf) finding 0 casts clears ALL stale rows (including start/end edge rows).
    save_spell_events_to_db(conn, "m153", [], vod_span=(0.0, float("inf")))
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events WHERE match_id='m153'").fetchone()[0] == 0
    conn.close()


def test_t0161_five_covered_cards_occlude_all_and_unlive_card_not_learned():
    """T-0161: >=5 covered cards occlude all 10 slots, and card identity ref is never learned when unlive."""
    from draftvision.detectors.spells import SpellMatch, get_player_strip_boxes

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    rng = np.random.default_rng(161)

    def _make_hud_frame(*, blue_ult_on: bool = True, red_ult_on: bool = True) -> np.ndarray:
        img = rng.integers(30, 90, size=(1080, 1920, 3), dtype=np.uint8)
        boxes = get_player_strip_boxes(prof, 1920, 1080)
        for side in ("blue", "red"):
            ult_on = blue_ult_on if side == "blue" else red_ult_on
            for slot in range(5):
                px1, py1, px2, py2 = boxes[f"{side}_ult_pips"][slot]
                sx1, sy1, sx2, sy2 = boxes[f"{side}_spell_icons"][slot]
                # High-texture portrait + name strips so card identity ref has rich variance.
                if side == "blue":
                    img[py1 - 24 : sy2 + 12, px1 : sx2 + 30] = rng.integers(20, 220, size=(sy2 + 12 - (py1 - 24), sx2 + 30 - px1, 3), dtype=np.uint8)
                else:
                    img[py1 - 24 : sy2 + 12, sx1 - 30 : px2] = rng.integers(20, 220, size=(sy2 + 12 - (py1 - 24), px2 - (sx1 - 30), 3), dtype=np.uint8)
                # Bright textured spell icon (ready state).
                img[sy1:sy2, sx1:sx2] = rng.integers(110, 220, size=(sy2 - sy1, sx2 - sx1, 3), dtype=np.uint8)
                # Green ult pip (BGR=(30, 220, 30)) when ready, dark gray when unready.
                img[py1:py2, px1:px2] = (30, 220, 30) if ult_on else (35, 35, 35)
        return img

    class _StubMatcher:
        def __init__(self) -> None:
            self.spell: Optional[str] = "Flicker"

        def match(self, crop_bgr: np.ndarray, *, on_cooldown: bool = False) -> SpellMatch:
            if self.spell is None:
                return SpellMatch(None, None, 0.10, 0.0)
            return SpellMatch(self.spell, None, 0.90, 0.30)

        def estimate_remaining_fraction(self, *args, **kwargs):
            return None

    # 1. Five covered cards simultaneously (e.g. half-screen broadcast overlay covering all 5 blue cards)
    #    must mark ALL 10 slots occluded even when sim_spell_drops == 0 and sim_ult_drops == 1.
    #    Keep blue ult pips off so covering blue[0..4] triggers sim_occluded >= 5 without sim_ult_drops >= 4.
    base = _make_hud_frame(blue_ult_on=False, red_ult_on=True)
    stub = _StubMatcher()
    tr = MatchSpellTracker(prof, matcher=stub)
    # 4 agreeing live frames spanning >=3s lock card identity refs for all 10 slots (T-0162).
    for t in (10.0, 11.0, 12.0, 13.0):
        rds, _ = tr.process_frame(base, scene="IN_GAME", vod_time_s=t, game_clock_s=100.0 + t)
        assert all(not r.occluded for r in rds)
    assert len(tr._card_portrait_refs) == 10

    five_cov = base.copy()
    boxes = get_player_strip_boxes(prof, 1920, 1080)
    # Cover all 5 blue cards with a flat broadcast panel while dropping red[0] ult pip (1 ult drop only).
    b_p0 = boxes["blue_ult_pips"][0]
    b_s4 = boxes["blue_spell_icons"][4]
    five_cov[b_p0[1] - 30 : b_s4[3] + 20, 0 : b_s4[2] + 40] = (235, 220, 190)
    r_p0 = boxes["red_ult_pips"][0]
    five_cov[r_p0[1] : r_p0[3], r_p0[0] : r_p0[2]] = (35, 35, 35)
    rds_five, evs_five = tr.process_frame(five_cov, scene="IN_GAME", vod_time_s=14.0, game_clock_s=114.0)
    assert all(r.occluded for r in rds_five), "5 covered cards must occlude all 10 slots"
    assert evs_five == []

    # Opposite case: only 1 blue card covered -> blue[0] occluded, unoccluded red[0] stays visible.
    one_cov = base.copy()
    b_s0 = boxes["blue_spell_icons"][0]
    one_cov[b_p0[1] - 20 : b_s0[3] + 10, 0 : b_s0[2] + 35] = (235, 220, 190)
    rds_one, _ = tr.process_frame(one_cov, scene="IN_GAME", vod_time_s=15.0, game_clock_s=115.0)
    by_one = {(r.side, r.slot): r for r in rds_one}
    assert by_one[("blue", 0)].occluded is True
    assert by_one[("red", 0)].occluded is False

    # 2. Card identity ref is learned ONLY when the card is live (ult_ready or matched spell).
    #    4 identical high-texture non-live banner frames spanning >=3s (ult_ready=False, matcher returns None)
    #    must NOT lock _card_portrait_refs; when the real live card appears next, it stays visible.
    banner = _make_hud_frame(blue_ult_on=False, red_ult_on=False)
    live_card = _make_hud_frame(blue_ult_on=True, red_ult_on=True)
    stub2 = _StubMatcher()
    tr2 = MatchSpellTracker(prof, matcher=stub2)
    stub2.spell = None
    for t in (1.0, 2.0, 3.0, 4.0):
        tr2.process_frame(banner, scene="IN_GAME", vod_time_s=t, game_clock_s=60.0 + t)
    assert ("blue", 0) not in tr2._card_portrait_refs

    stub2.spell = "Flicker"
    for t in (5.0, 6.0, 7.0, 8.0):
        rds_live, _ = tr2.process_frame(live_card, scene="IN_GAME", vod_time_s=t, game_clock_s=60.0 + t)
        by_live = {(r.side, r.slot): r for r in rds_live}
        assert by_live[("blue", 0)].occluded is False
    assert ("blue", 0) in tr2._card_portrait_refs


def _make_textured_card_frame(prof, seed: int) -> np.ndarray:
    from draftvision.detectors.spells import get_player_strip_boxes

    rng = np.random.default_rng(seed)
    img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    boxes = get_player_strip_boxes(prof, 1920, 1080)
    for side in ("blue", "red"):
        for slot in range(5):
            px1, py1, px2, py2 = boxes[f"{side}_ult_pips"][slot]
            sx1, sy1, sx2, sy2 = boxes[f"{side}_spell_icons"][slot]
            cx1 = max(0, min(px1, sx1) - 80)
            cx2 = min(1920, max(px2, sx2) + 80)
            cy1 = max(0, min(py1, sy1) - 35)
            cy2 = min(1080, max(py2, sy2) + 45)
            img[cy1:cy2, cx1:cx2] = rng.integers(50, 210, size=(cy2 - cy1, cx2 - cx1, 3), dtype=np.uint8)
            img[py1:py2, px1:px2] = (30, 230, 30)
            img[sy1:sy2, sx1:sx2] = (180, 190, 200)
    return img


def test_t0168_card_reference_requires_min_frames_even_when_time_span_is_met():
    """T-0162/T-0168: 2 sparse agreeing frames spanning >=3s must NOT lock a card reference; 4 agreeing frames do."""
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    frame = _make_textured_card_frame(prof, seed=1681)
    tr = MatchSpellTracker(prof, seeded_spells={("blue", 0): "Flicker"})

    # 2 frames spaced 4.0s apart: satisfies min_span_s (4.0 >= 3.0) but NOT min_frames (2 < 4).
    for t in (10.0, 14.0):
        tr.process_frame(frame, scene="IN_GAME", vod_time_s=t, game_clock_s=100.0 + t)
    assert ("blue", 0) not in tr._card_portrait_refs

    # 3rd frame (cnt=3 < 4) still must not lock.
    tr.process_frame(frame, scene="IN_GAME", vod_time_s=15.0, game_clock_s=115.0)
    assert ("blue", 0) not in tr._card_portrait_refs

    # Opposite case: 4th agreeing frame (cnt=4 >= 4 and span=6.0 >= 3.0) locks cleanly.
    tr.process_frame(frame, scene="IN_GAME", vod_time_s=16.0, game_clock_s=116.0)
    assert ("blue", 0) in tr._card_portrait_refs


def test_t0168_card_reference_requires_min_span_even_when_frame_count_is_met():
    """T-0162/T-0168: 5 agreeing frames within 1.2s (<3.0s span) must NOT lock a card reference; >=3.0s span does."""
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    frame = _make_textured_card_frame(prof, seed=1682)
    tr = MatchSpellTracker(prof, seeded_spells={("blue", 0): "Flicker"})

    # 5 frames spanning only 1.2s: satisfies min_frames (5 >= 4) but NOT min_span_s (1.2 < 3.0).
    for t in (10.0, 10.3, 10.6, 10.9, 11.2):
        tr.process_frame(frame, scene="IN_GAME", vod_time_s=t, game_clock_s=100.0 + t)
    assert ("blue", 0) not in tr._card_portrait_refs

    # Opposite case: once the same card holds past 3.0s span (t=13.2), reference locks cleanly.
    tr.process_frame(frame, scene="IN_GAME", vod_time_s=13.2, game_clock_s=113.2)
    assert ("blue", 0) in tr._card_portrait_refs
