"""Behavior and live-frame tests for 10-hero minimap tracking and 18-turret watcher (T-0092)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.detectors.minimap import (
    TURRET_ANCHORS,
    MinimapHeroTracker,
    MinimapTrackPoint,
    TurretWatcher,
    classify_map_zone,
    compute_spatial_analytics,
    detect_turret_standing,
    save_minimap_tracks_to_db,
)
from draftvision.events import VodEvent
from draftvision.profiles import load_profile
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
HEROES_DIR = REPO_ROOT / "data" / "assets" / "heroes"
M6_FRAME = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_720s.png"
MPL_ALL18_FRAME = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10200.png"


def test_turret_anchors_zone_classification_and_debounced_destruction() -> None:
    assert len(TURRET_ANCHORS) == 18
    assert sum(1 for a in TURRET_ANCHORS if a.owner_side == "blue") == 9
    assert sum(1 for a in TURRET_ANCHORS if a.owner_side == "red") == 9

    assert classify_map_zone(0.08, 0.92) == "blue_base"
    assert classify_map_zone(0.92, 0.08) == "red_base"
    assert classify_map_zone(0.35, 0.33) == "turtle_pit"
    assert classify_map_zone(0.65, 0.67) == "lord_pit"
    assert classify_map_zone(0.05, 0.40) == "top_lane"
    assert classify_map_zone(0.95, 0.60) == "bot_lane"
    assert classify_map_zone(0.50, 0.50) == "mid_lane"

    # Synthetic 300x300 minimap with Blue top outer turret standing (cyan-blue).
    anchor = TURRET_ANCHORS[0]  # blue_top_outer
    mm = np.full((300, 300, 3), (60, 75, 50), dtype=np.uint8)
    cx, cy = int(round(anchor.x * 300)), int(round(anchor.y * 300))
    cv2.circle(mm, (cx, cy), 6, (230, 190, 20), -1)  # bright cyan-blue in BGR

    assert detect_turret_standing(mm, anchor, game_clock_s=400.0)[0] is True

    watcher = TurretWatcher(anchors=(anchor,), destroy_confirm_frames=3, alive_confirm_frames=2)
    # 1. Confirm alive across alive_confirm_frames first.
    assert watcher.update(mm, scene="IN_GAME", is_valid=True, vod_time_s=10.0, game_clock_s=399.0) == []
    assert watcher.update(mm, scene="IN_GAME", is_valid=True, vod_time_s=11.0, game_clock_s=400.0) == []
    assert watcher.state[anchor.turret_id] == "standing"

    # 2. Remove turret, but pass a hero directly on top of it -> must hold state, NOT destroy!
    mm_gone = np.full((300, 300, 3), (60, 75, 50), dtype=np.uint8)
    for t in (401.0, 402.0, 403.0, 404.0):
        assert watcher.update(
            mm_gone, scene="IN_GAME", is_valid=True, vod_time_s=t, game_clock_s=t,
            hero_positions=[(anchor.x, anchor.y)],
        ) == []
    assert watcher.alive[anchor.turret_id] is True

    # 3. Hero leaves and turret stays missing for 3 frames -> emits TURRET_DESTROYED with side='red' (taker!).
    assert watcher.update(mm_gone, scene="IN_GAME", is_valid=True, vod_time_s=405.0, game_clock_s=405.0) == []
    assert watcher.update(mm_gone, scene="IN_GAME", is_valid=True, vod_time_s=406.0, game_clock_s=406.0) == []
    evs = watcher.update(mm_gone, scene="IN_GAME", is_valid=True, vod_time_s=407.0, game_clock_s=407.0)
    assert len(evs) == 1
    assert evs[0].event_type == "TURRET_DESTROYED"
    assert evs[0].side == "red"
    assert evs[0].payload["owner_side"] == "blue" and evs[0].payload["side_role"] == "taker"
    assert watcher.standing_count("blue") == 0


def test_minimap_visibility_states_analytics_and_sqlite_persistence() -> None:
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    tracker = MinimapHeroTracker(
        prof,
        HEROES_DIR,
        blue_heroes=["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"],
        red_heroes=["Irithel", "Khaleed", "Yve", "Alpha", "Edith"],
    )

    # Non-valid REPLAY frame produces occluded tracks with NULL coords.
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    pts_occ, _ = tracker.process_frame(blank, scene="REPLAY", is_valid=False, vod_time_s=10.0, game_clock_s=None)
    assert len(pts_occ) == 10
    assert all(p.visibility == "occluded" and p.x is None and p.y is None for p in pts_occ)

    # Dead slot produces dead visibility with NULL x, y; never-seen live slot produces unknown.
    pts_live, _ = tracker.process_frame(
        blank, scene="IN_GAME", is_valid=True, vod_time_s=12.0, game_clock_s=100.0,
        dead_slots={("blue", 0)},
    )
    b0 = next(p for p in pts_live if p.side == "blue" and p.slot == 0)
    b1 = next(p for p in pts_live if p.side == "blue" and p.slot == 1)
    assert b0.visibility == "dead" and b0.x is None and b0.y is None
    assert b1.visibility == "unknown" and b1.x is None and b1.y is None

    # Analytics + SQLite persistence round-trip with visible + fog_last_seen + dead + occluded!
    sample_tracks = [
        MinimapTrackPoint(10000, 10.0, 110.0, "blue", 3, "Hayabusa", 0.34, 0.32, "visible", 110.0, 0.94, "turtle_pit"),
        MinimapTrackPoint(11000, 11.0, 111.0, "blue", 3, "Hayabusa", 0.34, 0.32, "fog_last_seen", 110.0, None, "turtle_pit"),
        MinimapTrackPoint(10000, 10.0, 110.0, "red", 3, "Alpha", 0.36, 0.34, "visible", 110.0, 0.91, "turtle_pit"),
        b0,
        pts_occ[0],
    ]
    turtle_ev = VodEvent("TURTLE_TAKEN", 120.0, 20.0, side="blue", confidence=0.95, dedup_key="turtle_taken:blue:1")
    analytics = compute_spatial_analytics(
        sample_tracks,
        objective_events=[turtle_ev],
        pit_observations=[(115.0, "turtle", (0.35, 0.33))],
        grid_size=16,
    )
    assert analytics["players"]["blue_3"]["roam_share"] == 1.0
    assert analytics["objective_setups"][0]["blue_setup_heroes"] == 1
    assert analytics["objective_setups"][0]["red_setup_heroes"] == 1
    # T-0128: without an observed pit the setup counts are NULL, not zero.
    blind = compute_spatial_analytics(sample_tracks, objective_events=[turtle_ev], grid_size=16)
    assert blind["objective_setups"][0]["blue_setup_heroes"] is None
    assert blind["objective_setups"][0]["red_setup_heroes"] is None
    assert blind["objective_setups"][0]["pit"] is None

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'm6_world')")
    n = save_minimap_tracks_to_db(conn, "m1", sample_tracks)
    assert n == len(sample_tracks)
    assert conn.execute("SELECT COUNT(*) FROM vod_minimap_tracks WHERE match_id='m1'").fetchone()[0] == len(sample_tracks)
    conn.close()


@pytest.mark.local
def test_live_m6_hero_tracking_and_mpl_all18_turret_detection() -> None:
    from tests._local import require_local_paths

    require_local_paths(HEROES_DIR, M6_FRAME, MPL_ALL18_FRAME)
    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    m6_im = cv2.imread(str(M6_FRAME), cv2.IMREAD_COLOR)
    assert m6_im is not None
    tracker = MinimapHeroTracker(
        m6_prof,
        HEROES_DIR,
        blue_heroes=["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"],
        red_heroes=["Irithel", "Khaleed", "Yve", "Alpha", "Edith"],
    )
    # Granger (blue[0]) is dead at 06:12 in M6 GF Game 5 (17s respawn timer on HUD).
    pts, _ = tracker.process_frame(
        m6_im, scene="IN_GAME", is_valid=True, vod_time_s=720.0, game_clock_s=372.0,
        dead_slots={("blue", 0)},
    )
    by_hero = {p.hero: p for p in pts}
    assert by_hero["Granger"].visibility == "dead"
    # T-0127: Zhuxin is NOT on the minimap at 720s (previously a phantom terrain match at 0.82); Irithel IS visible!
    assert by_hero["Zhuxin"].visibility == "unknown"
    for expected_visible in ("Carmilla", "Hayabusa", "Hilda", "Irithel", "Khaleed", "Yve", "Edith"):
        assert by_hero[expected_visible].visibility == "visible", f"{expected_visible}: {by_hero[expected_visible]}"
        assert by_hero[expected_visible].confidence >= 0.72

    # MPL ID S16 GF 01:20 (all 18 turrets alive, outer 6 wearing gold shields): >= 16/18 cleanly detected standing!
    mpl_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    mpl_im = cv2.imread(str(MPL_ALL18_FRAME), cv2.IMREAD_COLOR)
    assert mpl_im is not None
    x1, y1, x2, y2 = mpl_prof.get("spatial", "minimap").to_pixels(mpl_im.shape[1], mpl_im.shape[0])
    mm = mpl_im[y1:y2, x1:x2]
    standing = sum(1 for a in TURRET_ANCHORS if detect_turret_standing(mm, a, game_clock_s=80.0)[0])
    assert standing >= 16, f"Expected >=16/18 turrets standing at 01:20, got {standing}"


@pytest.mark.local
def test_phase2_skin_exact_hud_portraits_and_live_hud_death_detection():
    """Phase 2: HUD portrait circle death detection + skin-exact minimap tracking with zero base hero assets."""
    from draftvision.detectors.minimap import inspect_hud_portraits
    from tests._local import require_local_paths

    require_local_paths(M6_FRAME, MPL_ALL18_FRAME)

    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    m6_im = cv2.imread(str(M6_FRAME), cv2.IMREAD_COLOR)
    dead_m6, alive_m6 = inspect_hud_portraits(m6_im, m6_prof)
    assert dead_m6 == {("blue", 0)}
    assert len(alive_m6) == 9

    mpl_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    mpl_im = cv2.imread(str(MPL_ALL18_FRAME), cv2.IMREAD_COLOR)
    dead_mpl, alive_mpl = inspect_hud_portraits(mpl_im, mpl_prof)
    assert dead_mpl == {("red", 3)}
    assert len(alive_mpl) == 9

    # Track M6 720s with NO hero roster (skin-exact HUD portraits ONLY!) -> detects blue[0] dead AND tracks
    # Kelra (red[0], skinned Irithel) and Aran (blue[4], skinned Granger) cleanly!
    tracker = MinimapHeroTracker(m6_prof, "/nonexistent_heroes_dir")
    pts, _ = tracker.process_frame(
        m6_im, scene="IN_GAME", is_valid=True, vod_time_s=720.0, game_clock_s=372.0
    )
    by_key = {(p.side, p.slot): p for p in pts}
    assert by_key[("blue", 0)].visibility == "dead"
    assert by_key[("blue", 2)].visibility == "unknown"  # Zhuxin not on minimap (no terrain phantom!)
    assert by_key[("blue", 4)].visibility == "visible"
    assert by_key[("red", 0)].visibility == "visible"
    assert sum(1 for p in pts if p.visibility == "visible") >= 5


def test_t0127_jungles_rerun_preservation_midgame_turrets_swapped_roster_and_zero_phantoms() -> None:
    """T-0127: correct jungle zones, reruns keep visible over occluded, mid-game turrets, zero phantoms, swapped roster rejected."""
    # 1. Jungle zones split along river diagonal (y > x = blue_jungle, y < x = red_jungle).
    assert classify_map_zone(0.25, 0.51) == "blue_jungle"
    assert classify_map_zone(0.46, 0.78) == "blue_jungle"
    assert classify_map_zone(0.53, 0.21) == "red_jungle"
    assert classify_map_zone(0.76, 0.48) == "red_jungle"

    # 2. DB reruns must never overwrite a `visible` row with `occluded`/`unknown`/`fog_last_seen`.
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_rerun', 'm6_world')")
    vis_pt = MinimapTrackPoint(10000, 10.0, 100.0, "blue", 1, "Carmilla", 0.42, 0.55, "visible", 100.0, 0.91, "blue_jungle")
    occ_pt = MinimapTrackPoint(10000, 10.0, None, "blue", 1, "Carmilla", None, None, "occluded", None, None, None)
    save_minimap_tracks_to_db(conn, "m_rerun", [vis_pt])
    save_minimap_tracks_to_db(conn, "m_rerun", [occ_pt])
    row = conn.execute(
        "SELECT visibility, x, y, confidence FROM vod_minimap_tracks WHERE match_id='m_rerun' AND frame_idx=10000"
    ).fetchone()
    assert (row["visibility"], row["x"], row["y"], row["confidence"]) == ("visible", 0.42, 0.55, 0.91)
    conn.close()


@pytest.mark.local
def test_t0127_real_frames_midgame_turrets_swapped_roster_and_zero_phantoms() -> None:
    """T-0127 local real-frame checks: mid-game turrets, swapped-side roster rejection, and zero phantoms."""
    from tests._local import require_local_paths

    mpl_11200 = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_11200.png"
    m6_1200 = REPO_ROOT / "outputs" / "calibrate_m6_postgame" / "frame_1200s.png"
    require_local_paths(mpl_11200, MPL_ALL18_FRAME, m6_1200, HEROES_DIR)

    # 3. Mid-game start reports accurate standing/destroyed counts with ZERO invented TURRET_DESTROYED events.
    mpl_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    im = cv2.imread(str(mpl_11200), cv2.IMREAD_COLOR)
    tr = MinimapHeroTracker(mpl_prof, HEROES_DIR)
    emitted = []
    for k in range(5):
        _, evs = tr.process_frame(im, scene="IN_GAME", is_valid=True, vod_time_s=float(11200 + k), game_clock_s=float(1080 + k))
        emitted.extend(evs)
    assert emitted == []
    assert 9 - tr.turrets.standing_count("red") == 3
    assert 9 - tr.turrets.standing_count("blue") == 7

    # 4. Swapped-side explicit roster is rejected on MPL GF 10200 (0 wrong-side detections).
    im_all18 = cv2.imread(str(MPL_ALL18_FRAME), cv2.IMREAD_COLOR)
    swapped = MinimapHeroTracker(
        mpl_prof,
        HEROES_DIR,
        blue_heroes=["Yu Zhong", "Hayabusa", "Kimmy", "Khaleed", "Granger"],
        red_heroes=["Uranus", "Lancelot", "Pharsa", "Grock", "Harith"],
    )
    pts, _ = swapped.process_frame(im_all18, scene="IN_GAME", is_valid=True, vod_time_s=10200.0, game_clock_s=80.0)
    assert sum(1 for p in pts if p.visibility == "visible") == 0

    # 5. Real M6 1200s frame that previously produced phantom terrain matches: 0 phantoms!
    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    im12 = cv2.imread(str(m6_1200), cv2.IMREAD_COLOR)
    tr12 = MinimapHeroTracker(
        m6_prof,
        HEROES_DIR,
        blue_heroes=["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"],
        red_heroes=["Irithel", "Khaleed", "Yve", "Alpha", "Edith"],
    )
    pts12, _ = tr12.process_frame(im12, scene="IN_GAME", is_valid=True, vod_time_s=1200.0, game_clock_s=852.0)
    by_h = {p.hero: p for p in pts12}
    # Previously phantom Carmilla at (0.122, 0.595) and phantom Zhuxin at (0.610, 0.607): neither may appear there!
    assert not (by_h["Zhuxin"].visibility == "visible" and by_h["Zhuxin"].x is not None and by_h["Zhuxin"].x > 0.50)
    assert not (by_h["Carmilla"].visibility == "visible" and by_h["Carmilla"].y is not None and by_h["Carmilla"].y < 0.65)


@pytest.mark.local
def test_unseen_heroes_reported_and_pit_read_from_icons() -> None:
    from tests._local import require_local_paths

    require_local_paths(M6_FRAME, HEROES_DIR)
    tracker = MinimapHeroTracker(
        load_profile(REPO_ROOT / "profiles" / "m6_world.yaml"),
        HEROES_DIR,
        blue_heroes=["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"],
        red_heroes=["Irithel", "Khaleed", "Yve", "Alpha", "Edith"],
    )
    assert len(tracker.unseen_heroes()) == 10
    pts, _ = tracker.process_frame(
        cv2.imread(str(M6_FRAME)), scene="IN_GAME", is_valid=True, vod_time_s=720.0, game_clock_s=372.0
    )
    seen = {p.hero for p in pts if p.visibility == "visible"}
    unseen = set(tracker.unseen_heroes())
    assert unseen and seen.isdisjoint(unseen)

    turtle_ev = VodEvent("TURTLE_TAKEN", 400.0, 20.0, side="blue", confidence=0.9, dedup_key="t1")
    tracks = [
        MinimapTrackPoint(1, 10.0, 390.0, "blue", 0, "Granger", 0.36, 0.34, "visible", 390.0, 0.9, "turtle_pit"),
        MinimapTrackPoint(1, 10.0, 390.0, "red", 0, "Irithel", 0.66, 0.66, "visible", 390.0, 0.9, "lord_pit"),
    ]
    with_pit = compute_spatial_analytics(
        tracks, objective_events=[turtle_ev], pit_observations=[(380.0, "turtle", (0.35, 0.33))]
    )
    setup = with_pit["objective_setups"][0]
    assert setup["pit"] == [0.35, 0.33]
    assert setup["blue_setup_heroes"] == 1 and setup["red_setup_heroes"] == 0
    without = compute_spatial_analytics(tracks, objective_events=[turtle_ev])
    assert without["objective_setups"][0]["blue_setup_heroes"] is None


def test_t0142_covered_turret_never_false_destroys_real_conf_and_split_parts_reconcile() -> None:
    """T-0142: covered standing turret emits 0 false losses, conf < 1.0, and split-run fallback rows reconcile cleanly."""
    import json
    from draftvision.events import rebuild_derived_events, save_events_to_db
    from draftvision.ocr.hud import HUDFrameReading, save_hud_frames_to_db
    from draftvision.pipeline import reconcile_turret_events_in_db

    # 1. Split-run reconciliation: Part 1 saves fallback minimap turret rows (no HUD turret read),
    # then Part 2 arrives with HUD turret counters -> reconciled to 1 enriched HUD row, NOT 2!
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_split', 'm6_world')")
    save_events_to_db(
        conn,
        "m_split",
        [
            VodEvent(
                "TURRET_DESTROYED",
                405.5,
                50.5,
                side="red",
                confidence=0.74,
                dedup_key="turret_destroyed:blue_bot_outer",
                payload={"turret_id": "blue_bot_outer", "owner_side": "blue", "lane": "bot", "tier": "outer"},
            )
        ],
    )
    hud_frames = [
        HUDFrameReading(
            i, float(i), "IN_GAME", True, 400.0 + i, 0.95, 3, 5, 0.95, 16000, 19000, 0.95,
            0, 0 if i < 3 else 1, 0.95, 1, 1, 0.95, 0, 0, 0.95,
        )
        for i in range(8)
    ]
    save_hud_frames_to_db(conn, "m_split", hud_frames)
    rebuild_derived_events(conn, "m_split")
    reconcile_turret_events_in_db(conn, "m_split", [])
    rows = conn.execute(
        "SELECT dedup_key, payload_json FROM vod_events WHERE match_id='m_split' AND event_type='TURRET_DESTROYED'"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "turret_destroyed:red:1"
    assert json.loads(rows[0][1])["turret_id"] == "blue_bot_outer"
    # Rebuilding HUD events again preserves the turret_id metadata from Part 1!
    rebuild_derived_events(conn, "m_split")
    rows2 = conn.execute(
        "SELECT dedup_key, payload_json FROM vod_events WHERE match_id='m_split' AND event_type='TURRET_DESTROYED'"
    ).fetchall()
    assert len(rows2) == 1 and json.loads(rows2[0][1])["turret_id"] == "blue_bot_outer"
    conn.close()


@pytest.mark.local
def test_t0142_real_m6_clip_covered_turret_never_false_destroys_and_real_conf() -> None:
    """T-0142 local clip check: covered standing turret emits 0 false losses and real losses use reading-derived conf."""
    from draftvision.video import stream_frames
    from tests._local import require_local_paths

    clip = REPO_ROOT / "outputs" / "clips" / "m6_g5_700_790.mp4"
    require_local_paths(clip, HEROES_DIR)

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    mt = MinimapHeroTracker(prof, HEROES_DIR)
    early_evs = []
    all_evs = []
    for f in stream_frames(str(clip), fps=2.0, start_s=0.0, duration_s=75.0):
        _, evs = mt.process_frame(
            f.image_bgr,
            vod_time_s=f.vod_time_s,
            scene="IN_GAME",
            is_valid=True,
            game_clock_s=355.0 + f.vod_time_s,
        )
        all_evs.extend(evs)
        if f.vod_time_s <= 35.0:
            early_evs.extend(evs)
    assert early_evs == [], f"False turret destruction while standing: {early_evs}"
    assert len(all_evs) == len({e.dedup_key for e in all_evs}), f"Duplicate turret loss: {all_evs}"
    assert len(all_evs) >= 2
    assert all(ev.confidence is not None and 0.0 < ev.confidence < 1.0 for ev in all_evs)


def test_t0151_turret_watcher_destroyed_prior_seed_alive_and_order_safe_reconciliation() -> None:
    """T-0151: destroyed_prior never resurrects, seed_side_alive enables covered-start tracking, and
    reconcile_turret_events_in_db verifies exact turret_id/lane payloads and leaves lane NULL when order is ambiguous.
    """
    import json
    from draftvision.events import rebuild_derived_events
    from draftvision.ocr.hud import HUDFrameReading, save_hud_frames_to_db
    from draftvision.pipeline import reconcile_turret_events_in_db

    top_anchor = next(a for a in TURRET_ANCHORS if a.turret_id == "blue_top_outer")
    bot_anchor = next(a for a in TURRET_ANCHORS if a.turret_id == "blue_bot_outer")

    mm_empty = np.full((300, 300, 3), (60, 75, 50), dtype=np.uint8)
    mm_top_blip = mm_empty.copy()
    cx, cy = int(round(top_anchor.x * 300)), int(round(top_anchor.y * 300))
    cv2.circle(mm_top_blip, (cx, cy), 6, (230, 190, 20), -1)

    # 1. A turret already absent at start enters destroyed_prior and must NEVER resurrect on a later blip.
    watcher = TurretWatcher(anchors=(top_anchor,), destroy_confirm_frames=3, alive_confirm_frames=2)
    for k in range(3):
        assert watcher.update(mm_empty, scene="IN_GAME", is_valid=True, vod_time_s=float(k), game_clock_s=400.0 + k) == []
    assert watcher.state["blue_top_outer"] == "destroyed_prior"
    # Later blue minion/effect blip followed by empty frames must NOT emit a phantom TURRET_DESTROYED!
    for k in range(3, 6):
        assert watcher.update(mm_top_blip, scene="IN_GAME", is_valid=True, vod_time_s=float(k), game_clock_s=400.0 + k) == []
    for k in range(6, 12):
        assert watcher.update(mm_empty, scene="IN_GAME", is_valid=True, vod_time_s=float(k), game_clock_s=400.0 + k) == []
    assert watcher.state["blue_top_outer"] == "destroyed_prior"

    # 2. When HUD proves red_turrets == 0, seed_side_alive marks blue turrets standing so a covered-at-start
    # turret still emits TURRET_DESTROYED once empty for destroy_confirm_frames.
    seeded = TurretWatcher(anchors=(top_anchor, bot_anchor), destroy_confirm_frames=3, alive_confirm_frames=2)
    seeded.seed_side_alive("blue")
    assert seeded.state["blue_top_outer"] == "standing"
    emitted = []
    for k in range(3):
        emitted.extend(seeded.update(mm_empty, scene="IN_GAME", is_valid=True, vod_time_s=float(k), game_clock_s=402.0 + k))
    assert {e.payload["turret_id"] for e in emitted} == {"blue_top_outer", "blue_bot_outer"}

    def _make_two_close_hud_turrets_db(match_id: str):
        conn = open_db(":memory:")
        conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES (?, 'm6_world')", (match_id,))
        # red_turrets: 0 -> 1 at clk=403.0, 1 -> 2 at clk=406.0 (3 seconds apart, same cluster).
        frames = []
        for i in range(15):
            clk = 398.0 + i
            rt = 0 if clk < 403.0 else (1 if clk < 406.0 else 2)
            frames.append(
                HUDFrameReading(
                    i, float(i), "IN_GAME", True, clk, 0.95, 3, 5, 0.95, 16000, 19000, 0.95,
                    0, rt, 0.95, 1, 1, 0.95, 0, 0, 0.95,
                )
            )
        save_hud_frames_to_db(conn, match_id, frames)
        rebuild_derived_events(conn, match_id)
        return conn

    def _fetch_turret_payloads(conn, match_id: str):
        rows = conn.execute(
            """
            SELECT dedup_key, game_clock_s, payload_json
            FROM vod_events
            WHERE match_id = ? AND event_type = 'TURRET_DESTROYED'
            ORDER BY game_clock_s ASC, event_id ASC
            """,
            (match_id,),
        ).fetchall()
        return [(r[0], float(r[1]), json.loads(r[2])) for r in rows]

    # 3. Strictly ordered minimap detections (top at 403.5, bot at 406.5) bind exact payloads in chronological order.
    c_ok = _make_two_close_hud_turrets_db("m_ok")
    reconcile_turret_events_in_db(
        c_ok,
        "m_ok",
        [
            VodEvent(
                "TURRET_DESTROYED", 403.5, 48.5, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_top_outer",
                payload={"turret_id": "blue_top_outer", "owner_side": "blue", "lane": "top", "tier": "outer"},
            ),
            VodEvent(
                "TURRET_DESTROYED", 406.5, 51.5, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_bot_outer",
                payload={"turret_id": "blue_bot_outer", "owner_side": "blue", "lane": "bot", "tier": "outer"},
            ),
        ],
    )
    rows_ok = _fetch_turret_payloads(c_ok, "m_ok")
    assert [(k, clk, p.get("turret_id"), p.get("lane")) for k, clk, p in rows_ok] == [
        ("turret_destroyed:red:1", 403.0, "blue_top_outer", "top"),
        ("turret_destroyed:red:2", 406.0, "blue_bot_outer", "bot"),
    ]
    c_ok.close()

    # 4. Opposite case A: only bot outer observed (top missed) + phantom late blip must NOT swap bot onto red:1;
    # both rows leave turret_id and lane NULL because order cannot be known.
    c_one = _make_two_close_hud_turrets_db("m_one")
    reconcile_turret_events_in_db(
        c_one,
        "m_one",
        [
            VodEvent(
                "TURRET_DESTROYED", 406.5, 51.5, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_bot_outer",
                payload={"turret_id": "blue_bot_outer", "owner_side": "blue", "lane": "bot", "tier": "outer"},
            ),
        ],
    )
    rows_one = _fetch_turret_payloads(c_one, "m_one")
    assert [(k, clk, p.get("turret_id"), p.get("lane")) for k, clk, p in rows_one] == [
        ("turret_destroyed:red:1", 403.0, None, None),
        ("turret_destroyed:red:2", 406.0, None, None),
    ]
    c_one.close()

    # 5. Opposite case B: two minimap collapses observed at the exact same game clock -> order unknown -> lane NULL.
    c_tie = _make_two_close_hud_turrets_db("m_tie")
    reconcile_turret_events_in_db(
        c_tie,
        "m_tie",
        [
            VodEvent(
                "TURRET_DESTROYED", 406.0, 51.0, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_top_outer",
                payload={"turret_id": "blue_top_outer", "owner_side": "blue", "lane": "top", "tier": "outer"},
            ),
            VodEvent(
                "TURRET_DESTROYED", 406.0, 51.0, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_bot_outer",
                payload={"turret_id": "blue_bot_outer", "owner_side": "blue", "lane": "bot", "tier": "outer"},
            ),
        ],
    )
    rows_tie = _fetch_turret_payloads(c_tie, "m_tie")
    assert [(k, clk, p.get("turret_id"), p.get("lane")) for k, clk, p in rows_tie] == [
        ("turret_destroyed:red:1", 403.0, None, None),
        ("turret_destroyed:red:2", 406.0, None, None),
    ]
    c_tie.close()


def test_t0168_single_turret_with_ambiguous_minimap_candidates_leaves_lane_null():
    """T-0151/T-0168: a single HUD turret increment with 2 minimap candidates <1.5s apart in distance keeps lane NULL."""
    import json
    from draftvision.events import VodEvent, rebuild_derived_events
    from draftvision.ocr.hud import HUDFrameReading, save_hud_frames_to_db
    from draftvision.pipeline import reconcile_turret_events_in_db
    from draftvision.schema import open_db

    def _make_single_hud_turret_db(match_id: str):
        conn = open_db(":memory:")
        conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES (?, 'm6_world')", (match_id,))
        frames = []
        for i in range(12):
            clk = 296.0 + i
            rt = 0 if clk < 300.0 else 1
            frames.append(
                HUDFrameReading(
                    i, float(i), "IN_GAME", True, clk, 0.95, 2, 2, 0.95, 12000, 12000, 0.95,
                    0, rt, 0.95, 0, 0, 0.95, 0, 0, 0.95,
                )
            )
        save_hud_frames_to_db(conn, match_id, frames)
        rebuild_derived_events(conn, match_id)
        return conn

    # Ambiguous single cluster: HUD turret at 300.0; minimap top at 301.0 (dist 1.0) and bot at 302.0 (dist 2.0) -> gap 1.0 < 1.5 -> NULL!
    c_amb = _make_single_hud_turret_db("m_single_amb")
    reconcile_turret_events_in_db(
        c_amb,
        "m_single_amb",
        [
            VodEvent(
                "TURRET_DESTROYED", 301.0, 50.0, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_top_outer",
                payload={"turret_id": "blue_top_outer", "owner_side": "blue", "lane": "top", "tier": "outer"},
            ),
            VodEvent(
                "TURRET_DESTROYED", 302.0, 51.0, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_bot_outer",
                payload={"turret_id": "blue_bot_outer", "owner_side": "blue", "lane": "bot", "tier": "outer"},
            ),
        ],
    )
    row_amb = c_amb.execute(
        "SELECT payload_json FROM vod_events WHERE match_id='m_single_amb' AND event_type='TURRET_DESTROYED'"
    ).fetchone()
    pay_amb = json.loads(row_amb[0])
    assert pay_amb.get("turret_id") is None and pay_amb.get("lane") is None
    c_amb.close()

    # Opposite case: clear winner (dist 0.5 vs dist 3.0 -> gap 2.5 >= 1.5) binds exact lane.
    c_clear = _make_single_hud_turret_db("m_single_clear")
    reconcile_turret_events_in_db(
        c_clear,
        "m_single_clear",
        [
            VodEvent(
                "TURRET_DESTROYED", 300.5, 49.5, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_top_outer",
                payload={"turret_id": "blue_top_outer", "owner_side": "blue", "lane": "top", "tier": "outer"},
            ),
            VodEvent(
                "TURRET_DESTROYED", 303.0, 52.0, side="red", confidence=0.80,
                dedup_key="turret_destroyed:blue_bot_outer",
                payload={"turret_id": "blue_bot_outer", "owner_side": "blue", "lane": "bot", "tier": "outer"},
            ),
        ],
    )
    row_clr = c_clear.execute(
        "SELECT payload_json FROM vod_events WHERE match_id='m_single_clear' AND event_type='TURRET_DESTROYED'"
    ).fetchone()
    pay_clr = json.loads(row_clr[0])
    assert pay_clr.get("turret_id") == "blue_top_outer" and pay_clr.get("lane") == "top"
    c_clear.close()
