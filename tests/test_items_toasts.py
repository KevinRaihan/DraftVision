"""Item toast tests (T-0126): enlarged/moving pop-ups, unresolved counts, one row per toast, neutral action."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.detectors.items import (
    ItemCatalogIndex,
    ItemTemplateMatcher,
    MatchItemToastDetector,
    PlayerInventoryTracker,
    SlotMatch,
    get_item_toast_boxes,
    save_item_purchases_to_db,
)
from draftvision.profiles import load_profile
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
M6_1200 = REPO_ROOT / "outputs" / "calibrate_m6_postgame" / "frame_1200s.png"
M6_780 = REPO_ROOT / "outputs" / "item_scan" / "m6_780s.png"
M6_840 = REPO_ROOT / "outputs" / "item_keyframes" / "m6_840.jpg"
GF_10200 = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10200.png"

HAVE_FRAMES = all(p.exists() for p in (M6_1200, M6_780, M6_840, GF_10200))
HAVE_ASSETS = (REPO_ROOT / "data" / "assets" / "items").exists() and (REPO_ROOT / "data" / "catalog" / "catalog.json").exists()


def _detector():
    catalog = ItemCatalogIndex.from_catalog_json(REPO_ROOT / "data" / "catalog" / "catalog.json")
    matcher = ItemTemplateMatcher(REPO_ROOT / "data" / "assets" / "items", catalog, size=32)
    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    return MatchItemToastDetector(profile, matcher), profile, matcher


def _paste(base: np.ndarray, source: np.ndarray, profile, side: str, slot: int) -> np.ndarray:
    boxes = get_item_toast_boxes(profile, 1920, 1080)
    b = boxes[f"item_toast_{side}_slots"][slot]
    out = base.copy()
    out[b[1]:b[3], b[0]:b[2]] = source[b[1]:b[3], b[0]:b[2]]
    return out


@pytest.mark.skipif(not (HAVE_FRAMES and HAVE_ASSETS), reason="real frames or item assets missing")
def test_enlarged_popup_identified_by_zoomed_search():
    _, profile, matcher = _detector()
    frame = cv2.imread(str(GF_10200))
    gf_profile = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    gf_matcher = matcher
    boxes = get_item_toast_boxes(gf_profile, 1920, 1080)
    box = boxes["item_toast_blue_slots"][4]
    result: SlotMatch = gf_matcher.match_slot_with_offsets(frame, box, 4, min_score=0.68, min_margin=0.04)
    assert result.item_name == "Magic Boots"


@pytest.mark.skipif(not (HAVE_FRAMES and HAVE_ASSETS), reason="real frames or item assets missing")
def test_unidentifiable_toast_counted_once_and_quiet_frames_not_counted():
    detector, profile, _ = _detector()
    base = cv2.imread(str(M6_1200))
    toast_src = cv2.imread(str(M6_840))
    for i in range(6):
        detector.scan_frame(base, scene="IN_GAME", is_valid=True, vod_time_s=float(i), game_clock_s=float(600 + i))
    assert detector.unresolved_toast_count == 0
    pasted = _paste(base, toast_src, profile, "blue", 1)
    for i in range(6):
        events = detector.scan_frame(pasted, scene="IN_GAME", is_valid=True, vod_time_s=float(10 + i), game_clock_s=float(610 + i))
        assert events == []
    assert detector.unresolved_toast_count == 1
    for i in range(4):
        detector.scan_frame(base, scene="IN_GAME", is_valid=True, vod_time_s=float(20 + i), game_clock_s=float(620 + i))
    assert detector.unresolved_toast_count == 1


@pytest.mark.skipif(not (HAVE_FRAMES and HAVE_ASSETS), reason="real frames or item assets missing")
def test_identified_toast_emits_event_and_is_not_counted_unresolved():
    detector, profile, _ = _detector()
    base = cv2.imread(str(M6_1200))
    toast_src = cv2.imread(str(M6_780))
    for i in range(6):
        detector.scan_frame(base, scene="IN_GAME", is_valid=True, vod_time_s=float(i), game_clock_s=float(600 + i))
    pasted = _paste(base, toast_src, profile, "blue", 0)
    emitted = []
    for i in range(6):
        emitted.extend(detector.scan_frame(pasted, scene="IN_GAME", is_valid=True, vod_time_s=float(10 + i), game_clock_s=float(610 + i)))
    assert len(emitted) == 1
    assert emitted[0].item_name == "Malefic Roar"
    assert detector.unresolved_toast_count == 0


def test_toast_action_is_neutral_until_inventory_says_otherwise():
    catalog = ItemCatalogIndex.from_catalog_json(REPO_ROOT / "data" / "catalog" / "catalog.json")
    tracker = PlayerInventoryTracker("blue", 0, catalog)
    # 3203 Antique... use an item with components: Glowing Wand 3105 builds from components.
    wand = 3105
    assert catalog.by_id[wand].components
    ev = tracker.observe_toast(wand, game_clock_s=100.0, vod_time_s=100.0, confidence=0.9)
    assert ev is not None and ev.action == "unknown"
    # Tier-1 component-less item is a plain buy.
    tier1 = next(i for i in catalog.by_id.values() if not i.components and i.tier == 1)
    ev2 = tracker.observe_toast(tier1.equip_id, game_clock_s=110.0, vod_time_s=110.0, confidence=0.9)
    assert ev2 is not None and ev2.action == "bought"
    # Grid later shows the component consumed into the wand: the toast becomes an upgrade in place.
    comp = next(iter(catalog.by_id[wand].components))
    tracker.confirmed[comp] = 1
    grid = [SlotMatch(0, wand, catalog.by_id[wand].name, catalog.by_id[wand].tier, 0.9, False)]
    tracker.observe_grid(grid, game_clock_s=120.0, vod_time_s=120.0)
    tracker.observe_grid(grid, game_clock_s=121.0, vod_time_s=121.0)
    assert ev.action == "upgraded"
    assert ev.source == "reconciled"


def test_overlapping_windows_store_one_row_and_corrections_replace():
    catalog = ItemCatalogIndex.from_catalog_json(REPO_ROOT / "data" / "catalog" / "catalog.json")

    def toast(clock, equip, conf=0.85):
        t = PlayerInventoryTracker("blue", 0, catalog)
        return t.observe_toast(equip, game_clock_s=float(clock), vod_time_s=float(clock), confidence=conf)

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches(match_id) VALUES ('m')")
    save_item_purchases_to_db(conn, "m", [toast(298, 3207)], vod_span=(290.0, 310.0))
    save_item_purchases_to_db(conn, "m", [toast(300, 3207)], vod_span=(300.0, 320.0))
    rows = [tuple(r) for r in conn.execute("SELECT item_name, game_clock_s FROM vod_item_purchases WHERE match_id='m'").fetchall()]
    assert len(rows) == 1 and rows[0][1] == 298.0

    conn.execute("DELETE FROM vod_item_purchases")
    save_item_purchases_to_db(conn, "m", [toast(300, 2303, 0.7)], vod_span=(290.0, 320.0))
    save_item_purchases_to_db(conn, "m", [toast(300, 3412, 0.95)], vod_span=(290.0, 320.0))
    rows = [tuple(r) for r in conn.execute("SELECT item_name, confidence FROM vod_item_purchases WHERE match_id='m'").fetchall()]
    assert rows == [("Flame Hunter's Warrior Boots", 0.95)]
    conn.close()


def test_same_key_later_run_keeps_earlier_clock_and_best_confidence():
    catalog = ItemCatalogIndex.from_catalog_json(REPO_ROOT / "data" / "catalog" / "catalog.json")

    def toast(clock, conf):
        t = PlayerInventoryTracker("blue", 0, catalog)
        return t.observe_toast(3207, game_clock_s=float(clock), vod_time_s=float(clock), confidence=conf)

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches(match_id) VALUES ('m')")
    save_item_purchases_to_db(conn, "m", [toast(310, 0.9)])
    save_item_purchases_to_db(conn, "m", [toast(302, 0.8)])
    rows = [tuple(r) for r in conn.execute("SELECT game_clock_s, confidence FROM vod_item_purchases WHERE match_id='m'").fetchall()]
    assert rows == [(302.0, 0.9)]
    conn.close()


def test_t0146_empty_item_rerun_clears_stale_rows_in_window(tmp_path, monkeypatch):
    """analyze_match with 0 detected items must still clear stale item rows inside its vod_span (T-0146)."""
    import json
    import cv2
    import numpy as np
    from draftvision import pipeline
    from draftvision.scene import SceneObservation
    from draftvision.schema import open_db
    from draftvision.video import Frame

    repo_root = Path(__file__).resolve().parents[1]
    profile_path = repo_root / "profiles" / "m6_world.yaml"
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "heroes": [],
                "items": [{"equip_id": 3207, "name": "Immortality", "tier": 3, "recipe": []}],
            }
        )
    )
    items_dir = tmp_path / "items"
    items_dir.mkdir()
    cv2.imwrite(str(items_dir / "3207.png"), np.full((32, 32, 3), 128, dtype=np.uint8))

    db_path = tmp_path / "rerun_items.db"
    conn = open_db(db_path)
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m', 'm6_world')")
    conn.execute(
        "INSERT INTO vod_item_purchases (match_id, side, hud_slot, equip_id, item_name, action, source, game_clock_s, vod_time_s, confidence, dedup_key) "
        "VALUES ('m', 'blue', 0, 3207, 'Immortality', 'bought', 'toast', 668.0, 4.0, 0.7, 'old-wrong-in-window')"
    )
    conn.execute(
        "INSERT INTO vod_item_purchases (match_id, side, hud_slot, equip_id, item_name, action, source, game_clock_s, vod_time_s, confidence, dedup_key) "
        "VALUES ('m', 'blue', 0, 3207, 'Immortality', 'bought', 'toast', 690.0, 20.0, 0.9, 'keep-outside-window')"
    )
    conn.commit()
    conn.close()

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fake_frames = [
        Frame(index=i, vod_time_s=float(i), image_bgr=blank)
        for i in range(4)
    ]

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(fake_frames))
    monkeypatch.setattr(
        pipeline,
        "observe_frame",
        lambda *a, frame_idx, vod_time_s, **kw: SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=660.0 + vod_time_s,
            clock_confidence=0.95,
            has_minimap=True,
        ),
    )
    pipeline.analyze_match(
        vod="synthetic.mp4",
        profile_path=str(profile_path),
        db_path=str(db_path),
        match_id="m",
        fps=1.0,
        start_s=0.0,
        duration_s=8.0,
        catalog_path=cat_path,
        items_dir=items_dir,
        enable_spells=False,
        enable_items=True,
        enable_minimap=False,
        enable_draft=False,
        enable_postgame=False,
    )

    check = open_db(db_path)
    keys = [
        r[0]
        for r in check.execute(
            "SELECT dedup_key FROM vod_item_purchases WHERE match_id = 'm' ORDER BY vod_time_s"
        ).fetchall()
    ]
    check.close()
    assert keys == ["keep-outside-window"]
