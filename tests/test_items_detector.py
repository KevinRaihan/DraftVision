from collections import Counter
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
    diff_inventory,
    save_item_purchases_to_db,
    is_empty_item_slot,
)
from draftvision.profiles import load_profile
from draftvision.schema import open_db
from tests._local import require_local_paths

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / "data" / "catalog" / "catalog.json"
ITEMS_DIR = REPO_ROOT / "data" / "assets" / "items"
MPL_GF_10200 = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10200.png"
MPL_GF_10400 = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10400.png"
M6_1020 = REPO_ROOT / "outputs" / "item_keyframes" / "m6_1020.jpg"


def _load_live_or_skip():
    require_local_paths(CATALOG_PATH, ITEMS_DIR, hint="Run draftvision sync-assets first.")
    return ItemCatalogIndex.from_catalog_json(CATALOG_PATH)


@pytest.mark.local
def test_build_path_diffing_t1_and_t2_boots_immortality_and_strict_match_name():
    cat = _load_live_or_skip()

    # 1. Plain Warrior Boots (2301) -> Warrior Boots - Conceal (3511): ONE upgrade.
    ops = diff_inventory(Counter({2301: 1}), Counter({3511: 1}), cat)
    assert ops == [("upgraded", 3511, (2301,))]

    # 2. Tier-1 Boots (1301) -> Tier-1 Jungle/Roam blessed boots (1411/1511): ONE upgrade (not sell+buy!).
    t1_blessed = [
        eid for eid, it in cat.by_id.items()
        if it.equip_type_name in ("Roam", "Jungle") and cat.is_ancestor(1301, eid)
    ]
    assert len(t1_blessed) >= 7
    for target_id in t1_blessed[:2]:
        assert diff_inventory(Counter({1301: 1}), Counter({target_id: 1}), cat) == [
            ("upgraded", target_id, (1301,))
        ]

    # 3. Late-game swap: Immortality (3204) -> Winter Crown (3109) emits sold + bought.
    ops_swap = diff_inventory(Counter({3204: 1}), Counter({3109: 1}), cat)
    assert ("sold", 3204, ()) in ops_swap
    assert ("bought", 3109, ()) in ops_swap

    # 4. Strict match_name: 1-letter OCR error must NEVER silently match "Boots"!
    assert cat.match_name("Boots").equip_id == 1301
    assert cat.match_name("Rapid Bootss") is None
    assert cat.match_name("Warrior Bootx") is None


@pytest.mark.local
def test_item_template_matcher_empty_gate_offset_search_and_2stage_boots():
    cat = _load_live_or_skip()
    matcher = ItemTemplateMatcher(ITEMS_DIR, cat, size=32)

    dark_slot = np.full((24, 24, 3), 18, dtype=np.uint8)
    assert is_empty_item_slot(dark_slot) is True
    assert matcher.match_slot(dark_slot, slot_idx=0).is_empty is True

    # 2px shifted real icon inside a larger canvas is recovered by match_slot_with_offsets!
    icon = cv2.imread(str(ITEMS_DIR / "3005.png"), cv2.IMREAD_COLOR)
    assert icon is not None
    small = cv2.resize(icon, (32, 32), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    canvas[18:50, 18:50] = small  # placed at (18, 18), queried at (16, 16) -> 2px shift
    res = matcher.match_slot_with_offsets(canvas, (16, 16, 48, 48), slot_idx=0, offsets=(-2, 0, 2))
    assert res.equip_id == 3005 and res.item_name == "Windtalker"


@pytest.mark.local
def test_player_inventory_tracker_guards_partial_slots_midgame_baseline_multicopy_and_reruns():
    cat = _load_live_or_skip()
    tr = PlayerInventoryTracker("blue", 0, cat, hero="Fanny", debounce_frames=2, toast_dedup_window_s=8.0)

    def _slot(idx, eid):
        if eid is None:
            return SlotMatch(idx, None, None, None, 0.0, True)
        it = cat.by_id[eid]
        return SlotMatch(idx, eid, it.name, it.tier, 0.92, False)

    # 1. Invalid / REPLAY / empty list must NEVER emit SOLD or BOUGHT.
    assert tr.observe_grid([], game_clock_s=30.0, vod_time_s=30.0) == []
    assert tr.observe_grid([_slot(0, 1001)], game_clock_s=30.0, vod_time_s=30.0, scene="REPLAY", is_valid=False) == []

    # 2. Mid-game first sight at 10:00 (600s) with 3 items sets baseline without fabricating 3 buys at 10:00!
    tr_mid = PlayerInventoryTracker("red", 2, cat, hero="Chou", debounce_frames=2)
    mid_slots = [_slot(0, 2301), _slot(1, 3005), _slot(2, 3204)]
    assert tr_mid.observe_grid(mid_slots, game_clock_s=600.0, vod_time_s=600.0) == []
    assert tr_mid.observe_grid(mid_slots, game_clock_s=601.0, vod_time_s=601.0) == []
    assert tr_mid.events == []
    assert tr_mid.confirmed == Counter({2301: 1, 3005: 1, 3204: 1})

    # 3. Partial unreadable slot (slot 1 fails match) must NOT block buying a new item in slot 3 or emit SOLD!
    unreadable_slot1 = SlotMatch(1, None, None, None, 0.25, False)
    partial_slots = [_slot(0, 2301), unreadable_slot1, _slot(2, 3204), _slot(3, 1001)]
    tr_mid.observe_grid(partial_slots, game_clock_s=610.0, vod_time_s=610.0)
    evs_part = tr_mid.observe_grid(partial_slots, game_clock_s=611.0, vod_time_s=611.0)
    assert len(evs_part) == 1 and evs_part[0].action == "bought" and evs_part[0].equip_id == 1001

    # 4. Buying TWO copies of Dagger (1001) within 8s emits TWO distinct bought events (never collapsed!).
    tr.observe_grid([_slot(0, 1001)], game_clock_s=40.0, vod_time_s=40.0)
    e1 = tr.observe_grid([_slot(0, 1001)], game_clock_s=41.0, vod_time_s=41.0)
    tr.observe_grid([_slot(0, 1001), _slot(1, 1001)], game_clock_s=44.0, vod_time_s=44.0)
    e2 = tr.observe_grid([_slot(0, 1001), _slot(1, 1001)], game_clock_s=45.0, vod_time_s=45.0)
    assert len(e1) == 1 and len(e2) == 1 and e1[0].dedup_key != e2[0].dedup_key

    # 5. Toast at 200s reconciled with scoreboard grid 30s later (>8s cutaway!) without double-counting.
    toast_ev = tr.observe_toast(3005, game_clock_s=200.0, vod_time_s=200.0, confidence=0.88)
    assert toast_ev is not None and toast_ev.source == "toast"
    # Duplicate frame of same toast 1s later is ignored.
    assert tr.observe_toast(3005, game_clock_s=201.0, vod_time_s=201.0, confidence=0.90) is None
    # Grid appears at 230s -> reconciles with unreconciled toast instead of emitting a second Windtalker!
    grid_with_wt = [_slot(0, 1001), _slot(1, 1001), _slot(2, 3005)]
    tr.observe_grid(grid_with_wt, game_clock_s=230.0, vod_time_s=230.0)
    assert tr.observe_grid(grid_with_wt, game_clock_s=231.0, vod_time_s=231.0) == []
    wt_events = [e for e in tr.events if e.equip_id == 3005]
    assert len(wt_events) == 1 and wt_events[0].source == "reconciled" and wt_events[0].game_clock_s == 200.0

    # 6. DB rerun idempotency + correction update.
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'mpl_id_s16')")
    assert save_item_purchases_to_db(conn, "m1", tr.events) == len(tr.events)
    assert save_item_purchases_to_db(conn, "m1", tr.events) == 0
    assert conn.execute("SELECT COUNT(*) FROM vod_item_purchases WHERE match_id='m1'").fetchone()[0] == len(tr.events)
    conn.close()


@pytest.mark.local
def test_real_broadcast_item_toasts_zero_fp_across_live_mpl_and_m6_frames():
    require_local_paths(MPL_GF_10200, MPL_GF_10400, M6_1020, CATALOG_PATH, ITEMS_DIR)
    cat = _load_live_or_skip()
    matcher = ItemTemplateMatcher(ITEMS_DIR, cat, size=32)

    mpl_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")

    det_mpl = MatchItemToastDetector(mpl_prof, matcher)
    evs_1 = det_mpl.scan_frame(cv2.imread(str(MPL_GF_10200)), scene="IN_GAME", is_valid=True, vod_time_s=10200.0, game_clock_s=80.0)
    evs_2 = det_mpl.scan_frame(cv2.imread(str(MPL_GF_10400)), scene="IN_GAME", is_valid=True, vod_time_s=10400.0, game_clock_s=280.0)
    # blue4 Magic Boots is an enlarged pop-up the audit labelled in r7-items/detect.py;
    # the zoomed search now finds it (T-0126), so it joins the Warrior Boots toast.
    assert [(e.side, e.slot, e.item_name) for e in evs_1] == [
        ("blue", 2, "Warrior Boots"),
        ("blue", 4, "Magic Boots"),
    ]
    assert [(e.side, e.slot, e.item_name) for e in evs_2] == [("red", 1, "Flame Hunter's Magic Boots")]

    det_m6 = MatchItemToastDetector(m6_prof, matcher)
    evs_3 = det_m6.scan_frame(cv2.imread(str(M6_1020)), scene="IN_GAME", is_valid=True, vod_time_s=1020.0, game_clock_s=672.0)
    assert [(e.side, e.slot, e.item_name) for e in evs_3] == [("red", 0, "Windtalker")]
