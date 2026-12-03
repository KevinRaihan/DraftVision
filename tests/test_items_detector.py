from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from draftvision.detectors.items import (
    ItemCatalogIndex,
    ItemTemplateMatcher,
    PlayerInventoryTracker,
    SlotMatch,
    diff_inventory,
    is_empty_item_slot,
    save_item_purchases_to_db,
)
from draftvision.schema import open_db

CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "catalog" / "catalog.json"
ITEMS_DIR = Path(__file__).resolve().parents[1] / "data" / "assets" / "items"


def _load_live_or_skip():
    assert CATALOG_PATH.exists() and ITEMS_DIR.exists(), "Run draftvision sync-assets first"
    return ItemCatalogIndex.from_catalog_json(CATALOG_PATH)


def test_build_path_diffing_upgrades_boots_and_late_game_immortality_swap():
    cat = _load_live_or_skip()

    # 1. Plain Warrior Boots (2301) -> Warrior Boots - Conceal (3511) must emit ONE upgrade, not sell+buy!
    ops_boot = diff_inventory(Counter({2301: 1}), Counter({3511: 1}), cat)
    assert ops_boot == [("upgraded", 3511, (2301,))]

    # 2. Steel Legplates (2206) -> Dominance Ice (2207) emits ONE upgrade.
    ops_t3 = diff_inventory(Counter({2206: 1, 3511: 1}), Counter({2207: 1, 3511: 1}), cat)
    assert ops_t3 == [("upgraded", 2207, (2206,))]

    # 3. Late-game swap: selling Immortality for Winter Crown emits bought + sold cleanly.
    immortality = cat.match_name("Immortality")
    winter_crown = cat.match_name("Winter Crown")
    assert immortality is not None and winter_crown is not None
    ops_swap = diff_inventory(Counter({immortality.equip_id: 1}), Counter({winter_crown.equip_id: 1}), cat)
    assert ("bought", winter_crown.equip_id, ()) in ops_swap
    assert ("sold", immortality.equip_id, ()) in ops_swap


def test_item_template_matcher_empty_gate_and_2stage_boot_blessing_on_real_icons():
    cat = _load_live_or_skip()
    matcher = ItemTemplateMatcher(ITEMS_DIR, cat)

    # Empty dark flat slot skips immediately
    empty = np.full((32, 32, 3), 20, dtype=np.uint8)
    assert is_empty_item_slot(empty) is True
    m_empty = matcher.match_slot(empty, slot_idx=0)
    assert m_empty.is_empty is True and m_empty.equip_id is None

    # Real synced icons downscaled to 24x24 broadcast size must match accurately across core + confusable boots!
    bod = cat.match_name("Blade of Despair")
    assert bod is not None
    for eid, spell_hint in [
        (bod.equip_id, None),
        (2301, "Flicker"),   # Warrior Boots (plain)
        (3511, "Flicker"),   # Warrior Boots - Conceal (Roam)
        (3513, "Flicker"),   # Warrior Boots - Favor (Roam)
        (3411, "Retribution"),  # Ice Hunter's Warrior Boots (Jungle)
        (3412, "Retribution"),  # Flame Hunter's Warrior Boots (Jungle)
    ]:
        icon = cv2.imread(str(ITEMS_DIR / f"{eid}.png"), cv2.IMREAD_COLOR)
        assert icon is not None
        crop = cv2.resize(icon, (24, 24), interpolation=cv2.INTER_AREA)
        res = matcher.match_slot(crop, slot_idx=0, player_spell=spell_hint)
        assert res.equip_id == eid, f"Expected {eid} ({cat.by_id[eid].name}), got {res}"


def test_player_inventory_tracker_debounce_toast_dedup_and_sqlite_save():
    cat = _load_live_or_skip()
    tracker = PlayerInventoryTracker("blue", 0, cat, hero="Faviannn", debounce_frames=2, toast_dedup_window_s=8.0)

    def _slot(eid):
        e = cat.by_id[eid]
        return SlotMatch(0, eid, e.name, e.tier, 0.94, False)

    # Frame 1: single frame observation does not emit yet (debounce=2)
    assert tracker.observe_grid([_slot(2301)], game_clock_s=120.0, vod_time_s=120.0) == []
    # Frame 2: confirmed -> emits bought Warrior Boots (2301)
    evs1 = tracker.observe_grid([_slot(2301)], game_clock_s=120.5, vod_time_s=120.5)
    assert len(evs1) == 1 and evs1[0].action == "bought" and evs1[0].equip_id == 2301

    # Production toast fires for 3511 at 180.0s, then 6-slot grid confirms upgrade 2301->3511 at 183.0s (within 8s!)
    toast_ev = tracker.observe_toast(3511, game_clock_s=180.0, vod_time_s=180.0, confidence=0.91)
    assert toast_ev is not None and toast_ev.source == "toast"

    tracker.observe_grid([_slot(3511)], game_clock_s=182.5, vod_time_s=182.5)
    grid_after = tracker.observe_grid([_slot(3511)], game_clock_s=183.0, vod_time_s=183.0)
    # Deduplicated against toast -> reconciled in place with earliest clock 180.0 and replaced=(2301,)
    assert grid_after == []
    assert len(tracker.events) == 2
    assert tracker.events[1].source == "reconciled"
    assert tracker.events[1].action == "upgraded"
    assert tracker.events[1].replaced_equip_ids == (2301,)
    assert tracker.events[1].game_clock_s == 180.0

    # Persist idempotently to v0.2.0 SQLite schema
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('m6_g5')")
    assert save_item_purchases_to_db(conn, "m6_g5", tracker.events) == 2
    assert save_item_purchases_to_db(conn, "m6_g5", tracker.events) == 0
    conn.close()
