"""Tests for T-0117: mapping live HUD side-strip slots to canonical draft players via card IGN."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from draftvision.detectors.items import (
    ItemCatalogIndex,
    ItemTemplateMatcher,
    MatchItemToastDetector,
    save_item_purchases_to_db,
)
from draftvision.detectors.spells import (
    MatchSpellTracker,
    SpellSlotReading,
    save_spell_events_to_db,
)
from draftvision.hud_slots import (
    DraftPlayerRef,
    draft_players_from_result,
    match_side_hud_cards_to_draft,
    resolve_hud_slot_mapping,
)
from draftvision.ocr.draft import HeroResolver, parse_draft_frame, save_draft_to_db
from draftvision.profiles import load_profile
from draftvision.schema import open_db


REPO_ROOT = Path(__file__).resolve().parent.parent
M6_DRAFT_FRAME = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_300s.png"
M6_LIVE_FRAME = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_720s.png"
M6_TOAST_FRAME = REPO_ROOT / "outputs" / "item_keyframes" / "m6_1020.jpg"
CATALOG_PATH = REPO_ROOT / "data" / "catalog" / "catalog.json"
ITEMS_DIR = REPO_ROOT / "data" / "assets" / "items"


def test_match_side_hud_cards_returns_null_when_uncertain_or_ambiguous():
    drafts = [
        DraftPlayerRef("red", 0, "AlphaOne", "Fanny"),
        DraftPlayerRef("red", 1, "AlphaTwo", "Ling"),
        DraftPlayerRef("red", 2, "Brusko", "Chou"),
    ]
    # Unreadable card 0, exact match on card 2, ambiguous "Alpha" on card 1 -> card 0 and 1 must be NULL!
    cands = {
        0: [("???", 0.3)],
        1: [("Alpha", 0.9)],
        2: [("Brusko", 1.0)],
        3: [],
        4: [],
    }
    res = match_side_hud_cards_to_draft("red", cands, drafts)
    assert res[("red", 0)].canonical_slot is None
    assert res[("red", 1)].canonical_slot is None
    assert res[("red", 2)].canonical_slot == 2
    assert res[("red", 2)].hero == "Chou"


def test_t0148_merge_hud_slot_mapping_never_double_uses_canonical_slot(monkeypatch):
    """merge_hud_slot_mapping must not assign an already-bound canonical_slot to a second HUD card (T-0148)."""
    import numpy as np
    from draftvision import hud_slots
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap, merge_hud_slot_mapping

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    draft_players = [
        DraftPlayerRef("blue", i, f"P{i}", f"Hero{i}") for i in range(5)
    ]
    existing = HudSlotMap(
        bindings={
            ("blue", 0): HudSlotBinding("blue", 0, 2, "P2", "Hero2", "P2", 0.95),
        }
    )
    fresh = HudSlotMap(
        bindings={
            ("blue", 0): HudSlotBinding("blue", 0, None, None, None, None, 0.0),
            ("blue", 1): HudSlotBinding("blue", 1, 2, "P2", "Hero2", "P2", 0.91),
            ("blue", 2): HudSlotBinding("blue", 2, 4, "P4", "Hero4", "P4", 0.93),
        }
    )
    monkeypatch.setattr(hud_slots, "resolve_hud_slot_mapping", lambda *a, **kw: fresh)
    merged = merge_hud_slot_mapping(existing, np.zeros((1080, 1920, 3), dtype=np.uint8), profile, draft_players)
    assert merged.canonical_slot("blue", 0) == 2
    assert merged.canonical_slot("blue", 1) is None
    assert merged.canonical_slot("blue", 2) == 4


@pytest.mark.local
def test_m6_draft_to_hud_slot_mapping_resolves_reversed_red_and_wires_spells_and_items():
    """T-0117 real-frame proof: M6 Red HUD is reversed vs Draft; spells & items bind to canonical draft slot."""
    from tests._local import require_local_paths

    require_local_paths(M6_DRAFT_FRAME, M6_LIVE_FRAME, M6_TOAST_FRAME, CATALOG_PATH, ITEMS_DIR)
    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    resolver = HeroResolver.from_catalog(CATALOG_PATH)

    draft_img = cv2.imread(str(M6_DRAFT_FRAME), cv2.IMREAD_COLOR)
    live_img = cv2.imread(str(M6_LIVE_FRAME), cv2.IMREAD_COLOR)
    draft = parse_draft_frame(draft_img, profile, resolver)
    draft_players = draft_players_from_result(draft)

    slot_map = resolve_hud_slot_mapping(live_img, profile, draft_players)
    assert slot_map.resolved_count("blue") == 5
    assert slot_map.resolved_count("red") == 5

    # Blue HUD matches Draft order 0..4
    for i in range(5):
        assert slot_map.canonical_slot("blue", i) == i

    # Red HUD is exact reverse of Draft (HUD 0 = Kelra -> Draft 4; HUD 4 = Kirk -> Draft 0)
    assert slot_map.canonical_slot("red", 0) == 4
    assert slot_map.canonical_slot("red", 1) == 3
    assert slot_map.canonical_slot("red", 2) == 2
    assert slot_map.canonical_slot("red", 3) == 1
    assert slot_map.canonical_slot("red", 4) == 0
    assert slot_map.bindings[("red", 0)].ign == "Kelra"
    assert slot_map.bindings[("red", 4)].ign == "Kirk"

    # Persist draft + hud_slot mapping to SQLite and verify spells & items bind to canonical draft slot 4 (Kelra)!
    conn = open_db(":memory:")
    save_draft_to_db(conn, "m6_g5", draft, vod_time_s=300.0, profile_name="m6_world")
    assert slot_map.save_to_db(conn, "m6_g5") == 10
    row_kelra = conn.execute(
        "SELECT slot, hud_slot, ign FROM vod_players WHERE match_id='m6_g5' AND side='red' AND ign='Kelra'"
    ).fetchone()
    assert tuple(row_kelra) == (4, 0, "Kelra")

    # Spell cast on Red HUD slot 0 (Kelra) must store canonical slot=4, hud_slot=0!
    tracker = MatchSpellTracker(profile, seeded_spells={("red", 0): "Sprint"}, slot_map=slot_map)
    p0 = tracker.players[("red", 0)]
    events = []
    for t, on_cd in ((100.0, False), (101.0, False), (102.0, True), (103.0, True)):
        r = SpellSlotReading(
            side="red",
            slot=0,
            spell_name="Sprint",
            spell_variant=None,
            spell_confidence=0.95,
            is_on_cooldown=on_cd,
            step_ratio=2.5 if on_cd else 1.0,
            v_mean=100.0,
            remaining_cd_s=99 if on_cd else None,
            ocr_confidence=0.9 if on_cd else 0.0,
            ult_ready=True,
            ult_green_ratio=0.6,
        )
        events.extend(p0.update(r, scene="IN_GAME", vod_time_s=t, game_clock_s=t))
    assert any(e.event_type == "SPELL_USED" and e.slot == 4 and e.hud_slot == 0 for e in events)
    save_spell_events_to_db(conn, "m6_g5", events)
    sp_row = conn.execute(
        "SELECT slot, hud_slot, spell_name FROM vod_spell_events WHERE match_id='m6_g5' AND event_type='SPELL_USED'"
    ).fetchone()
    assert tuple(sp_row) == (4, 0, "Sprint")

    # Real item toast on M6 1020s (Red HUD slot 0 = Kelra buying Windtalker) must store canonical slot=4, hud_slot=0!
    if M6_TOAST_FRAME.exists() and ITEMS_DIR.exists():
        cat = ItemCatalogIndex.from_catalog_json(CATALOG_PATH)
        matcher = ItemTemplateMatcher(ITEMS_DIR, cat, size=32)
        det = MatchItemToastDetector(profile, matcher, slot_map=slot_map)
        toasts = det.scan_frame(
            cv2.imread(str(M6_TOAST_FRAME), cv2.IMREAD_COLOR),
            scene="IN_GAME",
            is_valid=True,
            vod_time_s=1020.0,
            game_clock_s=672.0,
        )
        assert [(e.side, e.slot, e.hud_slot, e.item_name) for e in toasts] == [("red", 4, 0, "Windtalker")]
        save_item_purchases_to_db(conn, "m6_g5", toasts)
        it_row = conn.execute(
            "SELECT slot, hud_slot, item_name FROM vod_item_purchases WHERE match_id='m6_g5'"
        ).fetchone()
        assert tuple(it_row) == (4, 0, "Windtalker")
    conn.close()


@pytest.mark.local
def test_t0133_preswap_hero_kept_apart_null_slot_without_draft_hud_key_dedup_and_retry(tmp_path: Path, capsys) -> None:
    """T-0133: draft_hero != hero, slot=NULL without draft, hud_slot dedup key prevents duplicates, retry recovers covered cards."""
    from draftvision import cli
    from draftvision.hud_slots import HudSlotMap, merge_hud_slot_mapping
    from draftvision.ocr.draft import PortraitTemplateMatcher
    from tests._local import require_local_paths

    m6_760 = REPO_ROOT / "outputs" / "item_scan" / "m6_760s.png"
    require_local_paths(
        M6_DRAFT_FRAME, M6_LIVE_FRAME, M6_TOAST_FRAME, m6_760, CATALOG_PATH, REPO_ROOT / "data" / "assets" / "heroes"
    )

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    resolver = HeroResolver.from_catalog(CATALOG_PATH)
    matcher = PortraitTemplateMatcher(REPO_ROOT / "data" / "assets" / "heroes", resolver)

    # 1. Pre-swap draft frame keeps draft_hero apart; vod_players.hero stays NULL (never Kelra=Yve!).
    draft = parse_draft_frame(cv2.imread(str(M6_DRAFT_FRAME), cv2.IMREAD_COLOR), profile, resolver, matcher=matcher)
    db_path = tmp_path / "t0133.db"

    # Build tiny 6s clip of m6_1020 toast frame (Red HUD slot 0 = Kelra buying Windtalker).
    import subprocess
    clip_path = tmp_path / "toast.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-loop", "1", "-t", "6", "-i", str(M6_TOAST_FRAME),
            "-vf", "scale=1920:1080,setsar=1,format=yuv420p,fps=10",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", str(clip_path),
        ],
        check=True,
    )

    # 2. Run analyze-items WITHOUT draft: slot MUST be NULL, hud_slot=0, key uses h0.
    rc1 = cli.main([
        "analyze-items", "--vod", str(clip_path), "--profile", str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        "--catalog", str(CATALOG_PATH), "--items-dir", str(ITEMS_DIR),
        "--fps", "1", "--duration", "6", "--db", str(db_path), "--match-id", "m133",
    ])
    assert rc1 == 0
    capsys.readouterr()
    conn = open_db(db_path)
    rows1 = conn.execute("SELECT side, slot, hud_slot, hero, item_name, dedup_key FROM vod_item_purchases").fetchall()
    assert len(rows1) == 1
    assert rows1[0]["slot"] is None and rows1[0]["hud_slot"] == 0 and rows1[0]["hero"] is None
    assert ":h0:" in rows1[0]["dedup_key"]

    # 3. Save pre-swap draft (hero MUST stay NULL while draft_hero holds picks) and rerun analyze-items:
    #    MUST update existing row in place (STILL 1 row, NOT 2 duplicate rows for Kirk and Kelra!).
    save_draft_to_db(conn, "m133", draft, vod_time_s=300.0, profile_name="m6_world")
    kelra_row = conn.execute("SELECT slot, draft_hero, hero FROM vod_players WHERE match_id='m133' AND ign='Kelra'").fetchone()
    assert kelra_row["slot"] == 4 and kelra_row["draft_hero"] == "Yve" and kelra_row["hero"] is None
    conn.close()

    rc2 = cli.main([
        "analyze-items", "--vod", str(clip_path), "--profile", str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        "--catalog", str(CATALOG_PATH), "--items-dir", str(ITEMS_DIR),
        "--fps", "1", "--duration", "6", "--db", str(db_path), "--match-id", "m133",
    ])
    assert rc2 == 0
    capsys.readouterr()
    conn = open_db(db_path)
    rows2 = conn.execute("SELECT side, slot, hud_slot, hero, item_name, dedup_key FROM vod_item_purchases").fetchall()
    assert len(rows2) == 1
    assert rows2[0]["slot"] == 4 and rows2[0]["hud_slot"] == 0 and rows2[0]["hero"] is None
    conn.close()

    # 4. Covered cards on m6_760s (only 6/10 resolved, Kelra=None) recover cleanly to 10/10 on frame_720s via merge!
    draft_players = draft_players_from_result(draft, heroes_are_final=False)
    sm_partial = merge_hud_slot_mapping(HudSlotMap({}), cv2.imread(str(m6_760)), profile, draft_players)
    assert sm_partial.resolved_count() < 10
    assert sm_partial.canonical_slot("red", 0) is None
    sm_full = merge_hud_slot_mapping(sm_partial, cv2.imread(str(M6_LIVE_FRAME)), profile, draft_players)
    assert sm_full.resolved_count() == 10
    assert sm_full.canonical_slot("red", 0) == 4  # Kelra recovered!
