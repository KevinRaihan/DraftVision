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
        DraftPlayerRef("red", 2, "Morven", "Chou"),
    ]
    # Unreadable card 0, exact match on card 2, ambiguous "Alpha" on card 1 -> card 0 and 1 must be NULL!
    cands = {
        0: [("???", 0.3)],
        1: [("Alpha", 0.9)],
        2: [("Morven", 1.0)],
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


def test_t0164_hud_portrait_resolver_handles_shift_flip_dead_and_never_guesses_absent(tmp_path: Path) -> None:
    """T-0164: shift/flip-tolerant HUD portrait matcher skips dead slots and leaves absent heroes NULL."""
    import numpy as np
    from draftvision.detectors.minimap import get_hud_portrait_boxes
    from draftvision.hud_slots import (
        HudSlotBinding,
        HudSlotMap,
        resolve_played_heroes_from_hud_portraits,
    )
    from draftvision.ocr.draft import PortraitTemplateMatcher

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    resolver = HeroResolver(["Alpha", "Bruno", "Carmilla", "Dyrroth"])
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()

    def _make_portrait(seed_idx: int) -> np.ndarray:
        img = np.full((100, 100, 3), (30 + seed_idx * 25, 40, 60), dtype=np.uint8)
        if seed_idx == 0:
            cv2.circle(img, (50, 50), 30, (40, 210, 240), -1)
            cv2.rectangle(img, (28, 32), (72, 46), (200, 40, 120), -1)
            cv2.line(img, (32, 64), (68, 54), (20, 20, 20), 3)
        elif seed_idx == 1:
            cv2.fillPoly(img, [np.array([[50, 18], [82, 74], [18, 74]], dtype=np.int32)], (220, 120, 40))
            cv2.circle(img, (44, 52), 8, (250, 250, 200), -1)
            cv2.line(img, (25, 42), (75, 42), (30, 30, 80), 3)
        elif seed_idx == 2:
            cv2.rectangle(img, (22, 22), (78, 78), (60, 190, 90), -1)
            cv2.circle(img, (36, 40), 9, (220, 50, 220), -1)
            cv2.circle(img, (64, 62), 9, (40, 40, 220), -1)
        else:
            cv2.ellipse(img, (50, 50), (34, 20), 30, 0, 360, (190, 60, 190), -1)
            cv2.line(img, (20, 20), (80, 80), (240, 240, 60), 3)
        return img

    p_alpha = _make_portrait(0)
    p_bruno = _make_portrait(1)
    p_carm = _make_portrait(2)
    p_dyr = _make_portrait(3)
    cv2.imwrite(str(heroes_dir / "alpha.png"), p_alpha)
    cv2.imwrite(str(heroes_dir / "bruno.png"), p_bruno)
    cv2.imwrite(str(heroes_dir / "carmilla.png"), p_carm)
    cv2.imwrite(str(heroes_dir / "dyrroth.png"), p_dyr)
    matcher = PortraitTemplateMatcher(heroes_dir, resolver)

    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    boxes = get_hud_portrait_boxes(profile, 1920, 1080)["blue_portraits"]
    # Slot 0: Alpha shifted by +3px; Slot 1: Bruno horizontally flipped; Slot 2: grayscale dead Carmilla; Slot 3: smooth decoy.
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        bw, bh = x2 - x1, y2 - y1
        if idx == 0:
            patch = cv2.resize(p_alpha, (bw, bh), interpolation=cv2.INTER_AREA)
            frame[y1 + 3 : y2 + 3, x1 + 3 : x2 + 3] = patch
        elif idx == 1:
            patch = cv2.resize(cv2.flip(p_bruno, 1), (bw, bh), interpolation=cv2.INTER_AREA)
            frame[y1:y2, x1:x2] = patch
        elif idx == 2:
            gray = cv2.cvtColor(cv2.resize(p_carm, (bw, bh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            frame[y1:y2, x1:x2] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif idx == 3:
            decoy = np.full((bh, bw, 3), (70, 90, 110), dtype=np.uint8)
            cv2.circle(decoy, (bw // 2, bh // 2), bw // 3, (140, 130, 120), -1)
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(decoy, (15, 15), 5.0)

    slot_map = HudSlotMap({
        ("blue", i): HudSlotBinding("blue", i, i, f"P{i}", None, f"P{i}", 0.95)
        for i in range(5)
    })
    got = resolve_played_heroes_from_hud_portraits(
        frame,
        profile,
        slot_map,
        portrait_matcher=matcher,
        blue_draft_pool=["Alpha", "Bruno", "Carmilla", "Dyrroth"],
    )
    assert got[("blue", 0)][0] == "Alpha"
    assert got[("blue", 1)][0] == "Bruno"
    assert ("blue", 2) not in got  # dead portrait skipped
    assert ("blue", 3) not in got  # smooth decoy stays NULL
    assert slot_map.canonical_hero("blue", 0) == "Alpha"
    assert slot_map.canonical_hero("blue", 1) == "Bruno"
    assert slot_map.canonical_hero("blue", 2) is None
    assert slot_map.canonical_hero("blue", 3) is None


@pytest.mark.local
def test_t0164_real_hud_portraits_bind_alive_heroes_and_stay_null_when_true_heroes_omitted() -> None:
    """T-0164 local check: real M6 + MPL GF gameplay frames bind >=8/9 alive heroes (0 wrong) and 0 when absent."""
    from draftvision.hud_slots import (
        HudSlotBinding,
        HudSlotMap,
        resolve_played_heroes_from_hud_portraits,
    )
    from draftvision.ocr.draft import PortraitTemplateMatcher
    from tests._local import require_local_paths

    mpl_frame = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10200.png"
    heroes_dir = REPO_ROOT / "data" / "assets" / "heroes"
    require_local_paths(M6_LIVE_FRAME, mpl_frame, CATALOG_PATH, heroes_dir)

    resolver = HeroResolver.from_catalog(CATALOG_PATH)
    matcher = PortraitTemplateMatcher(heroes_dir, resolver)

    checks = [
        (
            load_profile(REPO_ROOT / "profiles" / "m6_world.yaml"),
            M6_LIVE_FRAME,
            ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"],
            ["Irithel", "Khaleed", "Yve", "Alpha", "Edith"],
            8,
        ),
        (
            load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml"),
            mpl_frame,
            ["Uranus", "Lancelot", "Pharsa", "Grock", "Harith"],
            ["Yu Zhong", "Hayabusa", "Kimmy", "Khaleed", "Granger"],
            9,
        ),
    ]
    for prof, img_path, b_truth, r_truth, min_expected in checks:
        im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert im is not None
        sm = HudSlotMap({
            (side, i): HudSlotBinding(side, i, i, f"{side}{i}", None, f"{side}{i}", 0.95)
            for side in ("blue", "red")
            for i in range(5)
        })
        got = resolve_played_heroes_from_hud_portraits(
            im, prof, sm, portrait_matcher=matcher, blue_draft_pool=b_truth, red_draft_pool=r_truth
        )
        truth_map = {("blue", i): h for i, h in enumerate(b_truth)} | {("red", i): h for i, h in enumerate(r_truth)}
        assert len(got) >= min_expected
        for key, (hero, _) in got.items():
            assert hero == truth_map[key], f"{img_path.name} {key}: expected {truth_map[key]}, got {hero}"

        # Opposite case: exclude all 10 true heroes -> must produce 0 wrong heroes (empty result)!
        sm_opp = HudSlotMap({
            (side, i): HudSlotBinding(side, i, i, f"{side}{i}", None, f"{side}{i}", 0.95)
            for side in ("blue", "red")
            for i in range(5)
        })
        matcher_no_true = PortraitTemplateMatcher(heroes_dir, resolver)
        for th in set(b_truth + r_truth):
            matcher_no_true._color_64.pop(th, None)
            matcher_no_true._extra_color_squares.pop(th, None)
        got_opp = resolve_played_heroes_from_hud_portraits(
            im, prof, sm_opp, portrait_matcher=matcher_no_true, blue_draft_pool=[], red_draft_pool=[]
        )
        assert got_opp == {}, f"{img_path.name} falsely matched absent heroes: {got_opp}"


def _make_hud_slots_frame(profile, alive_blue_slots: set[int], dead_blue_slots: set[int] = frozenset()):
    import numpy as np
    from draftvision.detectors.minimap import get_hud_portrait_boxes

    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    boxes = get_hud_portrait_boxes(profile, 1920, 1080)["blue_portraits"]
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        bw, bh = x2 - x1, y2 - y1
        if idx in alive_blue_slots:
            # High-saturation colorful alive portrait with unique marker pixel in top-left corner + green HP bar.
            patch = np.full((bh, bw, 3), (40, 200, 240), dtype=np.uint8)
            cv2.circle(patch, (bw // 2, bh // 2), bw // 3, (220, 60, 210), -1)
            patch[0, 0] = (idx, 250, 250)
            frame[y1:y2, x1:x2] = patch
            frame[y2 + 4 : y2 + 12, x1:x2] = (30, 220, 40)
        elif idx in dead_blue_slots:
            # Darkened dead portrait (v_mean < 65, std >= 12, no green HP bar) -> inspect_hud_portraits flags it dead.
            gray = np.full((bh, bw), 35, dtype=np.uint8)
            cv2.circle(gray, (bw // 2, bh // 2), bw // 3, 62, -1)
            patch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            patch[0, 0] = (idx, idx, idx)
            frame[y1:y2, x1:x2] = patch
    return frame


def test_t0168_dead_hud_slot_is_skipped_even_when_matcher_scores_high() -> None:
    """T-0164/T-0168: dead HUD slots are skipped before scoring even if the portrait matcher would score them high."""
    from draftvision.detectors.minimap import inspect_hud_portraits
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap, resolve_played_heroes_from_hud_portraits

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    frame = _make_hud_slots_frame(profile, alive_blue_slots={1, 2, 3, 4}, dead_blue_slots={0})
    dead_slots, _ = inspect_hud_portraits(frame, profile)
    assert ("blue", 0) in dead_slots and ("blue", 1) not in dead_slots

    class _AlwaysHighMatcher:
        _color_64 = {"Alpha": None, "Bruno": None}

        def score_hud_portrait(self, crop, *, candidate_heroes=(), **kwargs):
            # Dead slot 0 would match Alpha (0.95) and alive slot 1 matches Bruno (0.95);
            # dead_slots must skip slot 0 before scoring!
            slot_id = int(crop[6, 6, 0])
            if slot_id == 0:
                return {h: 0.95 if h == "Alpha" else 0.10 for h in candidate_heroes}
            if slot_id == 1:
                return {h: 0.95 if h == "Bruno" else 0.10 for h in candidate_heroes}
            return {}

    sm = HudSlotMap({("blue", i): HudSlotBinding("blue", i, i, f"P{i}", None, f"P{i}", 0.95) for i in range(5)})
    got = resolve_played_heroes_from_hud_portraits(
        frame, profile, sm, portrait_matcher=_AlwaysHighMatcher(), blue_draft_pool=["Alpha", "Bruno"]
    )
    assert ("blue", 0) not in got and sm.canonical_hero("blue", 0) is None
    assert got[("blue", 1)][0] == "Bruno" and sm.canonical_hero("blue", 1) == "Bruno"


def test_t0168_draft_pool_portrait_match_requires_margin_over_runner_up() -> None:
    """T-0164/T-0168: Stage 1 draft-pool match requires min_margin over runner-up; close scores stay NULL."""
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap, resolve_played_heroes_from_hud_portraits

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    frame = _make_hud_slots_frame(profile, alive_blue_slots={0, 1})

    class _MarginMatcher:
        _color_64 = {}

        def __init__(self, scores_by_slot):
            self.scores_by_slot = scores_by_slot

        def score_hud_portrait(self, crop, *, candidate_heroes=(), **kwargs):
            # Padded crop starts 6px before box; box top-left pixel sits at (6, 6).
            slot_id = int(crop[6, 6, 0])
            return {h: self.scores_by_slot.get(slot_id, {}).get(h, 0.0) for h in candidate_heroes}

    # Slot 0: 0.78 vs 0.74 (margin 0.04 < 0.08 -> MUST stay NULL); Slot 1: 0.85 vs 0.70 (margin 0.15 >= 0.08 -> binds!).
    matcher = _MarginMatcher({
        0: {"Alpha": 0.78, "Bruno": 0.74},
        1: {"Alpha": 0.70, "Bruno": 0.85},
    })
    sm = HudSlotMap({("blue", i): HudSlotBinding("blue", i, i, f"P{i}", None, f"P{i}", 0.95) for i in range(5)})
    got = resolve_played_heroes_from_hud_portraits(
        frame,
        profile,
        sm,
        portrait_matcher=matcher,
        blue_draft_pool=["Alpha", "Bruno"],
        allow_catalog_fallback=False,
    )
    assert ("blue", 0) not in got and sm.canonical_hero("blue", 0) is None
    assert got[("blue", 1)][0] == "Bruno" and sm.canonical_hero("blue", 1) == "Bruno"


def test_t0168_catalog_fallback_keeps_tied_slots_null() -> None:
    """T-0164/T-0168: when 2 alive slots tie on the same catalog hero within catalog_min_margin, neither claims it."""
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap, resolve_played_heroes_from_hud_portraits

    profile = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    frame = _make_hud_slots_frame(profile, alive_blue_slots={0, 1})

    class _CatalogMatcher:
        _color_64 = {"HeroX": None, "HeroY": None}

        def __init__(self, scores_by_slot):
            self.scores_by_slot = scores_by_slot

        def score_hud_portrait(self, crop, *, candidate_heroes=(), **kwargs):
            slot_id = int(crop[6, 6, 0])
            return {h: self.scores_by_slot.get(slot_id, {}).get(h, 0.0) for h in candidate_heroes}

    # Both slot 0 (0.87) and slot 1 (0.85) pass catalog gates for HeroX, gap 0.02 < 0.06 -> BOTH must stay NULL!
    sm_tie = HudSlotMap({("blue", i): HudSlotBinding("blue", i, i, f"P{i}", None, f"P{i}", 0.95) for i in range(5)})
    got_tie = resolve_played_heroes_from_hud_portraits(
        frame,
        profile,
        sm_tie,
        portrait_matcher=_CatalogMatcher({
            0: {"HeroX": 0.87, "HeroY": 0.50},
            1: {"HeroX": 0.85, "HeroY": 0.50},
        }),
        blue_draft_pool=[],
        allow_catalog_fallback=True,
    )
    assert got_tie == {}
    assert sm_tie.canonical_hero("blue", 0) is None and sm_tie.canonical_hero("blue", 1) is None

    # Opposite case: clear winner (0.92 vs 0.82, gap 0.10 >= 0.06) binds slot 0 only and leaves slot 1 NULL.
    sm_win = HudSlotMap({("blue", i): HudSlotBinding("blue", i, i, f"P{i}", None, f"P{i}", 0.95) for i in range(5)})
    got_win = resolve_played_heroes_from_hud_portraits(
        frame,
        profile,
        sm_win,
        portrait_matcher=_CatalogMatcher({
            0: {"HeroX": 0.92, "HeroY": 0.50},
            1: {"HeroX": 0.82, "HeroY": 0.50},
        }),
        blue_draft_pool=[],
        allow_catalog_fallback=True,
    )
    assert got_win == {("blue", 0): ("HeroX", 0.92)}
    assert sm_win.canonical_hero("blue", 0) == "HeroX" and sm_win.canonical_hero("blue", 1) is None


def test_t0137_hud_slot_map_save_to_db_idempotent(tmp_path: Path) -> None:
    """Running HudSlotMap.save_to_db twice keeps identical vod_players rows with no duplicates."""
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap
    from draftvision.schema import open_db

    conn = open_db(tmp_path / "slot_map_idem.db")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_slot_idem', 'test_prof')")
    for slot in range(5):
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence) VALUES ('m_slot_idem', 'blue', ?, ?, 0.91)",
            (slot, f"Player{slot}"),
        )
    conn.commit()

    sm = HudSlotMap(
        {
            ("blue", 0): HudSlotBinding("blue", 0, 2, "Player2", "HeroTwo", "Player2", 0.93),
            ("blue", 1): HudSlotBinding("blue", 1, 0, "Player0", "HeroZero", "Player0", 0.95),
        }
    )
    sm.save_to_db(conn, "m_slot_idem")
    first = conn.execute(
        "SELECT side, slot, hud_slot, ign FROM vod_players WHERE match_id = 'm_slot_idem' ORDER BY slot"
    ).fetchall()
    sm.save_to_db(conn, "m_slot_idem")
    second = conn.execute(
        "SELECT side, slot, hud_slot, ign FROM vod_players WHERE match_id = 'm_slot_idem' ORDER BY slot"
    ).fetchall()
    assert [tuple(r) for r in first] == [tuple(r) for r in second]
    assert len(second) == 5
    assert second[0]["hud_slot"] == 1
    assert second[2]["hud_slot"] == 0
    conn.close()
