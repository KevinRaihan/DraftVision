"""T-0301: Synthetic-icon tests for final 6-slot scoreboard item reading and cross-checks.

Uses only procedurally drawn geometric shapes and made-up item names (Rule 23).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from draftvision.ocr.postgame_items import (
    PostgameItemMatcher,
    build_equipment_catalog,
    read_scoreboard_final_items,
)
from draftvision.profiles import load_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _draw_synthetic_icon(kind: str, *, size: int = 60, border_color: Tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    """Draw a high-contrast synthetic geometric icon (zero game art)."""
    img = np.full((size, size, 3), (28, 30, 36), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), border_color, 3)
    if kind == "blade":
        cv2.line(img, (10, 50), (50, 10), (40, 220, 250), 7)
        cv2.line(img, (14, 34), (26, 46), (255, 255, 255), 5)
        cv2.circle(img, (46, 14), 5, (30, 140, 255), -1)
    elif kind == "shield":
        pts = np.array([[30, 8], [50, 18], [46, 42], [30, 52], [14, 42], [10, 18]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (180, 60, 210))
        cv2.polylines(img, [pts], True, (240, 220, 100), 3)
        cv2.line(img, (30, 12), (30, 48), (255, 255, 255), 3)
    elif kind == "orb":
        cv2.circle(img, (30, 30), 19, (60, 210, 70), -1)
        cv2.circle(img, (24, 24), 7, (220, 255, 220), -1)
        cv2.rectangle(img, (18, 42), (42, 49), (40, 110, 220), -1)
    elif kind == "boot_base":
        # Stylized boot body in lower-left/center, clean dark top-right corner.
        pts = np.array([[14, 16], [28, 16], [30, 36], [48, 38], [48, 50], [12, 50]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (40, 140, 210))
        cv2.polylines(img, [pts], True, (230, 240, 255), 2)
        cv2.line(img, (16, 26), (27, 26), (240, 210, 60), 3)
    elif kind == "boot_frost":
        img = _draw_synthetic_icon("boot_base", size=size, border_color=border_color)
        # Vivid cyan diamond badge in top-right corner.
        cv2.circle(img, (48, 12), 9, (250, 230, 40), -1)
        cv2.line(img, (43, 12), (53, 12), (20, 20, 20), 2)
        cv2.line(img, (48, 7), (48, 17), (20, 20, 20), 2)
    elif kind == "boot_flame":
        img = _draw_synthetic_icon("boot_base", size=size, border_color=border_color)
        # Vivid red square badge in top-right corner.
        cv2.rectangle(img, (39, 3), (57, 21), (30, 40, 245), -1)
        cv2.circle(img, (48, 12), 4, (240, 240, 255), -1)
    elif kind == "boot_other":
        # Distinct green boot facing opposite direction.
        pts = np.array([[46, 16], [32, 16], [30, 36], [12, 38], [12, 50], [48, 50]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (70, 200, 90))
        cv2.polylines(img, [pts], True, (230, 255, 230), 2)
    elif kind == "unknown":
        # High-contrast checkerboard distinct from every catalog icon.
        yy, xx = np.indices((size, size))
        pat = (((yy // 6) + (xx // 6)) % 2).astype(np.uint8) * 210 + 20
        img = np.stack([pat, 255 - pat, pat], axis=-1)
    else:
        raise ValueError(kind)
    return img


def _synthetic_catalog():
    return build_equipment_catalog(
        [
            {"equip_id": 9001, "name": "Solar Edge", "equip_type_name": "Attack", "category": "core", "cost": 3000},
            {"equip_id": 9002, "name": "Aegis Wall", "equip_type_name": "Defense", "category": "core", "cost": 3000},
            {"equip_id": 9003, "name": "Emerald Core", "equip_type_name": "Magic", "category": "core", "cost": 3000},
            {"equip_id": 9101, "name": "Iron Treads", "equip_type_name": "Movement", "category": "component", "cost": 700},
            {
                "equip_id": 9201,
                "name": "Frost Iron Treads",
                "equip_type_name": "Jungle",
                "category": "jungle_boot",
                "base_equip_id": 9101,
                "base_name": "Iron Treads",
                "cost": 700,
            },
            {
                "equip_id": 9202,
                "name": "Flame Iron Treads",
                "equip_type_name": "Jungle",
                "category": "jungle_boot",
                "base_equip_id": 9101,
                "base_name": "Iron Treads",
                "cost": 700,
            },
            {"equip_id": 9102, "name": "Wind Treads", "equip_type_name": "Movement", "category": "component", "cost": 700},
        ]
    )


def _stamp_slot(
    frame_bgr: np.ndarray,
    profile_cfg: Dict,
    side: str,
    row_idx: int,
    slot: int,
    icon_bgr: np.ndarray,
) -> None:
    fh, fw = frame_bgr.shape[:2]
    cols_x = profile_cfg["blue_cols_x"] if side == "blue" else profile_cfg["red_cols_x"]
    r_sub, c_sub = divmod(slot, 3)
    x1 = int(round(cols_x[c_sub] * fw))
    y1 = int(round((profile_cfg["row_ys"][row_idx] + r_sub * profile_cfg["subrow_dy"]) * fh))
    x2 = int(round((cols_x[c_sub] + profile_cfg["icon_w"]) * fw))
    y2 = int(round((profile_cfg["row_ys"][row_idx] + r_sub * profile_cfg["subrow_dy"] + profile_cfg["icon_h"]) * fh))
    frame_bgr[y1:y2, x1:x2] = cv2.resize(icon_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)


def test_t0301_empty_vs_filled_deadzone_and_dark_box_bright_flash() -> None:
    """T-0301: empty detection respects layout style and leaves ambiguous dead-zone slots unread."""
    cat = _synthetic_catalog()
    matcher = PostgameItemMatcher(cat, extra_templates={9001: _draw_synthetic_icon("blade")})

    mpl_cfg = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml").postgame_items
    m6_cfg = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml").postgame_items

    # 1. Smooth light MPL background -> empty.
    smooth_light = np.full((60, 60, 3), 235, dtype=np.uint8)
    assert matcher.classify_slot_crop(smooth_light, 0, mpl_cfg)["state"] == "empty"

    # 2. Smooth dark M6 box -> empty; bright smooth flash on dark_box layout -> unread (never falsely empty).
    smooth_dark = np.full((60, 60, 3), 22, dtype=np.uint8)
    assert matcher.classify_slot_crop(smooth_dark, 0, m6_cfg)["state"] == "empty"
    assert matcher.classify_slot_crop(smooth_light, 0, m6_cfg)["state"] == "unread"

    # 3. Intermediate dead-zone faded icon (edge ~50, between empty_edge_max=40 and filled_edge_min=62) -> unread.
    # A low-contrast faded copy of blade still has NCC=1.0, so ONLY the dead-zone edge guard rejects it.
    blade = _draw_synthetic_icon("blade")
    deadzone = cv2.addWeighted(blade, 0.45, np.full((60, 60, 3), 180, dtype=np.uint8), 0.55, 0.0)
    res_dz = matcher.classify_slot_crop(deadzone, 0, mpl_cfg)
    assert res_dz["state"] == "unread"


def test_t0301_score_threshold_runnerup_margin_and_border_invariant_match() -> None:
    """T-0301: matching drops icon borders, rejects low-score unknown icons and small runner-up margins."""
    cat = _synthetic_catalog()
    blade = _draw_synthetic_icon("blade", border_color=(10, 10, 10))
    shield = _draw_synthetic_icon("shield", border_color=(10, 10, 10))
    # Build a near-twin of blade (blend 92% blade + 8% shield) so margin < 0.04 triggers.
    near_twin = cv2.addWeighted(blade, 0.92, shield, 0.08, 0.0)

    mpl_cfg = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml").postgame_items
    matcher = PostgameItemMatcher(cat, extra_templates={9001: blade, 9002: shield})

    # Different bright border color must still match cleanly because interior is compared.
    blade_gold_border = _draw_synthetic_icon("blade", border_color=(40, 210, 240))
    hit = matcher.classify_slot_crop(blade_gold_border, 1, mpl_cfg)
    assert hit["state"] == "item" and hit["equip_id"] == 9001 and hit["name"] == "Solar Edge"

    # Unknown checkerboard icon must stay unread even with only 1 template (so ONLY min_score rejects it).
    matcher_one = PostgameItemMatcher(cat, extra_templates={9001: blade})
    unk = matcher_one.classify_slot_crop(_draw_synthetic_icon("unknown"), 2, mpl_cfg)
    assert unk["state"] == "unread"

    # Ambiguous runner-up (margin < min_margin) must stay unread.
    matcher_ambig = PostgameItemMatcher(cat, extra_templates={9001: blade, 9002: near_twin})
    ambig = matcher_ambig.classify_slot_crop(blade, 3, mpl_cfg)
    assert ambig["state"] == "unread"


def test_t0301_boots_family_base_fallback_and_same_source_variant() -> None:
    """T-0301: boots fall back to base_equip_id when corner badge is uncertain or sources are mixed."""
    cat = _synthetic_catalog()
    mpl_cfg = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml").postgame_items

    b_base = _draw_synthetic_icon("boot_base")
    b_frost = _draw_synthetic_icon("boot_frost")
    b_flame = _draw_synthetic_icon("boot_flame")

    matcher = PostgameItemMatcher(
        cat,
        extra_templates={9101: b_base, 9201: b_frost, 9202: b_flame},
    )

    # 1. Crisp distinct corner badge (same source) resolves specific variant.
    r_frost = matcher.classify_slot_crop(b_frost, 0, mpl_cfg)
    assert r_frost["state"] == "item"
    assert r_frost["equip_id"] == 9201
    assert r_frost["base_equip_id"] == 9101
    assert r_frost["name"] == "Frost Iron Treads"

    # 2. Ambiguous corner where two enchant variants both score >= min_score with margin < boots_variant_margin:
    #    must fall back to base_equip_id with equip_id=None.
    b_frost_close = b_frost.copy()
    cv2.circle(b_frost_close, (48, 12), 2, (255, 255, 255), -1)  # tiny difference -> high score for both, small margin
    matcher_close = PostgameItemMatcher(
        cat,
        extra_templates={9101: b_base, 9201: b_frost, 9202: b_frost_close},
    )
    r_ambig = matcher_close.classify_slot_crop(b_frost, 0, mpl_cfg)
    assert r_ambig["state"] == "item"
    assert r_ambig["equip_id"] is None
    assert r_ambig["base_equip_id"] == 9101
    assert r_ambig["name"] == "Iron Treads"


def test_t0301_multiframe_voting_at_most_one_boots_catalog_and_gold_qa_flag() -> None:
    """T-0301: >=2 frame voting, disagreement->unread, >1 boots->unread conflicting slots only, gold->QA flag only."""
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    cfg = prof.postgame_items
    cat = _synthetic_catalog()

    blade = _draw_synthetic_icon("blade")
    shield = _draw_synthetic_icon("shield")
    orb = _draw_synthetic_icon("orb")
    boot1 = _draw_synthetic_icon("boot_base")
    boot2 = _draw_synthetic_icon("boot_other")

    matcher = PostgameItemMatcher(
        cat,
        extra_templates={9001: blade, 9002: shield, 9003: orb, 9101: boot1, 9102: boot2},
    )

    f1 = np.full((1080, 1920, 3), 235, dtype=np.uint8)
    f2 = np.full((1080, 1920, 3), 235, dtype=np.uint8)

    # Blue row 0: 3 agreeing expensive items (cost 9000 vs gold 5000 -> QA warning ONLY, items kept!),
    # slot 3 disagrees across frames (blade vs shield -> unread), slots 4-5 empty.
    for fr in (f1, f2):
        _stamp_slot(fr, cfg, "blue", 0, 0, blade)
        _stamp_slot(fr, cfg, "blue", 0, 1, shield)
        _stamp_slot(fr, cfg, "blue", 0, 2, orb)
    _stamp_slot(f1, cfg, "blue", 0, 3, blade)
    _stamp_slot(f2, cfg, "blue", 0, 3, shield)

    # Blue row 1: TWO distinct boots (Iron Treads + Wind Treads) + 1 normal item (Solar Edge):
    # conflicting boots slots 0 & 1 must become unread, while slot 2 (Solar Edge) stays intact!
    for fr in (f1, f2):
        _stamp_slot(fr, cfg, "blue", 1, 0, boot1)
        _stamp_slot(fr, cfg, "blue", 1, 1, boot2)
        _stamp_slot(fr, cfg, "blue", 1, 2, blade)

    # 1-frame call must refuse to vote (returns empty slots_by_row).
    one_res = read_scoreboard_final_items([(10.0, f1)], prof, matcher)
    assert one_res.slots_by_row == {}

    # 2-frame call votes all 10 rows.
    res = read_scoreboard_final_items(
        [(10.0, f1), (12.0, f2)],
        prof,
        matcher,
        player_gold_by_row={("blue", 0): 5000},
    )
    b0 = res.slots_by_row[("blue", 0)]
    assert [s["state"] for s in b0] == ["item", "item", "item", "unread", "empty", "empty"]
    assert [s["name"] for s in b0[:3]] == ["Solar Edge", "Aegis Wall", "Emerald Core"]
    # Gold QA warning logged, yet all 3 items preserved!
    assert any("exceeds gold" in w for w in res.qa_warnings)

    b1 = res.slots_by_row[("blue", 1)]
    assert b1[0]["state"] == "unread"
    assert b1[1]["state"] == "unread"
    assert b1[2]["state"] == "item" and b1[2]["name"] == "Solar Edge"
    assert any(">1 boots" in w for w in res.qa_warnings)


def test_t0301_catalog_existence_rejects_unknown_id() -> None:
    """T-0301: an item absent from the loaded catalog can never be emitted."""
    cat = _synthetic_catalog()
    blade = _draw_synthetic_icon("blade")
    # Build matcher, then drop 9001 from its catalog to simulate a non-catalog entry.
    matcher = PostgameItemMatcher(cat, extra_templates={9001: blade})
    del matcher.catalog[9001]
    mpl_cfg = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml").postgame_items
    assert matcher.classify_slot_crop(blade, 0, mpl_cfg)["state"] == "unread"


def test_t0315_single_concrete_frame_with_other_unread_stays_unread() -> None:
    """T-0315 (M2 #1): an item seen in only 1 frame while the other frame is `unread` must stay `unread`."""
    from draftvision.ocr.postgame_items import _unread_slot, _vote_slot_across_frames

    cat = _synthetic_catalog()
    item_frame = {
        "slot": 0,
        "state": "item",
        "equip_id": 9001,
        "base_equip_id": None,
        "name": "Solar Edge",
        "confidence": 0.96,
    }
    voted = _vote_slot_across_frames([item_frame, _unread_slot(0)], 0, cat)
    assert voted["state"] == "unread"
    assert voted["equip_id"] is None and voted["name"] is None

    # Control: when both frames agree concretely, the item IS accepted.
    voted_ok = _vote_slot_across_frames([item_frame, dict(item_frame)], 0, cat)
    assert voted_ok["state"] == "item" and voted_ok["equip_id"] == 9001

