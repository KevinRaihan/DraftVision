"""T-0302: Synthetic tests for end-of-game damage page reading, identity binding, and cross-checks.

Uses procedurally drawn portraits, synthetic bars, and made-up player names (Rule 23).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from draftvision.ocr.postgame_damage import (
    apply_bar_ratio_check,
    compare_team_stats_with_hud,
    cross_check_levels,
    read_damage_page,
)
from draftvision.profiles import load_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _draw_portrait(variant: int, size: Tuple[int, int] = (140, 80)) -> np.ndarray:
    """Draw a visually distinct synthetic portrait (zero game art)."""
    w, h = size
    img = np.full((h, w, 3), (30 + (variant * 37) % 140, 40 + (variant * 61) % 140, 50 + (variant * 83) % 140), dtype=np.uint8)
    if variant == 0:
        cv2.circle(img, (w // 3, h // 2), 26, (20, 230, 240), -1)
        cv2.rectangle(img, (w // 2, 10), (w - 10, h - 10), (200, 40, 60), -1)
    elif variant == 1:
        cv2.line(img, (0, 0), (w, h), (250, 250, 250), 10)
        cv2.line(img, (w, 0), (0, h), (40, 220, 40), 10)
    elif variant == 2:
        pts = np.array([[w // 2, 5], [w - 10, h - 5], [10, h - 5]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (240, 90, 20))
    elif variant == 3:
        for y in range(0, h, 14):
            cv2.rectangle(img, (0, y), (w, y + 6), (220, 220, 30), -1)
    elif variant == 4:
        for x in range(0, w, 18):
            cv2.rectangle(img, (x, 0), (x + 8, h), (180, 40, 230), -1)
    else:
        yy, xx = np.indices((h, w))
        pat = (((yy // 8) + (xx // 8)) % 2).astype(np.uint8) * 230 + 10
        noise = np.stack([pat, 240 - pat, pat], axis=-1)
        img = cv2.addWeighted(_draw_portrait(2, size), 0.25, noise, 0.75, 0.0)
    return img


def _stamp_norm(img: np.ndarray, x1_n: float, y1_n: float, x2_n: float, y2_n: float, patch: np.ndarray) -> None:
    h, w = img.shape[:2]
    x1, y1 = int(round(x1_n * w)), int(round(y1_n * h))
    x2, y2 = int(round(x2_n * w)), int(round(y2_n * h))
    img[y1:y2, x1:x2] = cv2.resize(patch, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)


def _draw_mpl_bar(img: np.ndarray, side: str, y_n: float, h_n: float, x_pair, fill_frac: float, color=(50, 160, 140)) -> None:
    h, w = img.shape[:2]
    x1, x2 = int(round(x_pair[0] * w)), int(round(x_pair[1] * w))
    y1, y2 = int(round(y_n * h)), int(round((y_n + h_n) * h))
    # Uniform light-grey unfilled track
    img[y1:y2, x1:x2] = (195, 195, 195)
    fw = int(round((x2 - x1) * max(0.0, min(1.0, fill_frac))))
    if fw > 0:
        if side == "blue":
            img[y1:y2, x1 : x1 + fw] = color
        else:
            img[y1:y2, x2 - fw : x2] = color


def _stamp_tag(img: np.ndarray, x1_n: float, y1_n: float, x2_n: float, y2_n: float, tag: Tuple[int, int, int]) -> None:
    h, w = img.shape[:2]
    x1, y1 = int(round(x1_n * w)), int(round(y1_n * h))
    x2, y2 = int(round(x2_n * w)), int(round(y2_n * h))
    # Fill the entire box with the unique tag color so upscaling/padding preserves the center pixel tag.
    img[y1:y2, x1:x2] = tag


def _tag_reader(tag_map: Dict[Tuple[int, int, int], Tuple[str, float]]):
    def _read(crop: np.ndarray) -> Tuple[Optional[str], float]:
        if crop.size == 0:
            return (None, 0.0)
        ch, cw = crop.shape[:2]
        px = crop[ch // 2, cw // 2]
        key = (int(px[0]), int(px[1]), int(px[2]))
        return tag_map.get(key, (None, 0.0))
    return _read


def test_t0302_binds_reordered_rows_by_portrait_and_rejects_unknown_or_name_conflict() -> None:
    """T-0302: damage rows bind by hero portrait + printed IGN, never by position alone."""
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    cfg = prof.postgame_damage

    sb_img = np.full((1080, 1920, 3), 235, dtype=np.uint8)
    dm_img = np.full((1080, 1920, 3), 235, dtype=np.uint8)

    # Stamp 5 distinct portraits on blue scoreboard rows 0..4
    for j in range(5):
        _stamp_norm(sb_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][j], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][j] + cfg["portrait_h"], _draw_portrait(j))

    # On damage page, REORDER blue rows:
    # dmg 0 -> portrait 3 (matches sb 3, IGN 'Kestrel')
    # dmg 1 -> portrait 0 (matches sb 0, IGN 'Bramble')
    # dmg 2 -> unknown portrait 99 (must stay unbound!)
    # dmg 3 -> portrait 1 (matches sb 1, BUT printed IGN 'WrongGuy' conflicts with 'Vex1' -> must be rejected!)
    # dmg 4 -> portrait 4 (matches sb 4, IGN 'Lumen')
    dmg_portraits = [3, 0, 99, 1, 4]
    for i, pv in enumerate(dmg_portraits):
        _stamp_norm(dm_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][i], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][i] + cfg["portrait_h"], _draw_portrait(pv))

    # Draw valid proportional bars + tag OCR values
    tag_map: Dict[Tuple[int, int, int], Tuple[str, float]] = {}
    dmg_vals = [50000, 40000, 30000, 25000, 20000]
    ign_texts = ["Kestrel", "Bramble", "", "WrongGuy", "Lumen"]
    for i in range(5):
        frac = dmg_vals[i] / 50000.0
        _draw_mpl_bar(dm_img, "blue", cfg["dealt_row_ys"][i], cfg["dmg_box_h"], cfg["blue_bar_x"], frac)
        _draw_mpl_bar(dm_img, "blue", cfg["taken_row_ys"][i], cfg["dmg_box_h"], cfg["blue_bar_x"], frac, color=(45, 45, 45))
        t_d = (10 + i, 20, 30)
        t_t = (10 + i, 21, 30)
        t_l = (10 + i, 22, 30)
        t_n = (10 + i, 23, 30)
        tag_map[t_d] = (str(dmg_vals[i]), 0.99)
        tag_map[t_t] = (str(dmg_vals[i] * 2), 0.99)
        tag_map[t_l] = ("15", 0.99)
        tag_map[t_n] = (ign_texts[i], 0.95)
        # Stamp tiny tag only inside the left number OCR box (doesn't touch bar right edge)
        _stamp_tag(dm_img, cfg["blue_dmg_x"][0], cfg["dealt_row_ys"][i], cfg["blue_dmg_x"][0] + 0.04, cfg["dealt_row_ys"][i] + cfg["dmg_box_h"], t_d)
        _stamp_tag(dm_img, cfg["blue_dmg_x"][0], cfg["taken_row_ys"][i], cfg["blue_dmg_x"][0] + 0.04, cfg["taken_row_ys"][i] + cfg["dmg_box_h"], t_t)
        _stamp_tag(dm_img, cfg["blue_level_x"][0], cfg["level_row_ys"][i], cfg["blue_level_x"][1], cfg["level_row_ys"][i] + cfg["level_box_h"], t_l)
        _stamp_tag(dm_img, cfg["blue_ign_x"][0], cfg["ign_row_ys"][i], cfg["blue_ign_x"][1], cfg["ign_row_ys"][i] + cfg["ign_box_h"], t_n)

    sb_identities = {
        ("blue", 0): ("Terizla", "Bramble"),
        ("blue", 1): ("Fanny", "Vex1"),
        ("blue", 2): ("Pharsa", "Orin"),
        ("blue", 3): ("Harith", "Kestrel"),
        ("blue", 4): ("Hylos", "Lumen"),
    }

    res = read_damage_page(
        [(100.0, dm_img), (102.0, dm_img.copy())],
        prof,
        _tag_reader(tag_map),
        scoreboard_frames=[(80.0, sb_img)],
        scoreboard_identities=sb_identities,
    )
    # Reordered rows bound to their TRUE scoreboard slots:
    assert res.players_by_sb_row[("blue", 3)].hero_damage == 50000
    assert res.players_by_sb_row[("blue", 0)].hero_damage == 40000
    assert res.players_by_sb_row[("blue", 4)].hero_damage == 20000
    # Unmatched portrait (sb 2) and conflicting IGN (sb 1) must NOT be bound!
    assert ("blue", 2) not in res.players_by_sb_row
    assert ("blue", 1) not in res.players_by_sb_row
    assert any("conflicts with printed IGN" in w for w in res.qa_warnings)


def test_t0302_bar_ratio_check_nulls_only_dropped_or_extra_digit() -> None:
    """T-0302: bar-length ratio check (15%) catches dropped/extra digits and NULLs ONLY that single value."""
    warns = []
    rows = [
        (("blue", 0), 50000, 1.00),
        (("blue", 1), 4000, 0.80),    # dropped digit! (4000 vs 40000 expected -> 90% error)
        (("blue", 2), 30000, 0.60),
        (("blue", 3), 20000, 0.40),
        (("blue", 4), 100000, 0.22),  # extra digit on short bar (< min_bar_check_frac=0.28)!
    ]
    checked = apply_bar_ratio_check(
        rows,
        bar_scale_scope="per_side",
        bar_ratio_tol=0.15,
        min_bar_check_frac=0.28,
        metric_name="hero_damage",
        qa_warnings=warns,
    )
    assert checked[("blue", 0)] == 50000
    assert checked[("blue", 1)] is None  # caught dropped digit
    assert checked[("blue", 2)] == 30000
    assert checked[("blue", 3)] == 20000
    assert checked[("blue", 4)] is None  # caught extra digit on short bar
    assert len(warns) == 2


def test_t0302_level_bounds_and_cross_page_conflict_nulls_level_only() -> None:
    """T-0302: level must be 1..15 and agree across every page that prints it."""
    warns = []
    assert cross_check_levels(15, 15, label="blue[0]", qa_warnings=warns) == 15
    assert cross_check_levels(14, None, label="blue[1]", qa_warnings=warns) == 14
    assert cross_check_levels(16, None, label="blue[2]", qa_warnings=warns) is None
    assert cross_check_levels(0, None, label="blue[3]", qa_warnings=warns) is None
    assert cross_check_levels(14, 15, label="blue[4]", qa_warnings=warns) is None
    assert any("level conflict" in w for w in warns)


def test_t0302_multiframe_disagreement_team_bounds_and_hud_qa_log_only() -> None:
    """T-0302: frame disagreement -> NULL, impossible team counts rejected, HUD diffs logged only."""
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    cfg = prof.postgame_damage

    f1 = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    f2 = np.full((1080, 1920, 3), 20, dtype=np.uint8)

    tag_map: Dict[Tuple[int, int, int], Tuple[str, float]] = {
        (51, 10, 10): ("8", 0.99),   # valid blue towers (agrees across f1 & f2)
        (52, 10, 10): ("12", 0.99),  # impossible red towers (> 9 -> rejected!)
        (53, 10, 10): ("2", 0.99),   # blue turtles f1
        (54, 10, 10): ("3", 0.99),   # blue turtles f2 (disagrees with f1 -> NULL!)
        (55, 10, 10): ("91", 0.99),  # impossible blue orange_buffs (> 35 -> rejected!)
        (56, 10, 10): ("11", 0.99),  # valid red purple_buffs
    }
    cy = cfg["center_stats_y"]
    ch = cfg["center_stat_h"]
    bx, rx = cfg["center_blue_x"], cfg["center_red_x"]

    for fr in (f1, f2):
        _stamp_tag(fr, bx[0], cy["towers"], bx[1], cy["towers"] + ch, (51, 10, 10))
        _stamp_tag(fr, rx[0], cy["towers"], rx[1], cy["towers"] + ch, (52, 10, 10))
        _stamp_tag(fr, bx[0], cy["orange_buffs"], bx[1], cy["orange_buffs"] + ch, (55, 10, 10))
        _stamp_tag(fr, rx[0], cy["purple_buffs"], rx[1], cy["purple_buffs"] + ch, (56, 10, 10))
    _stamp_tag(f1, bx[0], cy["turtles"], bx[1], cy["turtles"] + ch, (53, 10, 10))
    _stamp_tag(f2, bx[0], cy["turtles"], bx[1], cy["turtles"] + ch, (54, 10, 10))

    hud_counts = {"blue_turrets": 7, "red_turrets": 4, "blue_turtles": 2, "red_turtles": 1, "blue_lords": 1, "red_lords": 0}
    res = read_damage_page(
        [(100.0, f1), (102.0, f2)],
        prof,
        _tag_reader(tag_map),
        hud_final_counts=hud_counts,
    )
    assert res.team_stats["pg_blue_towers"] == 8
    assert res.team_stats["pg_red_towers"] is None        # > 9 rejected
    assert res.team_stats["pg_blue_turtles"] is None      # frame disagreement -> NULL
    assert res.team_stats["pg_blue_orange_buffs"] is None  # > 35 rejected
    assert res.team_stats["pg_red_purple_buffs"] == 11
    # HUD diff logged ONLY, neither page nor HUD overwritten:
    assert any("HUD diff (blue towers): page=8 vs hud=7" in w for w in res.qa_warnings)
    assert hud_counts["blue_turrets"] == 7

    # Direct compare_team_stats_with_hud check:
    w2 = []
    ts_small = {"pg_red_lords": 2}
    compare_team_stats_with_hud(ts_small, {"red_lords": 1}, w2)
    assert ts_small["pg_red_lords"] == 2
    assert len(w2) == 1 and "red lords" in w2[0]


def _draw_synthetic_tall_zero(*, with_ribbon_and_arrow: bool = True) -> np.ndarray:
    """Draw a synthetic tall condensed '0' (64x66) with optional grey ribbon and left green arrow."""
    crop = np.full((66, 64, 3), 235, dtype=np.uint8)
    if with_ribbon_and_arrow:
        # Faint grey animated silk ribbon across left side of background
        cv2.line(crop, (10, 0), (20, 65), (195, 195, 195), 7)
        # Green indicator arrow peeking in on the left edge
        cv2.fillPoly(crop, [np.array([[0, 26], [6, 33], [0, 40]], dtype=np.int32)], (50, 190, 60))
    # Tall condensed dark-charcoal '0' (18x48 with centered interior hole)
    cv2.rectangle(crop, (24, 9), (42, 57), (45, 45, 45), -1)
    cv2.rectangle(crop, (29, 16), (37, 50), (235, 235, 235), -1)
    return crop


def _draw_synthetic_two_digit_ten() -> np.ndarray:
    """Draw a synthetic two-digit condensed '10' (64x66) with two distinct tall glyphs."""
    crop = np.full((66, 64, 3), 235, dtype=np.uint8)
    # Glyph 1: '1'
    cv2.rectangle(crop, (14, 9), (22, 57), (45, 45, 45), -1)
    # Glyph 2: '0'
    cv2.rectangle(crop, (32, 9), (50, 57), (45, 45, 45), -1)
    cv2.rectangle(crop, (37, 16), (45, 50), (235, 235, 235), -1)
    return crop


def test_t0314_condensed_tall_zero_reads_zero_and_never_becomes_10() -> None:
    """T-0314: single tall condensed '0' rejects hallucinated '10', rejects 1-scale flukes, and reads 0 cleanly."""
    from draftvision.ocr.postgame_damage import _has_centered_zero_hole, _ocr_center_stat, _segment_condensed_digits

    zero_crop = _draw_synthetic_tall_zero(with_ribbon_and_arrow=True)
    clean, n_glyphs = _segment_condensed_digits(zero_crop)
    assert clean is not None and n_glyphs == 1
    assert _has_centered_zero_hole(clean) is True

    # 1. OCR hallucinating '10' on a 1-glyph tall '0' MUST be rejected (never stored as 10!).
    assert _ocr_center_stat(zero_crop, lambda _: ("10", 0.96), condensed=True, bounds=(0, 15)) is None

    # 2. Single-scale fluke (only 1 of 3 scales reads a digit) MUST be rejected in both clean and raw fallback paths.
    calls = {"n": 0}

    def _one_scale_only(_img: np.ndarray) -> Tuple[Optional[str], float]:
        calls["n"] += 1
        return ("3", 0.90) if calls["n"] == 1 else (None, 0.0)

    assert _ocr_center_stat(zero_crop, _one_scale_only, condensed=True, bounds=(0, 15)) is None

    flat_crop = np.full((66, 64, 3), 80, dtype=np.uint8)
    raw_calls = {"n": 0}

    def _raw_one_scale(_img: np.ndarray) -> Tuple[Optional[str], float]:
        raw_calls["n"] += 1
        return ("5", 0.90) if raw_calls["n"] == 1 else (None, 0.0)

    assert _ocr_center_stat(flat_crop, _raw_one_scale, condensed=True, bounds=(0, 15)) is None

    # 3. Clean tall '0' with soft OCR confirmation ('0' at 0.55 across >= 2 scales) + centered hole reads 0.
    assert _ocr_center_stat(zero_crop, lambda _: ("0", 0.55), condensed=True, bounds=(0, 15)) == 0

    # 4. Genuine two-digit '10' (2 tall glyphs) IS accepted as 10 when OCR agrees across scales.
    ten_crop = _draw_synthetic_two_digit_ten()
    clean10, n10 = _segment_condensed_digits(ten_crop)
    assert clean10 is not None and n10 == 2
    assert _ocr_center_stat(ten_crop, lambda _: ("10", 0.95), condensed=True, bounds=(0, 35)) == 10


def test_t0314_page_vs_hud_diff_gt_2_nulls_only_that_page_field() -> None:
    """T-0314: page tower/turtle/lord count differing from HUD final count by > 2 NULLs only that page field."""
    team_stats: Dict[str, Optional[int]] = {
        "pg_blue_towers": 9,       # vs HUD 6 -> diff 3 > 2 -> NULL
        "pg_red_towers": 8,        # vs HUD 7 -> diff 1 <= 2 -> KEEP
        "pg_blue_turtles": 2,      # vs HUD 2 -> diff 0 -> KEEP
        "pg_red_turtles": 3,       # vs HUD 0 -> diff 3 > 2 -> NULL
        "pg_blue_lords": 3,        # vs HUD 1 -> diff 2 <= 2 -> KEEP (boundary!)
        "pg_red_lords": 10,        # vs HUD 0 -> diff 10 > 2 -> NULL
        "pg_blue_orange_buffs": 12,  # buffs not compared to HUD -> KEEP
    }
    hud_counts: Dict[str, Optional[int]] = {
        "blue_turrets": 6,
        "red_turrets": 7,
        "blue_turtles": 2,
        "red_turtles": 0,
        "blue_lords": 1,
        "red_lords": 0,
    }
    warns: list[str] = []
    compare_team_stats_with_hud(team_stats, hud_counts, warns)

    assert team_stats["pg_blue_towers"] is None
    assert team_stats["pg_red_turtles"] is None
    assert team_stats["pg_red_lords"] is None
    assert team_stats["pg_red_towers"] == 8
    assert team_stats["pg_blue_turtles"] == 2
    assert team_stats["pg_blue_lords"] == 3
    assert team_stats["pg_blue_orange_buffs"] == 12
    # HUD dict itself must never be mutated.
    assert hud_counts == {
        "blue_turrets": 6,
        "red_turrets": 7,
        "blue_turtles": 2,
        "red_turtles": 0,
        "blue_lords": 1,
        "red_lords": 0,
    }
    assert sum("NULLed page field" in w for w in warns) == 3
    assert sum("logged only" in w for w in warns) == 2


def test_t0315_portrait_runner_up_margin_rejects_ambiguous_match() -> None:
    """T-0315 (M2 #2): portrait row binding must reject high-NCC matches whose margin over runner-up is < min_portrait_margin."""
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    cfg = prof.postgame_damage

    sb_img = np.full((1080, 1920, 3), 235, dtype=np.uint8)
    dm_img = np.full((1080, 1920, 3), 235, dtype=np.uint8)

    base = _draw_portrait(0)
    near_clone = base.copy()
    # Perturb only a small corner so NCC(base, near_clone) > 0.90 (best_sc >= 0.78, but margin < 0.15).
    near_clone[:16, :20] = (240, 240, 240)

    _stamp_norm(sb_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][0], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][0] + cfg["portrait_h"], base)
    _stamp_norm(sb_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][1], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][1] + cfg["portrait_h"], near_clone)
    for j in range(2, 5):
        _stamp_norm(sb_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][j], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][j] + cfg["portrait_h"], _draw_portrait(j))

    # On damage page: row 0 shows `base` (ambiguous vs sb[0] and sb[1]), row 2 shows distinct portrait 2.
    _stamp_norm(dm_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][0], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][0] + cfg["portrait_h"], base)
    _stamp_norm(dm_img, cfg["blue_portrait_x"][0], cfg["portrait_row_ys"][2], cfg["blue_portrait_x"][1], cfg["portrait_row_ys"][2] + cfg["portrait_h"], _draw_portrait(2))

    res = read_damage_page(
        [(100.0, dm_img), (102.0, dm_img.copy())],
        prof,
        lambda _: (None, 0.0),
        scoreboard_frames=[(80.0, sb_img)],
    )
    assert ("blue", 0) not in res.players_by_sb_row
    assert ("blue", 1) not in res.players_by_sb_row
    assert ("blue", 2) in res.players_by_sb_row


def test_t0315_turtle_and_lord_bounds_reject_out_of_range_without_hud() -> None:
    """T-0315 (M2 #3): `_TEAM_STAT_BOUNDS` rejects turtles > 3 and lords > 15 even when HUD counts are absent."""
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    cfg = prof.postgame_damage

    f1 = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    f2 = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    tag_map: Dict[Tuple[int, int, int], Tuple[str, float]] = {
        (61, 10, 10): ("4", 0.99),   # impossible blue turtles (> 3 -> None)
        (62, 10, 10): ("3", 0.99),   # valid red turtles (<= 3 -> 3)
        (63, 10, 10): ("16", 0.99),  # impossible blue lords (> 15 -> None)
        (64, 10, 10): ("5", 0.99),   # valid red lords (<= 15 -> 5)
    }
    cy = cfg["center_stats_y"]
    ch = cfg["center_stat_h"]
    bx, rx = cfg["center_blue_x"], cfg["center_red_x"]
    for fr in (f1, f2):
        _stamp_tag(fr, bx[0], cy["turtles"], bx[1], cy["turtles"] + ch, (61, 10, 10))
        _stamp_tag(fr, rx[0], cy["turtles"], rx[1], cy["turtles"] + ch, (62, 10, 10))
        _stamp_tag(fr, bx[0], cy["lords"], bx[1], cy["lords"] + ch, (63, 10, 10))
        _stamp_tag(fr, rx[0], cy["lords"], rx[1], cy["lords"] + ch, (64, 10, 10))

    res = read_damage_page(
        [(100.0, f1), (102.0, f2)],
        prof,
        _tag_reader(tag_map),
        hud_final_counts=None,
    )
    assert res.team_stats["pg_blue_turtles"] is None
    assert res.team_stats["pg_red_turtles"] == 3
    assert res.team_stats["pg_blue_lords"] is None
    assert res.team_stats["pg_red_lords"] == 5




def test_t0330_zero_needs_agreeing_scales_and_one_centred_hole() -> None:
    """T-0330: scales that disagree store nothing, and a soft '0' needs the tall centred hole of a printed 0."""
    from draftvision.ocr.postgame_damage import _ocr_center_stat

    def bar(*holes: Tuple[int, int]) -> np.ndarray:
        crop = np.full((66, 64, 3), 235, dtype=np.uint8)
        cv2.rectangle(crop, (24, 9), (42, 57), (45, 45, 45), -1)
        for top, bottom in holes:
            cv2.rectangle(crop, (29, top), (37, bottom), (235, 235, 235), -1)
        return crop

    def soft_zero(_img: np.ndarray) -> Tuple[Optional[str], float]:
        return ("0", 0.55)

    seq = iter([("3", 0.9), ("8", 0.9), ("3", 0.9)])
    assert _ocr_center_stat(bar((16, 50)), lambda _: next(seq, (None, 0.0)), condensed=True, bounds=(0, 15)) is None

    assert _ocr_center_stat(bar((16, 50)), soft_zero, condensed=True, bounds=(0, 15)) == 0
    assert _ocr_center_stat(bar(), soft_zero, condensed=True, bounds=(0, 15)) is None  # solid, like a 1
    assert _ocr_center_stat(bar((15, 28)), soft_zero, condensed=True, bounds=(0, 15)) is None  # high hole, like a 9
    assert _ocr_center_stat(bar((38, 51)), soft_zero, condensed=True, bounds=(0, 15)) is None  # low hole, like a 6
