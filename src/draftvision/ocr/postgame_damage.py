"""End-of-game damage page reader with identity binding and cross-checks (T-0302).

Reads from the settled damage-page frames selected by `postgame_screens`:
- Per player: `hero_damage`, `damage_taken`, `level` (1..15). `turret_damage` stays NULL.
- Per team: `pg_{blue,red}_{towers,turtles,lords,orange_buffs,purple_buffs}` (never overwrites HUD).

Cross-checks (Rule 21 — each NULLs only the single failing field and has a failing test if removed):
1. Hero-portrait + printed-name identity binding to scoreboard rows (never position alone);
   an unbound or conflicting row gets `hero_damage=None, damage_taken=None`.
2. Within-page bar-length ratio check (tolerance 15%): catches dropped/extra digits and NULLs
   only the failing damage field.
3. Level range check (1..15) + cross-page level consistency against scoreboard; disagreement
   NULLs `level` only.
4. Multi-frame voting across settled damage frames; disagreement across frames NULLs that field.
5. Game-rules bounds on team stats (towers 0..9, turtles 0..3, lords 0..15, buffs 0..35) plus
   condensed-digit foreground segmentation & glyph-count check so a single tall '0' cannot read as '10' (T-0314).
6. Page towers/turtles/lords vs HUD final counts: diffs of 1-2 are logged to QA only (late takes after
   the last HUD frame), while diffs > 2 NULL only that single page field (never overwriting HUD; T-0314).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.profiles import LayoutProfile

TextReader = Callable[[np.ndarray], Tuple[Optional[str], float]]

_TEAM_STAT_BOUNDS: Dict[str, Tuple[int, int]] = {
    "towers": (0, 9),
    "turtles": (0, 3),
    "lords": (0, 15),
    "orange_buffs": (0, 35),
    "purple_buffs": (0, 35),
}


@dataclass
class DamagePlayerReading:
    """Damage-page values bound to a scoreboard row `(side, sb_row_idx)`."""

    side: str
    sb_row_idx: int
    dmg_row_idx: int
    hero_damage: Optional[int] = None
    damage_taken: Optional[int] = None
    level: Optional[int] = None


@dataclass
class DamagePageResult:
    """Aggregated damage-page readings ready to persist into `vod_player_postgame` & `vod_matches`."""

    players_by_sb_row: Dict[Tuple[str, int], DamagePlayerReading] = field(default_factory=dict)
    team_stats: Dict[str, Optional[int]] = field(default_factory=dict)  # e.g. "pg_blue_towers" -> int
    qa_warnings: List[str] = field(default_factory=list)
    frames_used: int = 0

    def has_player_damage(self) -> bool:
        return any(
            (r.hero_damage is not None or r.damage_taken is not None)
            for r in self.players_by_sb_row.values()
        )


def _crop_box(frame_bgr: np.ndarray, x1_n: float, y1_n: float, x2_n: float, y2_n: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(x1_n * w))))
    y1 = max(0, min(h - 1, int(round(y1_n * h))))
    x2 = max(x1 + 1, min(w, int(round(x2_n * w))))
    y2 = max(y1 + 1, min(h, int(round(y2_n * h))))
    return frame_bgr[y1:y2, x1:x2]


def _fold_name(value: Optional[str]) -> str:
    if not value:
        return ""
    cleaned = "".join(ch for ch in str(value).lower() if ch.isalnum())
    return cleaned.translate(str.maketrans("1i0", "llo"))


def _has_real_name(folded: str) -> bool:
    return sum(1 for ch in folded if ch.isalpha()) >= 2


def _names_compatible(a: Optional[str], b: Optional[str]) -> bool:
    fa, fb = _fold_name(a), _fold_name(b)
    if not _has_real_name(fa) or not _has_real_name(fb):
        return True
    if fa == fb:
        return True
    # Allow minor OCR trim or adjacent lane-icon character when both names are >= 4 chars.
    if len(fa) >= 4 and len(fb) >= 4 and (fa in fb or fb in fa):
        return True
    # Allow 1-character edit difference for >= 4-char names.
    if len(fa) >= 4 and len(fb) >= 4 and abs(len(fa) - len(fb)) <= 1:
        mismatches = sum(1 for ca, cb in zip(fa, fb, strict=False) if ca != cb) + abs(len(fa) - len(fb))
        if mismatches <= 1:
            return True
    return False


def _norm_portrait(frame_bgr: np.ndarray, x1_n: float, y_n: float, x2_n: float, h_n: float) -> Optional[np.ndarray]:
    crop = _crop_box(frame_bgr, x1_n, y_n, x2_n, y_n + h_n)
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    small = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    std = float(small.std())
    if std < 1e-4:
        return None
    return (small - float(small.mean())) / std


def _ocr_int(
    crop_bgr: np.ndarray,
    text_reader: TextReader,
    *,
    upscale: float = 2.0,
    min_conf: float = 0.65,
    try_clahe: bool = False,
) -> Optional[int]:
    if crop_bgr.size == 0:
        return None
    img = (
        cv2.resize(crop_bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        if upscale > 1.0
        else crop_bgr
    )
    txt, conf = text_reader(img)
    val = _parse_int_str(txt)
    if val is not None and conf >= min_conf:
        return val
    if try_clahe:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)
        best_v, best_c = (val, conf) if val is not None else (None, 0.0)
        for cand in (cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR), cv2.cvtColor(255 - clahe, cv2.COLOR_GRAY2BGR)):
            t2, c2 = text_reader(cand)
            v2 = _parse_int_str(t2)
            if v2 is not None and c2 > best_c:
                best_v, best_c = v2, c2
        if best_v is not None and best_c >= min_conf:
            return best_v
    return None


def _parse_int_str(txt: Optional[str]) -> Optional[int]:
    if not txt:
        return None
    s = re.sub(r"[^0-9]", "", str(txt))
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _segment_condensed_digits(crop_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], int]:
    """Segment tall condensed center-column digits into a clean black-on-white crop and glyph count (T-0314).

    Removes low-contrast animated background ribbons and peeking edge arrows so single tall '0'
    glyphs read cleanly and cannot be misread as two-digit numbers like '10'.
    """
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return (None, 0)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x_m = min(4, w // 6)
    top_bot = np.concatenate([gray[:3, x_m : w - x_m].ravel(), gray[-3:, x_m : w - x_m].ravel()])
    bg_med = float(np.median(top_bot))
    if bg_med > 140.0:
        b, g, r = cv2.split(crop_bgr.astype(np.float32))
        is_green = (g - np.maximum(r, b)) > 20.0
        score = bg_med - gray
        score[is_green] = 0.0
        thr = max(48.0, min(95.0, float(np.percentile(score, 98)) * 0.48))
        mask = (score >= thr).astype(np.uint8) * 255
    else:
        pos = np.clip(gray - bg_med, 0.0, 255.0)
        neg = np.clip(bg_med - gray, 0.0, 255.0)
        y_m = min(4, h // 6)
        c_pos = float(np.percentile(pos[y_m : h - y_m, x_m : w - x_m], 97))
        c_neg = float(np.percentile(neg[y_m : h - y_m, x_m : w - x_m], 97))
        if c_pos >= max(35.0, c_neg * 1.2):
            mask = (pos >= max(30.0, c_pos * 0.45)).astype(np.uint8) * 255
        elif c_neg >= 10.0:
            mask = (neg >= max(8.0, c_neg * 0.45)).astype(np.uint8) * 255
        else:
            return (None, 0)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept: List[Tuple[int, int, int, int, int]] = []
    for i in range(1, n_lbl):
        x, y, bw, bh = (int(stats[i, k]) for k in range(4))
        if bh < int(h * 0.48) or bh > int(h * 0.94) or bw < 4 or bw > int(w * 0.65):
            continue
        if (x <= 1 or (x + bw) >= w - 1) and bw < int(w * 0.20):
            continue
        kept.append((x, y, bw, bh, i))
    if not kept or len(kept) > 2:
        return (None, 0)
    kept.sort(key=lambda c: c[0])
    clean_mask = np.zeros((h, w), dtype=np.uint8)
    for _, _, _, _, idx in kept:
        clean_mask[labels == idx] = 255
    x0 = max(0, min(c[0] for c in kept) - 4)
    y0 = max(0, min(c[1] for c in kept) - 4)
    x1 = min(w, max(c[0] + c[2] for c in kept) + 4)
    y1 = min(h, max(c[1] + c[3] for c in kept) + 4)
    sub = clean_mask[y0:y1, x0:x1]
    return (cv2.cvtColor(255 - sub, cv2.COLOR_GRAY2BGR), len(kept))


def _has_centered_zero_hole(clean_bgr: np.ndarray) -> bool:
    """Return True when a single segmented digit has one tall vertically centered interior hole (printed '0')."""
    gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    fg = (gray < 128).astype(np.uint8) * 255
    ys, xs = np.where(fg > 0)
    if len(ys) == 0:
        return False
    sub = fg[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    sh, sw = sub.shape
    if sh < 12 or sw < 6:
        return False
    inv = cv2.copyMakeBorder(255 - sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    nh, _, st, cent = cv2.connectedComponentsWithStats(inv, connectivity=4)
    ih, iw = inv.shape
    holes: List[Tuple[float, float]] = []
    for i in range(1, nh):
        hx, hy, hw, hh, ha = (int(st[i, k]) for k in range(5))
        if hx > 0 and hy > 0 and (hx + hw) < iw and (hy + hh) < ih and ha >= 10:
            cy_frac = (float(cent[i][1]) - 1.0) / float(sh)
            hh_frac = float(hh) / float(sh)
            holes.append((cy_frac, hh_frac))
    if len(holes) != 1:
        return False
    cy_frac, hh_frac = holes[0]
    return (0.40 <= cy_frac <= 0.60) and (hh_frac >= 0.48)


def _ocr_center_stat(
    crop_bgr: np.ndarray,
    text_reader: TextReader,
    *,
    condensed: bool,
    bounds: Tuple[int, int],
) -> Optional[int]:
    """Read one center-column team stat integer, enforcing MLBB game-rules bounds."""
    if crop_bgr.size == 0:
        return None
    lo, hi = bounds
    if not condensed:
        up = cv2.resize(crop_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        t, c = text_reader(up)
        val = _parse_int_str(t)
        if val is not None and c >= 0.65 and lo <= val <= hi:
            return val
        return None

    # MPL tall condensed center numerals (T-0314):
    # 1. Clean segmented black-on-white pass eliminates background ribbons/arrows and enforces
    #    digit count == segmented glyph count so a single tall '0' can never read as '10'.
    clean, n_glyphs = _segment_condensed_digits(crop_bgr)
    if clean is not None and n_glyphs > 0:
        clean_reads: List[int] = []
        zero_soft_hits = 0
        for fx, fy in ((1.2, 1.0), (1.4, 1.0), (1.7, 1.0)):
            up = cv2.resize(clean, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)
            up = cv2.GaussianBlur(up, (3, 3), 0.6)
            pad = cv2.copyMakeBorder(up, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            t, c = text_reader(pad)
            if not t:
                continue
            ts = t.strip().replace("O", "0").replace("o", "0")
            if c >= 0.65 and ts.isdigit() and len(ts) == n_glyphs:
                v = int(ts)
                if lo <= v <= hi:
                    clean_reads.append(v)
            if n_glyphs == 1 and c >= 0.45 and ts == "0":
                zero_soft_hits += 1
        if len(clean_reads) >= 2 and len(set(clean_reads)) == 1:
            return clean_reads[0]
        if n_glyphs == 1 and lo <= 0 <= hi and zero_soft_hits >= 2 and _has_centered_zero_hole(clean):
            return 0

    # 2. Fallback to raw multi-scale de-condensed OCR, requiring >= 2 agreeing scales and
    #    matching segmented glyph count when segmentation succeeded.
    reads: List[int] = []
    for fx, fy in ((1.8, 1.2), (2.2, 1.2), (2.6, 1.2)):
        up = cv2.resize(crop_bgr, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)
        border_px = np.concatenate([up[0, :, :], up[-1, :, :]], axis=0)
        bg = tuple(int(v) for v in np.median(border_px, axis=0))
        pad = cv2.copyMakeBorder(up, 18, 18, 26, 26, cv2.BORDER_CONSTANT, value=bg)
        t, c = text_reader(pad)
        if t and c >= 0.72:
            ts = t.strip().replace("O", "0").replace("o", "0")
            if ts.isdigit() and len(ts) <= 2:
                if n_glyphs > 0 and len(ts) != n_glyphs:
                    continue
                v = int(ts)
                if lo <= v <= hi:
                    reads.append(v)
    if len(reads) >= 2 and len(set(reads)) == 1:
        return reads[0]
    return None


def _measure_bar_fraction(
    frame_bgr: np.ndarray,
    side: str,
    y_n: float,
    h_n: float,
    x_pair: Sequence[float],
    bar_style: str,
) -> float:
    """Measure normalized bar fill fraction in [0.0, 1.0] without hardcoded theme colors."""
    x1_n, x2_n = float(x_pair[0]), float(x_pair[1])
    crop = _crop_box(frame_bgr, x1_n, y_n, x2_n, y_n + h_n)
    ch, cw = crop.shape[:2]
    if ch < 6 or cw < 16:
        return 0.0
    # Trim top/bottom 15% and left/right 4px so box borders don't pollute column medians.
    y_pad = max(1, int(round(ch * 0.14)))
    x_pad = min(4, cw // 10)
    strip = crop[y_pad : ch - y_pad, x_pad : cw - x_pad].astype(np.float32)
    if strip.size == 0:
        return 0.0
    if side == "red":
        strip = strip[:, ::-1]
    col_med = np.median(strip, axis=0)  # (W, 3)

    if bar_style == "light_track":
        # Unfilled track is uniform neutral light-grey on the right end (low chroma, bright > 140).
        right_col = np.median(col_med[-min(6, len(col_med)) :], axis=0)
        is_right_track = (float(right_col.max() - right_col.min()) < 30.0) and (float(right_col.mean()) > 140.0)
        if not is_right_track:
            return 1.0
        dist = np.linalg.norm(col_med - right_col[None, :], axis=1)
        filled = np.where(dist > 22.0)[0]
        return float(filled[-1] + 1) / float(len(col_med)) if len(filled) else 0.0

    # dark_bg (M6): filled orange/purple/beige bars stand out brightly against dark background.
    is_bar = (col_med.max(axis=1) > 120.0) & (col_med.mean(axis=1) > 78.0)
    filled = np.where(is_bar)[0]
    return float(filled[-1] + 1) / float(len(col_med)) if len(filled) else 0.0


def _vote_int(values: Sequence[Optional[int]]) -> Optional[int]:
    """Vote an integer across settled frames; any concrete disagreement -> None."""
    concrete = [v for v in values if v is not None]
    if not concrete:
        return None
    if len(set(concrete)) > 1:
        return None
    return concrete[0]


def _bind_damage_rows_for_side(
    damage_frame: np.ndarray,
    side: str,
    cfg: Mapping[str, Any],
    text_reader: TextReader,
    *,
    scoreboard_frame: Optional[np.ndarray],
    scoreboard_identities: Optional[Mapping[Tuple[str, int], Tuple[Optional[str], Optional[str]]]],
    qa_warnings: List[str],
) -> Dict[int, int]:
    """Bind each damage-page row index `dmg_row -> sb_row` by hero portrait + printed name (never position alone)."""
    p_ys = cfg.get("portrait_row_ys") or ()
    p_h = float(cfg.get("portrait_h", 0.07))
    px_pair = cfg.get("blue_portrait_x") if side == "blue" else cfg.get("red_portrait_x")
    min_ncc = float(cfg.get("min_portrait_ncc", 0.78))
    min_margin = float(cfg.get("min_portrait_margin", 0.15))

    ign_ys = cfg.get("ign_row_ys") or ()
    ign_h = float(cfg.get("ign_box_h", 0.032))
    ign_x = cfg.get("blue_ign_x") if side == "blue" else cfg.get("red_ign_x")

    # Read printed IGN on damage page rows when coordinates are available.
    dmg_igns: Dict[int, Optional[str]] = {}
    if len(ign_ys) == 5 and isinstance(ign_x, (list, tuple)) and len(ign_x) == 2:
        for i in range(5):
            crop = _crop_box(damage_frame, float(ign_x[0]), float(ign_ys[i]), float(ign_x[1]), float(ign_ys[i]) + ign_h)
            t, c = text_reader(crop)
            dmg_igns[i] = t.strip() if (t and c >= 0.72 and len(t.strip()) >= 2) else None

    binding: Dict[int, int] = {}

    # Primary: 5x5 hero-portrait visual NCC matrix against the scoreboard frame.
    if (
        scoreboard_frame is not None
        and len(p_ys) == 5
        and isinstance(px_pair, (list, tuple))
        and len(px_pair) == 2
    ):
        px1, px2 = float(px_pair[0]), float(px_pair[1])
        sb_patches = [_norm_portrait(scoreboard_frame, px1, float(p_ys[j]), px2, p_h) for j in range(5)]
        dm_patches = [_norm_portrait(damage_frame, px1, float(p_ys[i]), px2, p_h) for i in range(5)]

        # Score every (dmg_row, sb_row) pair and take confident unique matches.
        used_sb: set[int] = set()
        candidates: List[Tuple[float, float, int, int]] = []
        for i in range(5):
            dp = dm_patches[i]
            if dp is None:
                continue
            row_scores: List[Tuple[float, int]] = []
            for j in range(5):
                sp = sb_patches[j]
                if sp is None:
                    continue
                row_scores.append((float(np.mean(dp * sp)), j))
            row_scores.sort(key=lambda it: it[0], reverse=True)
            if not row_scores:
                continue
            best_sc, best_j = row_scores[0]
            second_sc = row_scores[1][0] if len(row_scores) > 1 else -1.0
            if best_sc >= min_ncc and (best_sc - second_sc) >= min_margin:
                candidates.append((best_sc, best_sc - second_sc, i, best_j))

        candidates.sort(key=lambda it: it[0], reverse=True)
        for best_sc, _, dmg_i, sb_j in candidates:
            if dmg_i in binding or sb_j in used_sb:
                continue
            # Cross-check against printed IGN when scoreboard identity is also known.
            if scoreboard_identities and (side, sb_j) in scoreboard_identities:
                _, sb_ign = scoreboard_identities[(side, sb_j)]
                d_ign = dmg_igns.get(dmg_i)
                if d_ign and sb_ign and not _names_compatible(d_ign, sb_ign):
                    qa_warnings.append(
                        f"postgame_damage {side}[{dmg_i}]: portrait->sb[{sb_j}] (ncc={best_sc:.2f}) "
                        f"conflicts with printed IGN {d_ign!r} vs {sb_ign!r}; leaving row unbound"
                    )
                    continue
            binding[dmg_i] = sb_j
            used_sb.add(sb_j)
        return binding

    # Fallback when no scoreboard frame image is provided: bind strictly by printed IGN/hero name (never position).
    if scoreboard_identities:
        used_sb = set()
        for dmg_i, d_ign in dmg_igns.items():
            if not d_ign:
                continue
            matches = [
                sb_j
                for (s, sb_j), (_, sb_ign) in scoreboard_identities.items()
                if s == side and sb_j not in used_sb and sb_ign and _names_compatible(d_ign, sb_ign)
            ]
            if len(matches) == 1:
                binding[dmg_i] = matches[0]
                used_sb.add(matches[0])
    return binding


def apply_bar_ratio_check(
    values_and_bars: List[Tuple[Tuple[str, int], Optional[int], float]],
    *,
    bar_scale_scope: str,
    bar_ratio_tol: float,
    min_bar_check_frac: float,
    metric_name: str,
    qa_warnings: List[str],
) -> Dict[Tuple[str, int], Optional[int]]:
    """Verify damage integers match within-page bar-length ratios within `bar_ratio_tol` (15%).

    NULLs ONLY the failing damage field (Rule 21), leaving every other field and row intact.
    """
    out: Dict[Tuple[str, int], Optional[int]] = {k: v for k, v, _ in values_and_bars}
    groups: List[List[Tuple[Tuple[str, int], Optional[int], float]]] = []
    if bar_scale_scope == "per_side":
        for side in ("blue", "red"):
            groups.append([row for row in values_and_bars if row[0][0] == side])
    else:
        groups.append(list(values_and_bars))

    for grp in groups:
        anchor_scales = [
            float(val) / bar_f
            for _, val, bar_f in grp
            if val is not None and val > 0 and bar_f >= min_bar_check_frac
        ]
        if len(anchor_scales) < 2:
            continue
        med_scale = float(np.median(anchor_scales))
        if med_scale <= 0.0:
            continue
        for key, val, bar_f in grp:
            if val is None:
                continue
            if bar_f >= min_bar_check_frac:
                pred = med_scale * bar_f
                rel_err = abs(float(val) - pred) / max(float(val), pred, 1.0)
                if rel_err > bar_ratio_tol:
                    out[key] = None
                    qa_warnings.append(
                        f"postgame_damage {key[0]}[{key[1]}] {metric_name}={val} failed bar-ratio check "
                        f"(bar={bar_f:.3f}, pred={pred:.0f}, err={rel_err:.1%} > {bar_ratio_tol:.0%}); NULLed"
                    )
            else:
                # Even when a short bar hits the text-width floor, an extra digit (e.g. 10x too large)
                # cannot exceed the bar-floor ceiling.
                ceil_val = med_scale * (min_bar_check_frac + bar_ratio_tol)
                if float(val) > ceil_val:
                    out[key] = None
                    qa_warnings.append(
                        f"postgame_damage {key[0]}[{key[1]}] {metric_name}={val} exceeds short-bar ceiling "
                        f"{ceil_val:.0f} (bar={bar_f:.3f}); NULLed"
                    )
    return out


def read_levels_from_frames(
    frames: Sequence[Tuple[float, np.ndarray]],
    profile: LayoutProfile,
    text_reader: TextReader,
) -> Dict[Tuple[str, int], Optional[int]]:
    """Read player levels (1..15) per visual row `(side, row_idx)` across settled frames."""
    cfg = profile.postgame_damage
    out: Dict[Tuple[str, int], Optional[int]] = {}
    if not cfg or not frames:
        return out
    lv_ys = cfg.get("level_row_ys") or ()
    lv_h = float(cfg.get("level_box_h", 0.032))
    blue_x = cfg.get("blue_level_x")
    red_x = cfg.get("red_level_x")
    if len(lv_ys) != 5 or not blue_x or not red_x:
        return out

    for side, x_pair in (("blue", blue_x), ("red", red_x)):
        x1, x2 = float(x_pair[0]), float(x_pair[1])
        for row_idx in range(5):
            y1 = float(lv_ys[row_idx])
            per_frame: List[Optional[int]] = []
            for _, img in frames:
                crop = _crop_box(img, x1, y1, x2, y1 + lv_h)
                v = _ocr_int(crop, text_reader, upscale=3.0, min_conf=0.65, try_clahe=True)
                if v is not None and 1 <= v <= 15:
                    per_frame.append(v)
                else:
                    per_frame.append(None)
            out[(side, row_idx)] = _vote_int(per_frame)
    return out


def cross_check_levels(
    damage_level: Optional[int],
    scoreboard_level: Optional[int],
    *,
    label: str,
    qa_warnings: List[str],
) -> Optional[int]:
    """Enforce `1 <= level <= 15` and agreement across every page that prints level (NULL level only on conflict)."""
    d_lv = damage_level if (damage_level is not None and 1 <= damage_level <= 15) else None
    s_lv = scoreboard_level if (scoreboard_level is not None and 1 <= scoreboard_level <= 15) else None
    if d_lv is not None and s_lv is not None:
        if d_lv != s_lv:
            qa_warnings.append(
                f"postgame_damage {label}: level conflict damage={d_lv} vs scoreboard={s_lv}; NULLing level"
            )
            return None
        return d_lv
    return d_lv if d_lv is not None else s_lv


def compare_team_stats_with_hud(
    team_stats: Dict[str, Optional[int]],
    hud_final_counts: Optional[Mapping[str, Optional[int]]],
    qa_warnings: List[str],
    *,
    max_hud_diff: int = 2,
) -> None:
    """Compare damage-page towers/turtles/lords against HUD final counts (T-0314).

    - Differences of 1..`max_hud_diff` (default 2) are logged to QA only (late takes after the
      final HUD sample); neither page nor HUD is overwritten.
    - Differences strictly greater than `max_hud_diff` NULL ONLY that single damage-page field
      (Rule 21), never touching the HUD counts or other team-stat fields.
    """
    if not hud_final_counts:
        return
    pairs = (
        ("pg_blue_towers", "blue_turrets", "blue towers"),
        ("pg_red_towers", "red_turrets", "red towers"),
        ("pg_blue_turtles", "blue_turtles", "blue turtles"),
        ("pg_red_turtles", "red_turtles", "red turtles"),
        ("pg_blue_lords", "blue_lords", "blue lords"),
        ("pg_red_lords", "red_lords", "red lords"),
    )
    for pg_col, hud_col, label in pairs:
        pg_v = team_stats.get(pg_col)
        hud_v = hud_final_counts.get(hud_col)
        if pg_v is not None and hud_v is not None and int(pg_v) != int(hud_v):
            diff = abs(int(pg_v) - int(hud_v))
            if diff > max_hud_diff:
                team_stats[pg_col] = None
                qa_warnings.append(
                    f"postgame_damage vs HUD diff ({label}): page={pg_v} vs hud={hud_v} "
                    f"(diff={diff} > {max_hud_diff}); NULLed page field"
                )
            else:
                qa_warnings.append(
                    f"postgame_damage vs HUD diff ({label}): page={pg_v} vs hud={hud_v} (logged only)"
                )


def read_damage_page(
    damage_frames: Sequence[Tuple[float, np.ndarray]],
    profile: LayoutProfile,
    text_reader: TextReader,
    *,
    scoreboard_frames: Optional[Sequence[Tuple[float, np.ndarray]]] = None,
    scoreboard_identities: Optional[Mapping[Tuple[str, int], Tuple[Optional[str], Optional[str]]]] = None,
    hud_final_counts: Optional[Mapping[str, Optional[int]]] = None,
) -> DamagePageResult:
    """Read player damage dealt/taken, levels, and team stats from settled damage-page frames."""
    cfg = profile.postgame_damage
    res = DamagePageResult(frames_used=len(damage_frames))
    if not cfg or not damage_frames:
        return res

    dealt_ys = cfg.get("dealt_row_ys") or ()
    taken_ys = cfg.get("taken_row_ys") or ()
    dmg_h = float(cfg.get("dmg_box_h", 0.030))
    blue_dx = cfg.get("blue_dmg_x")
    red_dx = cfg.get("red_dmg_x")
    blue_bx = cfg.get("blue_bar_x")
    red_bx = cfg.get("red_bar_x")
    if len(dealt_ys) != 5 or len(taken_ys) != 5 or not blue_dx or not red_dx or not blue_bx or not red_bx:
        return res

    sb_ref_frame = scoreboard_frames[0][1] if scoreboard_frames else None
    sb_levels = read_levels_from_frames(scoreboard_frames, profile, text_reader) if scoreboard_frames else {}
    dmg_levels = read_levels_from_frames(damage_frames, profile, text_reader)

    # 1. Bind damage-page rows to scoreboard rows by hero portrait (+ IGN cross-check).
    ref_dmg_frame = damage_frames[0][1]
    row_binding: Dict[Tuple[str, int], int] = {}
    for side in ("blue", "red"):
        side_bind = _bind_damage_rows_for_side(
            ref_dmg_frame,
            side,
            cfg,
            text_reader,
            scoreboard_frame=sb_ref_frame,
            scoreboard_identities=scoreboard_identities,
            qa_warnings=res.qa_warnings,
        )
        for dmg_i, sb_j in side_bind.items():
            row_binding[(side, dmg_i)] = sb_j

    # 2. Read damage dealt & damage taken integers + bar fill fractions across frames.
    bar_style = str(cfg.get("bar_style") or "light_track")
    bar_scope = str(cfg.get("bar_scale_scope") or "per_side")
    bar_tol = float(cfg.get("bar_ratio_tol", 0.15))
    min_bar_f = float(cfg.get("min_bar_check_frac", 0.25))

    dealt_rows: List[Tuple[Tuple[str, int], Optional[int], float]] = []
    taken_rows: List[Tuple[Tuple[str, int], Optional[int], float]] = []

    for side, dx_pair, bx_pair in (("blue", blue_dx, blue_bx), ("red", red_dx, red_bx)):
        dx1, dx2 = float(dx_pair[0]), float(dx_pair[1])
        for dmg_i in range(5):
            y_d = float(dealt_ys[dmg_i])
            y_t = float(taken_ys[dmg_i])
            d_reads: List[Optional[int]] = []
            t_reads: List[Optional[int]] = []
            d_bars: List[float] = []
            t_bars: List[float] = []
            for _, fr in damage_frames:
                d_reads.append(_ocr_int(_crop_box(fr, dx1, y_d, dx2, y_d + dmg_h), text_reader, upscale=2.0))
                t_reads.append(_ocr_int(_crop_box(fr, dx1, y_t, dx2, y_t + dmg_h), text_reader, upscale=2.0))
                d_bars.append(_measure_bar_fraction(fr, side, y_d, dmg_h, bx_pair, bar_style))
                t_bars.append(_measure_bar_fraction(fr, side, y_t, dmg_h, bx_pair, bar_style))
            dealt_rows.append(((side, dmg_i), _vote_int(d_reads), float(np.median(d_bars))))
            taken_rows.append(((side, dmg_i), _vote_int(t_reads), float(np.median(t_bars))))

    # 3. Within-page bar-length ratio cross-check (NULLs only the single failing field).
    checked_dealt = apply_bar_ratio_check(
        dealt_rows,
        bar_scale_scope=bar_scope,
        bar_ratio_tol=bar_tol,
        min_bar_check_frac=min_bar_f,
        metric_name="hero_damage",
        qa_warnings=res.qa_warnings,
    )
    checked_taken = apply_bar_ratio_check(
        taken_rows,
        bar_scale_scope=bar_scope,
        bar_ratio_tol=bar_tol,
        min_bar_check_frac=min_bar_f,
        metric_name="damage_taken",
        qa_warnings=res.qa_warnings,
    )

    # 4. Assemble bound player rows with cross-page level consistency check.
    for (side, dmg_i), sb_j in sorted(row_binding.items()):
        lv = cross_check_levels(
            dmg_levels.get((side, dmg_i)),
            sb_levels.get((side, sb_j)),
            label=f"{side}[sb={sb_j}]",
            qa_warnings=res.qa_warnings,
        )
        res.players_by_sb_row[(side, sb_j)] = DamagePlayerReading(
            side=side,
            sb_row_idx=sb_j,
            dmg_row_idx=dmg_i,
            hero_damage=checked_dealt.get((side, dmg_i)),
            damage_taken=checked_taken.get((side, dmg_i)),
            level=lv,
        )

    # 5. Center-column team stats (separate from HUD; never overwrite HUD columns).
    center_stats_y = cfg.get("center_stats_y")
    center_blue_x = cfg.get("center_blue_x")
    center_red_x = cfg.get("center_red_x")
    center_h = float(cfg.get("center_stat_h", 0.055))
    condensed = bool(cfg.get("center_condensed", False))
    if isinstance(center_stats_y, dict) and center_blue_x and center_red_x:
        for stat_k, y_val in center_stats_y.items():
            bounds = _TEAM_STAT_BOUNDS.get(str(stat_k))
            if bounds is None:
                continue
            y1 = float(y_val)
            for side, cx_pair in (("blue", center_blue_x), ("red", center_red_x)):
                cx1, cx2 = float(cx_pair[0]), float(cx_pair[1])
                per_frame_ts = [
                    _ocr_center_stat(
                        _crop_box(fr, cx1, y1, cx2, y1 + center_h),
                        text_reader,
                        condensed=condensed,
                        bounds=bounds,
                    )
                    for _, fr in damage_frames
                ]
                res.team_stats[f"pg_{side}_{stat_k}"] = _vote_int(per_frame_ts)

    compare_team_stats_with_hud(res.team_stats, hud_final_counts, res.qa_warnings)
    return res
