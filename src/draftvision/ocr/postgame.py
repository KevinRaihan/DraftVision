"""Post-Game 5v5 stat table OCR with x-band column binding, per-field confidence, and HUD reconciliation."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.hud_slots import ign_similarity
from draftvision.ocr.draft import DraftResult, HeroResolver, PortraitTemplateMatcher
from draftvision.ocr.engines import (
    AppleVisionEngine,
    OCRBox,
    RapidOCREngine,
    has_non_ascii_digit,
    is_ascii_digits,
    parse_gold_value,
)
from draftvision.profiles import LayoutProfile
from draftvision.schema import draft_fingerprints

_KDA_RE = re.compile(r"([0-9]{1,2})\s*/\s*([0-9]{1,2})\s*/\s*([0-9]{1,2})")
_PCT_RE = re.compile(r"([0-9]{1,3})\s*%")
_MVP_SCORE_RE = re.compile(r"\b([0-9]{1,2}\.[0-9])\b")
_GOLD_K_RE = re.compile(r"\b([0-9]+(?:[.,][0-9]+)?)\s*[kK]\b")
_INT_STAT_RE = re.compile(r"\b([0-9]{1,3}(?:,[0-9]{3})+|[0-9]{4,6})\b")

# Non-overlapping per-column x-bands within each team's half of the 5v5 stats table (T-0120).
# Gold strictly ends before 0.68; MVP starts at 0.70; each damage column has its own band so an
# unread hero_damage stays NULL rather than shifting damage_taken into hero_damage.
DEFAULT_POSTGAME_BANDS: Dict[str, Tuple[float, float]] = {
    "name": (0.00, 0.39),
    "kda": (0.28, 0.56),
    "gold": (0.48, 0.68),
    "hero_damage": (0.68, 0.80),
    "damage_taken": (0.80, 0.90),
    "turret_damage": (0.90, 1.00),
    "mvp": (0.70, 1.00),
    "kp": (0.68, 1.00),
}

MIRRORED_CARDS_POSTGAME_BANDS: Dict[str, Tuple[float, float]] = {
    "name": (0.00, 0.28),
    "kda": (0.36, 0.60),
    "gold": (0.36, 0.60),
}


@dataclass(frozen=True)
class PostGamePlayerRow:
    side: str
    slot: int
    ign: Optional[str] = None
    hero: Optional[str] = None
    kills: Optional[int] = None
    deaths: Optional[int] = None
    assists: Optional[int] = None
    gold: Optional[int] = None
    gpm: Optional[float] = None
    hero_damage: Optional[int] = None
    damage_taken: Optional[int] = None
    turret_damage: Optional[int] = None
    teamfight_participation: Optional[float] = None
    mvp_score: Optional[float] = None
    is_mvp: Optional[int] = None
    final_items: Optional[List[int]] = None
    reconciled_with_hud: Optional[int] = None
    confidence: Optional[float] = None
    field_confidences: Dict[str, float] = field(default_factory=dict)
    hero_match_kind: Optional[str] = None


@dataclass(frozen=True)
class PostGameResult:
    rows: List[PostGamePlayerRow]
    blue_kills: Optional[int]
    red_kills: Optional[int]
    blue_gold: Optional[int]
    red_gold: Optional[int]
    winner_side: Optional[str]
    reconciled_with_hud: Optional[int]
    blue_team: Optional[str] = None
    red_team: Optional[str] = None
    blue_team_confidence: Optional[float] = None
    red_team_confidence: Optional[float] = None

    def as_dict(self) -> Dict:
        return {
            "rows": [asdict(r) for r in self.rows],
            "blue_kills": self.blue_kills,
            "red_kills": self.red_kills,
            "blue_gold": self.blue_gold,
            "red_gold": self.red_gold,
            "winner_side": self.winner_side,
            "reconciled_with_hud": self.reconciled_with_hud,
            "blue_team": self.blue_team,
            "red_team": self.red_team,
            "blue_team_confidence": self.blue_team_confidence,
            "red_team_confidence": self.red_team_confidence,
        }


def _rel_x(
    box: OCRBox,
    half_origin: float,
    half_width: float,
    *,
    mirror: bool = False,
) -> float:
    cx = box.bbox[0] + box.bbox[2] / 2.0
    rx = (cx - half_origin) / max(1.0, half_width)
    return (1.0 - rx) if mirror else rx


def _in_band(rx: float, band: Optional[Tuple[float, float]]) -> bool:
    if band is None:
        return False
    return band[0] <= rx <= band[1]


_EDGE_SINGLE_LETTER_RE = re.compile(r"^[^A-Za-z0-9]*[A-Za-z][^A-Za-z0-9]*$")
_EDGE_DIGIT_CODE_RE = re.compile(r"^(?:\d{1,3}|[A-Za-z]{1,2}\d+|\d+[A-Za-z]{1,2})$")
_MULT_X_RE = re.compile(r"(?<=[A-Za-z0-9])\u00d7|\u00d7(?=[A-Za-z0-9])")


def _normalize_ign_glyphs(text: str) -> str:
    """Normalize visual OCR lookalike glyphs inside IGNs (e.g. '×' adjacent to alnum -> 'x', T-0309)."""
    return _MULT_X_RE.sub("x", text)


def _is_edge_role_noise_token(tok: str) -> bool:
    """Return True for short OCR artifacts produced by lane role icons or level badges next to a name."""
    if not tok:
        return True
    if _EDGE_SINGLE_LETTER_RE.fullmatch(tok):
        return True
    if _EDGE_DIGIT_CODE_RE.fullmatch(tok):
        return True
    if tok == "FA":
        return True
    return False


def _clean_card_label(text: str) -> str:
    """Strip role-icon symbols, digit/code artifacts, and level OCR noise around post-game hero/IGN labels."""
    s = _normalize_ign_glyphs(text.strip())
    s = re.sub(r"^[^A-Za-z0-9]+\s*", "", s)
    s = re.sub(r"\s*[^A-Za-z0-9]+$", "", s)
    # Strip isolated leading/trailing role-badge or level artifacts (e.g. 'F1 ZARO', '1Z Dorin', 'V. Morv', 'Corven e'),
    # while never eating spaced single-letter spellings like 'Q A Z X'.
    for _ in range(3):
        toks = s.split()
        if len(toks) < 2:
            break
        changed = False
        if (
            _is_edge_role_noise_token(toks[0])
            and len(re.sub(r"[^A-Za-z0-9]", "", toks[1])) >= 2
        ):
            toks = toks[1:]
            changed = True
        if (
            len(toks) >= 2
            and _is_edge_role_noise_token(toks[-1])
            and len(re.sub(r"[^A-Za-z0-9]", "", toks[-2])) >= 2
        ):
            toks = toks[:-1]
            changed = True
        nxt = " ".join(toks).strip()
        nxt = re.sub(r"^[^A-Za-z0-9]+\s*", "", nxt)
        nxt = re.sub(r"\s*[^A-Za-z0-9]+$", "", nxt)
        if not changed or not nxt or nxt == s:
            break
        s = nxt
    return s


def _resolve_hero_cleaned(
    text: str,
    resolver: HeroResolver,
    *,
    allow_fuzzy: bool,
) -> Tuple[Optional[str], Optional[str], float]:
    base = text.strip()
    cleaned = _clean_card_label(base)
    for cand in (
        base,
        cleaned,
        cleaned.replace("-", " "),
        re.sub(r"^[^A-Za-z]+", "", cleaned).replace("-", " "),
        re.sub(r"[^A-Za-z\s'-]+", "", cleaned).replace("-", " ").strip(),
    ):
        if not cand:
            continue
        res, kind, mult = resolver.resolve_with_kind(cand, allow_fuzzy=allow_fuzzy, allow_prefix=False)
        if res is not None:
            return (res, kind, mult)
    # Handle 1-char leading role-icon glued to hero name (e.g. 'ẠSTARBLADE' -> 'STARBLADE', 'VOSOLAR' -> 'VO SOLAR').
    stripped_alpha = re.sub(r"[^A-Za-z]", "", cleaned)
    if len(stripped_alpha) >= 5:
        res, kind, mult = resolver.resolve_with_kind(stripped_alpha[1:], allow_fuzzy=False, allow_prefix=False)
        if res is not None:
            return (res, kind, mult)
        if allow_fuzzy:
            res, kind, mult = resolver.resolve_with_kind(stripped_alpha, allow_fuzzy=True, allow_prefix=False)
            if res is not None:
                return (res, kind, mult)
    return (None, None, 0.0)


def _parse_single_player_tokens(
    side: str,
    slot: int,
    tokens: Sequence[OCRBox],
    *,
    half_origin: float,
    half_width: float,
    resolver: Optional[HeroResolver] = None,
    bands: Dict[str, Tuple[float, float]] = DEFAULT_POSTGAME_BANDS,
    layout: str = "standard_table",
) -> PostGamePlayerRow:
    if not tokens:
        return PostGamePlayerRow(side=side, slot=slot)

    mirror = layout == "mirrored_cards" and side == "red"
    ordered = sorted(tokens, key=lambda b: (_rel_x(b, half_origin, half_width, mirror=mirror), b.bbox[1], b.text))
    field_confs: Dict[str, float] = {}

    kills = deaths = assists = None
    for b in ordered:
        rx = _rel_x(b, half_origin, half_width, mirror=mirror)
        if not _in_band(rx, bands.get("kda")):
            continue
        if has_non_ascii_digit(b.text):
            continue
        kda_m = _KDA_RE.search(b.text)
        if kda_m:
            kills, deaths, assists = int(kda_m.group(1)), int(kda_m.group(2)), int(kda_m.group(3))
            field_confs["kda"] = round(b.confidence, 4)
            break

    kp: Optional[float] = None
    for b in ordered:
        rx = _rel_x(b, half_origin, half_width, mirror=mirror)
        if not _in_band(rx, bands.get("kp")):
            continue
        if has_non_ascii_digit(b.text):
            continue
        pct_m = _PCT_RE.search(b.text)
        if pct_m:
            pct_val = int(pct_m.group(1))
            if 0 <= pct_val <= 100:
                kp = round(pct_val / 100.0, 4)
                field_confs["teamfight_participation"] = round(b.confidence, 4)
                break

    gold: Optional[int] = None
    gpm: Optional[float] = None
    gold_box_id: Optional[int] = None
    for idx_b, b in enumerate(ordered):
        rx = _rel_x(b, half_origin, half_width, mirror=mirror)
        txt = b.text.strip()
        if has_non_ascii_digit(txt):
            continue
        if "/" in txt or "%" in txt:
            continue
        if _in_band(rx, bands.get("gold")):
            if _GOLD_K_RE.search(txt):
                g = parse_gold_value(txt)
                if g is not None and 500 <= g <= 50000:
                    gold = g
                    gold_box_id = idx_b
                    field_confs["gold"] = round(b.confidence, 4)
                    break
            im = _INT_STAT_RE.search(txt)
            if im:
                g_int = int(im.group(1).replace(",", ""))
                if 1000 <= g_int <= 40000:
                    gold = g_int
                    gold_box_id = idx_b
                    field_confs["gold"] = round(b.confidence, 4)
                    break

    # MVP score strictly bound to the non-overlapping MVP x-band (never collides with gold band!).
    mvp_score: Optional[float] = None
    is_mvp: Optional[int] = None
    for idx_b, b in enumerate(ordered):
        if idx_b == gold_box_id:
            continue
        rx = _rel_x(b, half_origin, half_width, mirror=mirror)
        txt = b.text.strip()
        if has_non_ascii_digit(txt):
            continue
        if re.search(r"\bMVP\b", txt, re.IGNORECASE) and _in_band(rx, bands.get("mvp")):
            is_mvp = 1
            field_confs["is_mvp"] = round(b.confidence, 4)
        if "k" in txt.lower() or "%" in txt or "/" in txt:
            continue
        if _in_band(rx, bands.get("mvp")) and mvp_score is None:
            sm = _MVP_SCORE_RE.search(txt)
            if sm:
                val = float(sm.group(1))
                if 1.0 <= val <= 20.0:
                    mvp_score = val
                    field_confs["mvp_score"] = round(b.confidence, 4)

    # Damage columns bound strictly to their own non-overlapping x-bands so an empty hero_damage
    # stays NULL instead of shifting damage_taken into hero_damage (T-0120).
    hero_damage = damage_taken = turret_damage = None
    for idx_b, b in enumerate(ordered):
        if idx_b == gold_box_id:
            continue
        rx = _rel_x(b, half_origin, half_width, mirror=mirror)
        txt = b.text.strip()
        if has_non_ascii_digit(txt):
            continue
        if "/" in txt or "%" in txt or _GOLD_K_RE.search(txt):
            continue
        im = _INT_STAT_RE.search(txt)
        if im:
            val = int(im.group(1).replace(",", ""))
            conf = round(b.confidence, 4)
            if hero_damage is None and _in_band(rx, bands.get("hero_damage")):
                hero_damage = val
                field_confs["hero_damage"] = conf
            elif damage_taken is None and _in_band(rx, bands.get("damage_taken")):
                damage_taken = val
                field_confs["damage_taken"] = conf
            elif turret_damage is None and _in_band(rx, bands.get("turret_damage")):
                turret_damage = val
                field_confs["turret_damage"] = conf
        elif is_ascii_digits(txt) and gpm is None and _in_band(rx, bands.get("gpm")):
            val = int(txt)
            if 200 <= val <= 1500:
                gpm = float(val)
                field_confs["gpm"] = round(b.confidence, 4)

    # Name / Hero tokens strictly inside the name x-band: never run fuzzy/prefix matching on IGN!
    text_tokens: List[OCRBox] = []
    for b in ordered:
        rx = _rel_x(b, half_origin, half_width, mirror=mirror)
        if not _in_band(rx, bands.get("name")):
            continue
        txt = b.text.strip()
        if not txt or _KDA_RE.search(txt) or _PCT_RE.search(txt) or _INT_STAT_RE.search(txt):
            continue
        if re.fullmatch(r"[\d.,kK/]+", txt) or txt.upper() in ("MVP", "GOLD", "GPM", "KDA", "DMG"):
            continue
        if sum(1 for ch in txt if ch.isalpha()) < 2:
            continue
        text_tokens.append(b)

    ign: Optional[str] = None
    hero: Optional[str] = None
    hero_match_kind: Optional[str] = None
    if len(text_tokens) >= 2:
        if layout == "mirrored_cards":
            # In MPL mirrored post-game cards, the hero label sits ABOVE the player IGN.
            by_y = sorted(text_tokens, key=lambda b: (b.bbox[1], b.bbox[1] + b.bbox[3], b.text))
            hero_box, ign_box = by_y[0], by_y[1]
            ign = _clean_card_label(ign_box.text)
            field_confs["ign"] = round(ign_box.confidence, 4)
            if resolver is not None:
                resolved, kind, mult = _resolve_hero_cleaned(hero_box.text, resolver, allow_fuzzy=True)
                if resolved is not None:
                    hero = resolved
                    hero_match_kind = kind
                    field_confs["hero"] = round(hero_box.confidence * mult, 4)
        else:
            ign_box, hero_box = text_tokens[0], text_tokens[1]
            ign = ign_box.text.strip()
            field_confs["ign"] = round(ign_box.confidence, 4)
            if resolver is not None:
                resolved, kind, mult = resolver.resolve_with_kind(
                    hero_box.text.strip(),
                    allow_fuzzy=True,
                    allow_prefix=False,
                )
                if resolved is not None:
                    hero = resolved
                    hero_match_kind = kind
                    field_confs["hero"] = round(hero_box.confidence * mult, 4)
    elif len(text_tokens) == 1:
        only = text_tokens[0]
        if resolver is not None:
            resolved, kind, mult = (
                _resolve_hero_cleaned(only.text, resolver, allow_fuzzy=False)
                if layout == "mirrored_cards"
                else resolver.resolve_with_kind(only.text.strip(), allow_fuzzy=False, allow_prefix=False)
            )
            if resolved is not None:
                hero = resolved
                hero_match_kind = kind
                field_confs["hero"] = round(only.confidence * mult, 4)
            else:
                ign = _clean_card_label(only.text) if layout == "mirrored_cards" else only.text.strip()
                field_confs["ign"] = round(only.confidence, 4)
        else:
            ign = _clean_card_label(only.text) if layout == "mirrored_cards" else only.text.strip()
            field_confs["ign"] = round(only.confidence, 4)

    row_conf = round(min(field_confs.values()), 4) if field_confs else None
    return PostGamePlayerRow(
        side=side,
        slot=slot,
        ign=ign,
        hero=hero,
        kills=kills,
        deaths=deaths,
        assists=assists,
        gold=gold,
        gpm=gpm,
        hero_damage=hero_damage,
        damage_taken=damage_taken,
        turret_damage=turret_damage,
        teamfight_participation=kp,
        mvp_score=mvp_score,
        is_mvp=is_mvp,
        confidence=row_conf,
        field_confidences=field_confs,
        hero_match_kind=hero_match_kind,
    )


def parse_postgame_lines(
    boxes: Sequence[OCRBox],
    width: int,
    height: int,
    *,
    resolver: Optional[HeroResolver] = None,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    layout: str = "standard_table",
) -> PostGameResult:
    """Parse Apple Vision OCR boxes from a 5v5 side-by-side post-game stats table."""
    eff_bands = (
        bands
        if bands is not None
        else (MIRRORED_CARDS_POSTGAME_BANDS if layout == "mirrored_cards" else DEFAULT_POSTGAME_BANDS)
    )
    mid_x = width / 2.0
    row_h = height / 5.0

    buckets: Dict[Tuple[str, int], List[OCRBox]] = {
        (side, slot): [] for side in ("blue", "red") for slot in range(5)
    }
    winner_side: Optional[str] = None

    for box in boxes:
        cx = box.bbox[0] + box.bbox[2] / 2.0
        cy = box.bbox[1] + box.bbox[3] / 2.0
        side = "blue" if cx < mid_x else "red"
        upper = box.text.upper()
        if "VICTORY" in upper or "WINNER" in upper:
            winner_side = side
            continue
        slot = min(4, max(0, int(cy // max(1.0, row_h))))
        buckets[(side, slot)].append(box)

    rows: List[PostGamePlayerRow] = []
    for side in ("blue", "red"):
        half_origin = 0.0 if side == "blue" else mid_x
        for slot in range(5):
            rows.append(
                _parse_single_player_tokens(
                    side,
                    slot,
                    buckets[(side, slot)],
                    half_origin=half_origin,
                    half_width=mid_x,
                    resolver=resolver,
                    bands=eff_bands,
                    layout=layout,
                )
            )

    def _sum_complete(side: str, attr: str) -> Optional[int]:
        vals = [getattr(r, attr) for r in rows if r.side == side]
        if any(v is None for v in vals):
            return None
        return int(sum(vals))

    return PostGameResult(
        rows=rows,
        blue_kills=_sum_complete("blue", "kills"),
        red_kills=_sum_complete("red", "kills"),
        blue_gold=_sum_complete("blue", "gold"),
        red_gold=_sum_complete("red", "gold"),
        winner_side=winner_side,
        reconciled_with_hud=None,
    )


def reconcile_postgame_with_hud(
    result: PostGameResult,
    *,
    hud_blue_kills: Optional[int],
    hud_red_kills: Optional[int],
    hud_blue_gold: Optional[int] = None,
    hud_red_gold: Optional[int] = None,
    kill_tolerance: int = 1,
    gold_rel_tolerance: float = 0.06,
) -> PostGameResult:
    """Cross-check post-game totals against the final live HUD frame (ADR-0007)."""
    checks: List[bool] = []
    if result.blue_kills is not None and hud_blue_kills is not None:
        checks.append(abs(result.blue_kills - hud_blue_kills) <= kill_tolerance)
    if result.red_kills is not None and hud_red_kills is not None:
        checks.append(abs(result.red_kills - hud_red_kills) <= kill_tolerance)
    if result.blue_gold is not None and hud_blue_gold is not None and hud_blue_gold > 0:
        checks.append(abs(result.blue_gold - hud_blue_gold) / hud_blue_gold <= gold_rel_tolerance)
    if result.red_gold is not None and hud_red_gold is not None and hud_red_gold > 0:
        checks.append(abs(result.red_gold - hud_red_gold) / hud_red_gold <= gold_rel_tolerance)

    flag: Optional[int] = None if not checks else (1 if all(checks) else 0)
    updated_rows = [replace(r, reconciled_with_hud=flag) for r in result.rows]
    return replace(result, rows=updated_rows, reconciled_with_hud=flag)


def count_postgame_core_values(result: Optional[PostGameResult]) -> int:
    """Count non-NULL core post-game values (kills, deaths, assists, gold) across all rows (0..40)."""
    if result is None:
        return 0
    return sum(
        sum(v is not None for v in (r.kills, r.deaths, r.assists, r.gold))
        for r in result.rows
    )


def _row_has_any_stats(row: PostGamePlayerRow) -> bool:
    return any(
        v is not None
        for v in (
            row.kills,
            row.deaths,
            row.assists,
            row.gold,
            row.gpm,
            row.hero_damage,
            row.damage_taken,
            row.turret_damage,
            row.teamfight_participation,
            row.mvp_score,
            row.is_mvp,
        )
    )


def _parse_kda_box_geometrically(
    box_bgr: np.ndarray,
    *,
    vision: AppleVisionEngine,
    rapid: Optional[RapidOCREngine] = None,
) -> Optional[Tuple[int, int, int, float]]:
    """Split a condensed-font KDA crop at its 2 slanted `/` strokes and read each integer segment (T-0165).

    Only activates when foreground connected components contain exactly 2 narrow forward-slanted `/`
    strokes (distinguishing `/` from strictly vertical/hooked digit `1` without guessing text).
    """
    if box_bgr is None or box_bgr.size == 0 or box_bgr.shape[0] < 8 or box_bgr.shape[1] < 16:
        return None
    up = cv2.resize(box_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    max_g = int(gray.max())
    if max_g < 140:
        return None
    thr = max(120, int(max_g * 0.60))
    mask = (gray >= thr).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    uh, uw = mask.shape[:2]
    comps: List[Tuple[int, int, int, int, float, float]] = []
    for cid in range(1, num):
        x, y, cw, ch, area = stats[cid]
        if ch < uh * 0.45 or area < 20:
            continue
        ys, xs = np.where(labels == cid)
        ymid = y + ch * 0.5
        top_x = float(xs[ys < ymid].mean()) if np.any(ys < ymid) else float(xs.mean())
        bot_x = float(xs[ys >= ymid].mean()) if np.any(ys >= ymid) else float(xs.mean())
        slant = (top_x - bot_x) / max(1.0, float(ch))
        comps.append((int(x), int(x + cw), int(cw), int(ch), slant, float(cw) / max(1.0, float(ch))))
    comps.sort(key=lambda c: c[0])
    slashes = [c for c in comps if c[4] >= 0.035 and c[5] <= 0.34]
    if len(slashes) != 2:
        return None
    s1, s2 = slashes[0], slashes[1]
    if s1[0] <= comps[0][0] or s2[1] >= comps[-1][1]:
        return None
    segs = [
        up[:, max(0, comps[0][0] - 6) : max(0, s1[0] - 2)],
        up[:, min(uw, s1[1] + 2) : max(0, s2[0] - 2)],
        up[:, min(uw, s2[1] + 2) : min(uw, comps[-1][1] + 6)],
    ]
    vals: List[int] = []
    confs: List[float] = []
    for seg in segs:
        if seg.shape[1] < 4:
            return None
        padded = cv2.copyMakeBorder(seg, 12, 12, 18, 18, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        txt: Optional[str] = None
        conf = 0.0
        if rapid is not None:
            r_txt, r_conf = rapid.read_line(padded)
            if r_txt and is_ascii_digits(r_txt.strip()):
                txt, conf = r_txt.strip(), float(r_conf)
        if txt is None:
            vboxes = vision.read_boxes(padded, upscale=1.0)
            joined = "".join(b.text.strip() for b in vboxes)
            if is_ascii_digits(joined):
                txt = joined
                conf = min(float(b.confidence) for b in vboxes)
        if txt is None:
            return None
        iv = int(txt)
        if not (0 <= iv <= 99):
            return None
        vals.append(iv)
        confs.append(conf)
    return (vals[0], vals[1], vals[2], round(min(confs), 4))


def parse_postgame_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
    rapid_engine: Optional[RapidOCREngine] = None,
    resolver: Optional[HeroResolver] = None,
    portrait_matcher: Optional[PortraitTemplateMatcher] = None,
    blue_draft_pool: Optional[Sequence[str]] = None,
    red_draft_pool: Optional[Sequence[str]] = None,
    hud_blue_kills: Optional[int] = None,
    hud_red_kills: Optional[int] = None,
    hud_blue_gold: Optional[int] = None,
    hud_red_gold: Optional[int] = None,
) -> PostGameResult:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = profile.get("postgame", "stats_table").to_pixels(w, h)
    table_crop = frame_bgr[y1:y2, x1:x2]
    vision = vision_engine or AppleVisionEngine(recognition_level="accurate", unit="line")
    bands = profile.postgame_bands or None

    if profile.postgame_layout == "mirrored_cards":
        eff_bands = bands if bands is not None else MIRRORED_CARDS_POSTGAME_BANDS
        th, tw = table_crop.shape[:2]
        mid = tw // 2
        row_crops: Dict[str, np.ndarray] = {}
        for side in ("blue", "red"):
            sx1, sx2 = (0, mid) if side == "blue" else (mid, tw)
            for slot in range(5):
                ry1 = int(round(slot * th / 5.0))
                ry2 = int(round((slot + 1) * th / 5.0))
                row_crops[f"{side}_{slot}"] = table_crop[ry1:ry2, sx1:sx2]
        ocr_map = vision.read_crops_parallel(row_crops, max_workers=4, upscale=2.0)
        rows: List[PostGamePlayerRow] = []
        rapid_lazy = rapid_engine
        kda_band = eff_bands.get("kda")
        gold_band = eff_bands.get("gold")
        for side in ("blue", "red"):
            mirror = side == "red"
            side_rows: List[PostGamePlayerRow] = []
            for slot in range(5):
                r_img = row_crops[f"{side}_{slot}"]
                r_boxes = ocr_map.get(f"{side}_{slot}", ())
                row = _parse_single_player_tokens(
                    side,
                    slot,
                    r_boxes,
                    half_origin=0.0,
                    half_width=float(r_img.shape[1]),
                    resolver=resolver,
                    bands=eff_bands,
                    layout="mirrored_cards",
                )
                # Condensed-font KDA fallback: if normal OCR misread `/` as `1`/`I`, split at the 2 slanted `/` strokes.
                if row.kills is None and kda_band is not None:
                    for b in r_boxes:
                        rx = _rel_x(b, 0.0, float(r_img.shape[1]), mirror=mirror)
                        txt = b.text.strip()
                        if not _in_band(rx, kda_band):
                            continue
                        if txt.upper() in ("KDA", "GOLD") or "K" in txt.upper() or "LV" in txt.upper():
                            continue
                        if len(txt) < 3 or len(txt) > 9:
                            continue
                        bx, by, bw, bh = [int(round(v)) for v in b.bbox]
                        pad = 4
                        kcrop = r_img[
                            max(0, by - pad) : min(r_img.shape[0], by + bh + pad),
                            max(0, bx - pad) : min(r_img.shape[1], bx + bw + pad),
                        ]
                        if rapid_lazy is None:
                            rapid_lazy = RapidOCREngine()
                        geom = _parse_kda_box_geometrically(kcrop, vision=vision, rapid=rapid_lazy)
                        if geom is not None:
                            gk, gd, ga, gconf = geom
                            new_fc = dict(row.field_confidences)
                            new_fc["kda"] = gconf
                            row = replace(
                                row,
                                kills=gk,
                                deaths=gd,
                                assists=ga,
                                field_confidences=new_fc,
                                confidence=round(min(new_fc.values()), 4),
                            )
                            break
                # Condensed-font K-gold fallback: when Apple Vision misreads K-gold (e.g. Cyrillic '4.ЗК'),
                # re-read the cropped gold box with RapidOCR without inventing any digits (T-0170).
                if row.gold is None and gold_band is not None:
                    for b in r_boxes:
                        rx = _rel_x(b, 0.0, float(r_img.shape[1]), mirror=mirror)
                        txt = b.text.strip()
                        if not _in_band(rx, gold_band):
                            continue
                        if "/" in txt or "%" in txt or txt.upper() in ("KDA", "GOLD") or txt.upper().startswith("LV"):
                            continue
                        if len(txt) < 2 or len(txt) > 10:
                            continue
                        bx, by, bw, bh = [int(round(v)) for v in b.bbox]
                        pad = 6
                        gcrop = r_img[
                            max(0, by - pad) : min(r_img.shape[0], by + bh + pad),
                            max(0, bx - pad) : min(r_img.shape[1], bx + bw + pad),
                        ]
                        if gcrop.size == 0:
                            continue
                        if rapid_lazy is None:
                            rapid_lazy = RapidOCREngine()
                        r_txt, r_conf = rapid_lazy.read_line(gcrop)
                        if not r_txt:
                            continue
                        r_txt_s = r_txt.strip()
                        if has_non_ascii_digit(r_txt_s):
                            continue
                        g_val: Optional[int] = None
                        if _GOLD_K_RE.search(r_txt_s):
                            g_cand = parse_gold_value(r_txt_s)
                            if g_cand is not None and 500 <= g_cand <= 50000:
                                g_val = g_cand
                        else:
                            im = _INT_STAT_RE.search(r_txt_s)
                            if im:
                                g_int = int(im.group(1).replace(",", ""))
                                if 1000 <= g_int <= 40000:
                                    g_val = g_int
                        if g_val is not None:
                            new_fc = dict(row.field_confidences)
                            new_fc["gold"] = round(float(r_conf), 4)
                            row = replace(
                                row,
                                gold=g_val,
                                field_confidences=new_fc,
                                confidence=round(min(new_fc.values()), 4),
                            )
                            break
                side_rows.append(row)

            # Portrait-only results cards (e.g. M6) show a square hero portrait at the outer edge
            # without printing hero name text; match the portrait only with a clear margin over the
            # second best, restricted to this team's draft picks (when known) and never duplicating
            # a hero already assigned to a teammate (T-0177, T-0249).
            if portrait_matcher is not None:
                raw_pool = blue_draft_pool if side == "blue" else red_draft_pool
                pool_set = set(raw_pool) if raw_pool is not None else None
                text_assigned = {r.hero for r in side_rows if r.hero is not None}
                # Broadcasts that already print hero text on results cards need a stricter portrait floor.
                if text_assigned:
                    p_min_score = 0.75
                elif pool_set is not None:
                    p_min_score = 0.65
                else:
                    p_min_score = 0.72
                p_min_margin = 0.06

                portrait_cands: Dict[int, Tuple[str, float]] = {}
                for slot in range(5):
                    if side_rows[slot].hero is not None:
                        continue
                    r_img = row_crops[f"{side}_{slot}"]
                    rh, rw = r_img.shape[:2]
                    px1, px2 = (0, int(rw * 0.13)) if side == "blue" else (int(rw * 0.87), rw)
                    pcrop = r_img[int(rh * 0.04) : int(rh * 0.72), px1:px2]
                    p_scores = portrait_matcher.score_hud_portrait(pcrop, scales=(36, 46, 56, 64))
                    if not p_scores:
                        continue
                    ranked_p = sorted(p_scores.items(), key=lambda kv: kv[1], reverse=True)
                    best_h, best_s = ranked_p[0]
                    sec_s = ranked_p[1][1] if len(ranked_p) > 1 else 0.0
                    if best_s < p_min_score or (best_s - sec_s) < p_min_margin:
                        continue
                    if pool_set is not None and best_h not in pool_set:
                        continue
                    if best_h in text_assigned:
                        continue
                    portrait_cands[slot] = (best_h, float(best_s))

                # Resolve teammate collisions among portrait-matched slots on the same side:
                # never assign the same hero to two teammates; keep the winner only on clear margin.
                by_hero_slots: Dict[str, List[Tuple[int, float]]] = {}
                for sl_idx, (h_name, h_score) in portrait_cands.items():
                    by_hero_slots.setdefault(h_name, []).append((sl_idx, h_score))
                accepted_slots: Dict[int, Tuple[str, float]] = {}
                for h_name, occ in by_hero_slots.items():
                    if len(occ) == 1:
                        sl_idx, h_score = occ[0]
                        accepted_slots[sl_idx] = (h_name, h_score)
                    else:
                        occ_sorted = sorted(occ, key=lambda kv: kv[1], reverse=True)
                        top_sl, top_sc = occ_sorted[0]
                        runner_sc = occ_sorted[1][1]
                        if (top_sc - runner_sc) >= p_min_margin:
                            accepted_slots[top_sl] = (h_name, top_sc)

                for sl_idx, (h_name, h_score) in accepted_slots.items():
                    row = side_rows[sl_idx]
                    new_fc = dict(row.field_confidences)
                    new_fc["hero"] = round(float(h_score), 4)
                    side_rows[sl_idx] = replace(
                        row,
                        hero=h_name,
                        hero_match_kind="portrait_ncc",
                        field_confidences=new_fc,
                        confidence=round(min(new_fc.values()), 4),
                    )
            rows.extend(side_rows)

        def _sum_complete(s_side: str, attr: str) -> Optional[int]:
            vals = [getattr(r, attr) for r in rows if r.side == s_side]
            if any(v is None for v in vals):
                return None
            return int(sum(vals))

        parsed = PostGameResult(
            rows=rows,
            blue_kills=_sum_complete("blue", "kills"),
            red_kills=_sum_complete("red", "kills"),
            blue_gold=_sum_complete("blue", "gold"),
            red_gold=_sum_complete("red", "gold"),
            winner_side=None,
            reconciled_with_hud=None,
        )
    else:
        boxes = vision.read_boxes(table_crop, upscale=1.5)
        parsed = parse_postgame_lines(
            boxes,
            table_crop.shape[1],
            table_crop.shape[0],
            resolver=resolver,
            bands=bands,
            layout=profile.postgame_layout,
        )

    # Read optional postgame.header ROI for VICTORY / DEFEAT winner side when outside stats_table.
    winner_side = parsed.winner_side
    pg_group = profile.groups.get("postgame") or {}
    if winner_side is None and "header" in pg_group:
        hx1, hy1, hx2, hy2 = pg_group["header"].to_pixels(w, h)
        header_crop = frame_bgr[hy1:hy2, hx1:hx2]
        h_mid = header_crop.shape[1] / 2.0
        for hb in vision.read_boxes(header_crop, upscale=1.5):
            upper = hb.text.upper()
            cx = hb.bbox[0] + hb.bbox[2] / 2.0
            if "VICTORY" in upper or "WINNER" in upper:
                winner_side = "blue" if cx < h_mid else "red"
                break
            if "DEFEAT" in upper:
                winner_side = "red" if cx < h_mid else "blue"

    # Read optional postgame team-name banners for cross-screen team tag confirmation (T-0248).
    pg_blue_team: Optional[str] = parsed.blue_team
    pg_red_team: Optional[str] = parsed.red_team
    pg_blue_conf: Optional[float] = parsed.blue_team_confidence
    pg_red_conf: Optional[float] = parsed.red_team_confidence
    if "blue_team_name" in pg_group and "red_team_name" in pg_group:
        t_crops: Dict[str, np.ndarray] = {}
        for t_key in ("blue_team_name", "red_team_name"):
            tx1, ty1, tx2, ty2 = pg_group[t_key].to_pixels(w, h)
            t_crops[t_key] = frame_bgr[ty1:ty2, tx1:tx2]
        t_map = vision.read_crops_parallel(t_crops, max_workers=2, upscale=2.0)

        def _clean_pg_team(boxes: Sequence[OCRBox]) -> Tuple[Optional[str], Optional[float]]:
            drop_words = {"VICTORY", "DEFEAT", "WIN", "WINNER", "LOSE", "LOSER"}
            parts: List[Tuple[str, float]] = []
            for b in boxes:
                raw = b.text.strip()
                if not raw or not raw.isascii():
                    continue
                toks = [
                    re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok)
                    for tok in raw.split()
                ]
                kept = [
                    tok
                    for tok in toks
                    if tok
                    and tok.upper() not in drop_words
                    and any(ch.isalpha() for ch in tok)
                ]
                if kept:
                    parts.append((" ".join(kept), float(b.confidence)))
            if not parts:
                return (None, None)
            best_txt, best_c = max(parts, key=lambda p: (len(p[0]), p[1]))
            if sum(1 for ch in best_txt if ch.isalpha()) < 2:
                return (None, None)
            return (best_txt, round(best_c, 4))

        pg_blue_team, pg_blue_conf = _clean_pg_team(t_map.get("blue_team_name", ()))
        pg_red_team, pg_red_conf = _clean_pg_team(t_map.get("red_team_name", ()))

    if (
        winner_side != parsed.winner_side
        or pg_blue_team != parsed.blue_team
        or pg_red_team != parsed.red_team
    ):
        parsed = replace(
            parsed,
            winner_side=winner_side,
            blue_team=pg_blue_team,
            red_team=pg_red_team,
            blue_team_confidence=pg_blue_conf,
            red_team_confidence=pg_red_conf,
        )

    return reconcile_postgame_with_hud(
        parsed,
        hud_blue_kills=hud_blue_kills,
        hud_red_kills=hud_red_kills,
        hud_blue_gold=hud_blue_gold,
        hud_red_gold=hud_red_gold,
    )


def _resolve_postgame_row_slots(
    conn: sqlite3.Connection,
    match_id: str,
    rows: Sequence[PostGamePlayerRow],
) -> Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]]:
    """Map each post-game `(side, raw_row_slot)` to canonical `(vod_players.slot, canonical_ign)` (T-0165).

    Pass 1 binds rows by confident IGN match (or unique hero match).
    Pass 2 uses verified `hud_slot == row.slot` ordering when >=2 Pass-1 matches confirm it.
    Pass 3 binds a single unique remaining slot; ambiguous >=2 unmatched rows stay None (never swapped).
    """
    existing = conn.execute(
        "SELECT side, slot, hud_slot, ign, hero, draft_hero FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    by_side_ign: Dict[str, List[Tuple[int, Optional[str]]]] = {"blue": [], "red": []}
    by_side_hero: Dict[str, Dict[str, int]] = {"blue": {}, "red": {}}
    by_side_hud: Dict[str, Dict[int, int]] = {"blue": {}, "red": {}}
    by_side_slot_to_hud: Dict[str, Dict[int, int]] = {"blue": {}, "red": {}}
    by_side_slots: Dict[str, List[int]] = {"blue": [], "red": []}
    by_side_identified: Dict[str, set[int]] = {"blue": set(), "red": set()}
    for side, slot, hud_slot, ign, hero, draft_hero in existing:
        s_idx = int(slot)
        by_side_slots.setdefault(side, []).append(s_idx)
        by_side_ign.setdefault(side, []).append((s_idx, ign))
        if hud_slot is not None:
            by_side_hud.setdefault(side, {})[int(hud_slot)] = s_idx
            by_side_slot_to_hud.setdefault(side, {})[s_idx] = int(hud_slot)
        eff_h = hero or draft_hero
        if eff_h:
            by_side_hero.setdefault(side, {})[eff_h] = s_idx
        if any(v is not None for v in (ign, hero, draft_hero, hud_slot)):
            by_side_identified.setdefault(side, set()).add(s_idx)

    mapping: Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]] = {}
    used: Dict[str, set[int]] = {"blue": set(), "red": set()}
    pass1_rows: Dict[str, List[Tuple[int, int]]] = {"blue": [], "red": []}
    unmatched: Dict[str, List[PostGamePlayerRow]] = {"blue": [], "red": []}

    # Pass 1: confident IGN or unique hero match.
    for row in rows:
        side = row.side
        cands = by_side_ign.get(side, [])
        # When no existing vod_players row on this side has any identity (e.g. no draft / blank placeholders),
        # keep post-game row slots directly rather than discarding every row (T-0170).
        if not cands or not by_side_identified.get(side):
            mapping[(side, row.slot)] = (row.slot, row.ign)
            used[side].add(row.slot)
            continue
        target_slot: Optional[int] = None
        canon_ign = row.ign
        if row.ign:
            m_slot, m_ign = _match_postgame_ign_to_known(row.ign, cands, used_slots=used[side])
            if m_slot is not None:
                target_slot = m_slot
                canon_ign = m_ign or row.ign
        if target_slot is None and row.hero and row.hero in by_side_hero.get(side, {}):
            h_slot = by_side_hero[side][row.hero]
            if h_slot not in used[side]:
                target_slot = h_slot
                canon_ign = next((ig for sl, ig in cands if sl == h_slot), canon_ign)
        if target_slot is not None:
            used[side].add(target_slot)
            pass1_rows[side].append((row.slot, target_slot))
            mapping[(side, row.slot)] = (target_slot, canon_ign)
        else:
            unmatched[side].append(row)

    # Pass 2: verified hud_slot == row.slot alignment, or unique last-slot resolution.
    for side in ("blue", "red"):
        rem = unmatched[side]
        if not rem:
            continue
        cands = by_side_ign.get(side, [])
        hud_order_checks = [
            by_side_slot_to_hud[side].get(c_slot) == raw_r
            for raw_r, c_slot in pass1_rows[side]
            if c_slot in by_side_slot_to_hud[side]
        ]
        hud_order_verified = len(hud_order_checks) >= 2 and all(hud_order_checks)
        still_unmatched: List[PostGamePlayerRow] = []
        for row in rem:
            if hud_order_verified and row.slot in by_side_hud[side]:
                c_slot = by_side_hud[side][row.slot]
                if c_slot not in used[side]:
                    used[side].add(c_slot)
                    canon_ign = next((ig for sl, ig in cands if sl == c_slot), row.ign)
                    mapping[(side, row.slot)] = (c_slot, canon_ign)
                    continue
            still_unmatched.append(row)
        unused_slots = [sl for sl in by_side_slots.get(side, []) if sl not in used[side]]
        if len(still_unmatched) == 1 and len(unused_slots) == 1:
            row = still_unmatched[0]
            c_slot = unused_slots[0]
            used[side].add(c_slot)
            canon_ign = next((ig for sl, ig in cands if sl == c_slot), row.ign)
            mapping[(side, row.slot)] = (c_slot, canon_ign)
        elif unused_slots and all(sl not in by_side_identified.get(side, set()) for sl in unused_slots):
            # All remaining unused slots are blank placeholders (no named/hero identity to swap),
            # so bind each remaining post-game row to its matching or next blank slot (T-0170).
            free_pool = list(unused_slots)
            for row in still_unmatched:
                if row.slot in free_pool:
                    c_slot = row.slot
                    free_pool.remove(c_slot)
                elif free_pool:
                    c_slot = free_pool.pop(0)
                else:
                    mapping[(side, row.slot)] = (None, row.ign)
                    continue
                used[side].add(c_slot)
                mapping[(side, row.slot)] = (c_slot, row.ign)
        else:
            for row in still_unmatched:
                mapping[(side, row.slot)] = (None, row.ign)
    return mapping


def save_postgame_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    result: PostGameResult,
    *,
    backfill_players: bool = True,
) -> Optional[Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]]]:
    """Persist non-empty post-game rows aligned to canonical `vod_players.slot` (T-0120/T-0165).

    Returns the `(side, row.slot) -> (target_slot, canonical_ign)` mapping so callers can
    attribute each results-screen reading to the canonical player slot (T-0186).
    """
    non_empty_rows = [row for row in result.rows if _row_has_any_stats(row)]
    if not non_empty_rows:
        return None
    if result.winner_side is not None:
        conn.execute(
            "UPDATE vod_matches SET winner_side = COALESCE(?, winner_side) WHERE match_id = ?",
            (result.winner_side, match_id),
        )
    slot_mapping = _resolve_postgame_row_slots(conn, match_id, non_empty_rows)
    for row in non_empty_rows:
        target_slot, _ = slot_mapping[(row.side, row.slot)]
        if target_slot is None:
            continue
        fc_json = json.dumps(row.field_confidences) if row.field_confidences else None
        conn.execute(
            """
            INSERT INTO vod_player_postgame (
                match_id, side, slot, hero, kills, deaths, assists, gold, gpm,
                hero_damage, damage_taken, turret_damage, teamfight_participation,
                mvp_score, is_mvp, final_items_json, reconciled_with_hud, confidence,
                field_confidences_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, side, slot) DO UPDATE SET
                hero=COALESCE(excluded.hero, vod_player_postgame.hero),
                kills=COALESCE(excluded.kills, vod_player_postgame.kills),
                deaths=COALESCE(excluded.deaths, vod_player_postgame.deaths),
                assists=COALESCE(excluded.assists, vod_player_postgame.assists),
                gold=COALESCE(excluded.gold, vod_player_postgame.gold),
                gpm=COALESCE(excluded.gpm, vod_player_postgame.gpm),
                hero_damage=COALESCE(excluded.hero_damage, vod_player_postgame.hero_damage),
                damage_taken=COALESCE(excluded.damage_taken, vod_player_postgame.damage_taken),
                turret_damage=COALESCE(excluded.turret_damage, vod_player_postgame.turret_damage),
                teamfight_participation=COALESCE(excluded.teamfight_participation, vod_player_postgame.teamfight_participation),
                mvp_score=COALESCE(excluded.mvp_score, vod_player_postgame.mvp_score),
                is_mvp=COALESCE(excluded.is_mvp, vod_player_postgame.is_mvp),
                final_items_json=COALESCE(excluded.final_items_json, vod_player_postgame.final_items_json),
                reconciled_with_hud=COALESCE(excluded.reconciled_with_hud, vod_player_postgame.reconciled_with_hud),
                confidence=COALESCE(excluded.confidence, vod_player_postgame.confidence),
                field_confidences_json=COALESCE(excluded.field_confidences_json, vod_player_postgame.field_confidences_json)
            """,
            (
                match_id,
                row.side,
                target_slot,
                row.hero,
                row.kills,
                row.deaths,
                row.assists,
                row.gold,
                row.gpm,
                row.hero_damage,
                row.damage_taken,
                row.turret_damage,
                row.teamfight_participation,
                row.mvp_score,
                row.is_mvp,
                json.dumps(row.final_items) if row.final_items is not None else None,
                row.reconciled_with_hud,
                row.confidence,
                fc_json,
            ),
        )
    if backfill_players:
        backfill_players_from_postgame(conn, match_id, result, slot_mapping=slot_mapping, commit=False)
    conn.commit()
    return slot_mapping


def _match_postgame_ign_to_known(
    raw_ign: Optional[str],
    candidates: Sequence[Tuple[int, Optional[str]]],
    *,
    used_slots: set[int],
    min_similarity: float = 0.72,
    min_margin: float = 0.08,
) -> Tuple[Optional[int], Optional[str]]:
    """Match an OCR'd post-game IGN against known team IGNs, tolerating 1-char role-icon noise."""
    if not raw_ign:
        return (None, None)
    variants = [raw_ign.strip()]
    # Leading/trailing symbol and role-icon artifacts (e.g. 'F1 ZARO', 'FZ1 MORVEN', 'KORN 21', 'DRAVENK "/').
    stripped_edges = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", raw_ign.strip()).strip()
    if stripped_edges and stripped_edges not in variants:
        variants.append(stripped_edges)
    cleaned_lbl = _clean_card_label(raw_ign)
    if cleaned_lbl and cleaned_lbl not in variants:
        variants.append(cleaned_lbl)
    parts = stripped_edges.split()
    if len(parts) >= 2 and (len(parts[0]) <= 3 or parts[0].isdigit()):
        tail = " ".join(parts[1:]).strip()
        if tail and tail not in variants:
            variants.append(tail)
    if len(parts) >= 2 and (len(parts[-1]) <= 3 or parts[-1].isdigit()):
        head = " ".join(parts[:-1]).strip()
        if head and head not in variants:
            variants.append(head)
    if len(stripped_edges) >= 4:
        variants.append(stripped_edges[1:])
        variants.append(stripped_edges[:-1])

    scored: List[Tuple[float, int, str]] = []
    for ex_slot, ex_ign in candidates:
        if ex_slot in used_slots or not ex_ign:
            continue
        best_v = max(ign_similarity(v, ex_ign) for v in variants)
        scored.append((best_v, ex_slot, ex_ign))
    if not scored:
        return (None, None)
    scored.sort(key=lambda t: t[0], reverse=True)
    best_sim, best_slot, best_ign = scored[0]
    second_sim = scored[1][0] if len(scored) > 1 else 0.0
    if best_sim >= min_similarity and (best_sim - second_sim) >= min_margin:
        return (best_slot, best_ign)
    return (None, None)


def backfill_players_from_postgame(
    conn: sqlite3.Connection,
    match_id: str,
    result: PostGameResult,
    *,
    slot_mapping: Optional[Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]]] = None,
    commit: bool = True,
) -> int:
    """Backfill final post-swap heroes into `vod_players` aligned to verified slots and enforce 5 distinct team picks (T-0251)."""
    mapping = (
        slot_mapping
        if slot_mapping is not None
        else _resolve_postgame_row_slots(conn, match_id, result.rows)
    )
    updated = 0
    for row in result.rows:
        if row.hero is None and row.ign is None:
            continue
        mapped = mapping.get((row.side, row.slot))
        if mapped is None:
            continue
        target_slot, canonical_ign = mapped
        if target_slot is None:
            continue
        canonical_ign = canonical_ign or row.ign

        hero_conf = row.field_confidences.get("hero", row.confidence) if row.hero is not None else None
        ign_conf = row.field_confidences.get("ign", row.confidence) if canonical_ign is not None else None
        conn.execute(
            """
            INSERT INTO vod_players (match_id, side, slot, ign, ign_source, hero, hero_confidence, ign_confidence)
            VALUES (?, ?, ?, ?, 'postgame', ?, ?, ?)
            ON CONFLICT(match_id, side, slot) DO UPDATE SET
                ign=COALESCE(vod_players.ign, excluded.ign),
                ign_source=CASE
                    WHEN vod_players.ign IS NULL AND excluded.ign IS NOT NULL THEN 'postgame'
                    ELSE vod_players.ign_source
                END,
                ign_confidence=COALESCE(vod_players.ign_confidence, excluded.ign_confidence),
                hero=COALESCE(excluded.hero, vod_players.hero),
                hero_confidence=COALESCE(excluded.hero_confidence, vod_players.hero_confidence)
            """,
            (match_id, row.side, target_slot, canonical_ign, row.hero, hero_conf, ign_conf),
        )
        updated += 1

    reconcile_played_heroes(conn, match_id, commit=commit)
    return updated


def reconcile_played_heroes(
    conn: sqlite3.Connection,
    match_id: str,
    *,
    commit: bool = True,
) -> None:
    """Enforce that each side's played heroes in `vod_players.hero` are 5 distinct heroes from that side's picks (T-0251).

    - When HUD/lineup `vod_players.hero` and results `vod_player_postgame.hero` disagree, prefer
      results when valid (in that team's picks when 5 picks are known and not in the opponent's picks),
      otherwise store NULL.
    - Never store the same played hero twice on one side: if a results hero collides with a HUD-only
      hero on another slot, keep results and NULL the HUD slot; if two slots from the same source
      collide on a hero, NULL both.
    """
    p_rows = conn.execute(
        "SELECT side, slot, draft_hero, hero, hero_confidence FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    if not p_rows:
        return

    pg_rows = conn.execute(
        "SELECT side, slot, hero, confidence, field_confidences_json FROM vod_player_postgame WHERE match_id = ?",
        (match_id,),
    ).fetchall()
    pg_by_key: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float]]] = {}
    for side, slot, pg_h, pg_c, fc_json in pg_rows:
        h_conf: Optional[float] = float(pg_c) if pg_c is not None else None
        if fc_json:
            try:
                fc = json.loads(fc_json)
                if isinstance(fc, dict) and fc.get("hero") is not None:
                    h_conf = float(fc["hero"])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        pg_by_key[(str(side), int(slot))] = (str(pg_h) if pg_h else None, h_conf)

    # Collect each team's draft pick pool from vod_players.draft_hero and DRAFT_PICK events.
    picks_by_side: Dict[str, set[str]] = {"blue": set(), "red": set()}
    players_by_side: Dict[str, List[Tuple[int, Optional[str], Optional[str], Optional[float]]]] = {
        "blue": [],
        "red": [],
    }
    for side, slot, d_hero, h_hero, h_conf in p_rows:
        s_str = str(side)
        if s_str not in players_by_side:
            continue
        players_by_side[s_str].append(
            (
                int(slot),
                str(d_hero) if d_hero else None,
                str(h_hero) if h_hero else None,
                float(h_conf) if h_conf is not None else None,
            )
        )
        if d_hero:
            picks_by_side[s_str].add(str(d_hero))

    ev_picks = conn.execute(
        "SELECT side, actor_hero FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_PICK' AND actor_hero IS NOT NULL",
        (match_id,),
    ).fetchall()
    for side, ev_h in ev_picks:
        s_str = str(side)
        if s_str in picks_by_side and ev_h:
            picks_by_side[s_str].add(str(ev_h))

    # Map (side, slot) -> (hero, conf, source) where source is 'results' | 'hud' | None
    resolved: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float], Optional[str]]] = {}
    for side in ("blue", "red"):
        opp = "red" if side == "blue" else "blue"
        team_picks = picks_by_side[side]
        opp_picks = picks_by_side[opp]
        strict_pool = len(team_picks) == 5

        def _is_valid_for_side(
            hero_name: Optional[str],
            _tp: set[str] = team_picks,
            _op: set[str] = opp_picks,
            _sp: bool = strict_pool,
        ) -> bool:
            if not hero_name:
                return False
            if _sp and hero_name not in _tp:
                return False
            if hero_name in _op and hero_name not in _tp:
                return False
            return True

        side_chosen: Dict[int, Tuple[Optional[str], Optional[float], Optional[str]]] = {}
        for slot, _d_hero, hud_h, hud_c in players_by_side[side]:
            pg_h, pg_c = pg_by_key.get((side, slot), (None, None))
            if pg_h is not None:
                if _is_valid_for_side(pg_h):
                    side_chosen[slot] = (pg_h, pg_c, "results")
                else:
                    # Results hero contradicts this team's picks -> NULL (never fall back to a contradictory HUD hero).
                    side_chosen[slot] = (None, None, None)
            elif _is_valid_for_side(hud_h):
                side_chosen[slot] = (hud_h, hud_c, "hud")
            else:
                side_chosen[slot] = (None, None, None)

        # Enforce 5 distinct played heroes on this side: zero duplicates allowed.
        by_hero: Dict[str, List[Tuple[int, Optional[str]]]] = {}
        for slot, (h_val, _c_val, src_val) in side_chosen.items():
            if h_val is not None:
                by_hero.setdefault(h_val, []).append((slot, src_val))
        for _h_val, occ in by_hero.items():
            if len(occ) <= 1:
                continue
            res_slots = [sl for sl, sr in occ if sr == "results"]
            if len(res_slots) == 1:
                keep_sl = res_slots[0]
                for sl, _ in occ:
                    if sl != keep_sl:
                        side_chosen[sl] = (None, None, None)
            else:
                # Multiple slots from the same source claim the same hero -> ambiguous, NULL all colliding slots.
                for sl, _ in occ:
                    side_chosen[sl] = (None, None, None)

        for slot, entry in side_chosen.items():
            resolved[(side, slot)] = entry

    # Cross-side uniqueness: a hero cannot be played on both teams in one draft game.
    blue_heroes = {entry[0]: sl for (sd, sl), entry in resolved.items() if sd == "blue" and entry[0] is not None}
    red_heroes = {entry[0]: sl for (sd, sl), entry in resolved.items() if sd == "red" and entry[0] is not None}
    for dup_h in set(blue_heroes) & set(red_heroes):
        b_in = dup_h in picks_by_side["blue"]
        r_in = dup_h in picks_by_side["red"]
        if b_in and not r_in:
            resolved[("red", red_heroes[dup_h])] = (None, None, None)
        elif r_in and not b_in:
            resolved[("blue", blue_heroes[dup_h])] = (None, None, None)
        else:
            resolved[("blue", blue_heroes[dup_h])] = (None, None, None)
            resolved[("red", red_heroes[dup_h])] = (None, None, None)

    for (side, slot), (h_val, c_val, _src_val) in resolved.items():
        conn.execute(
            "UPDATE vod_players SET hero = ?, hero_confidence = ? WHERE match_id = ? AND side = ? AND slot = ?",
            (h_val, c_val, match_id, side, slot),
        )

    # Recompute canonical fingerprints from COALESCE(hero, draft_hero) + bans so nulling an
    # unconfirmed played hero never wipes a confirmed draft fingerprint.
    pick_rows = conn.execute(
        "SELECT side, slot, COALESCE(hero, draft_hero) FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    bp: List[Optional[str]] = [None] * 5
    rp: List[Optional[str]] = [None] * 5
    for side, s_idx, hero in pick_rows:
        if 0 <= s_idx < 5:
            if side == "blue":
                bp[s_idx] = hero
            elif side == "red":
                rp[s_idx] = hero
    ban_rows = conn.execute(
        "SELECT side, actor_slot, actor_hero FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_BAN'",
        (match_id,),
    ).fetchall()
    bb: List[Optional[str]] = [None] * 5
    rb: List[Optional[str]] = [None] * 5
    for side, s_idx, hero in ban_rows:
        if s_idx is not None and 0 <= s_idx < 5:
            if side == "blue":
                bb[s_idx] = hero
            elif side == "red":
                rb[s_idx] = hero
    fps = draft_fingerprints(bp, rp, bb, rb)
    if fps.fp_picks or fps.fp_unordered:
        conn.execute(
            """
            UPDATE vod_matches
            SET fp_picks = COALESCE(?, fp_picks),
                fp_full = COALESCE(?, fp_full),
                fp_unordered = COALESCE(?, fp_unordered)
            WHERE match_id = ?
            """,
            (fps.fp_picks, fps.fp_full, fps.fp_unordered, match_id),
        )
    if commit:
        conn.commit()


_LOOKALIKE_TRANS = str.maketrans({"1": "i", "l": "i", "0": "o"})


def _fold_ign_lookalike(text: str) -> str:
    """Fold case, spaces, punctuation, and 1/I/l, 0/O lookalikes for cross-screen agreement (T-0198, T-0309)."""
    norm = re.sub(r"[^a-z0-9]+", "", _normalize_ign_glyphs(text).lower())
    return norm.translate(_LOOKALIKE_TRANS)


def _caps_distinguishes_l_over_i(mixed_ign: str, caps_ign: str) -> bool:
    """Return True when `caps_ign` prints unambiguous 'L' where `mixed_ign` has 'i'/'I' (T-0177).

    Capitals-only screens cannot tell case or 1/I apart, but capital 'L' is visually distinct from
    capital 'I', whereas mixed-case italic fonts often misread lowercase 'l' as 'i'.
    """
    m = re.sub(r"[^A-Za-z0-9]+", "", mixed_ign)
    c = re.sub(r"[^A-Za-z0-9]+", "", caps_ign)
    if not m or len(m) != len(c):
        return False
    if _fold_ign_lookalike(m) != _fold_ign_lookalike(c):
        return False
    return any(cm in ("i", "I") and cc == "L" for cm, cc in zip(m, c, strict=True))


def _strip_single_edge_token(text: str) -> Tuple[str, ...]:
    """Return candidate spellings obtained by stripping edge role-icon noise or one short (<=3 alnum) edge token."""
    raw = text.strip()
    cands: List[str] = []
    cleaned = _clean_card_label(raw)
    if cleaned and cleaned != raw:
        cands.append(cleaned)
    toks = raw.split()
    if len(toks) >= 2:
        lead_alnum = re.sub(r"[^A-Za-z0-9]", "", toks[0])
        tail_alnum = re.sub(r"[^A-Za-z0-9]", "", toks[-1])
        rest_after_lead = " ".join(toks[1:])
        rest_before_tail = " ".join(toks[:-1])
        if len(lead_alnum) <= 3 and len(re.sub(r"[^A-Za-z0-9]", "", rest_after_lead)) >= 2:
            cands.append(rest_after_lead)
        if len(tail_alnum) <= 3 and len(re.sub(r"[^A-Za-z0-9]", "", rest_before_tail)) >= 2:
            cands.append(rest_before_tail)
    return tuple(dict.fromkeys(cands))


def _is_edge_expansion_of(noisy: str, clean: str) -> bool:
    """Return True when `noisy` matches `clean` (folded) only after dropping a short leading/trailing edge token."""
    f_clean = _fold_ign_lookalike(clean)
    if len(f_clean) < 2:
        return False
    if _fold_ign_lookalike(noisy) == f_clean:
        return False
    return any(_fold_ign_lookalike(cand) == f_clean for cand in _strip_single_edge_token(noisy))


def _is_single_edit(a: str, b: str) -> bool:
    """Return True iff `a` and `b` have Levenshtein edit distance exactly 1."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for ca, cb in zip(a, b, strict=True) if ca != cb) == 1
    short, long_s = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_s):
        if short[i] == long_s[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _is_uniform_letter_spaced(text: str) -> bool:
    """Return True for uniform single-character tracking like 'Q A Z X' (not a mid-word split)."""
    toks = text.strip().split()
    return len(toks) >= 2 and all(len(t) == 1 and t.isalnum() for t in toks)


def _has_interior_space(text: str) -> bool:
    """Return True when `text` contains at least one interior space that is not uniform 1-char letter spacing."""
    toks = text.strip().split()
    return len(toks) >= 2 and not _is_uniform_letter_spaced(text)


def _space_structure_matches(a: str, b: str) -> bool:
    """Return True when `a` and `b` agree on whether and where non-letter-spaced interior spaces appear (T-0277)."""
    ha = _has_interior_space(a)
    hb = _has_interior_space(b)
    if not ha and not hb:
        return True
    if ha != hb:
        return False
    ta = [_fold_ign_lookalike(t) for t in a.strip().split()]
    tb = [_fold_ign_lookalike(t) for t in b.strip().split()]
    return ta == tb


def _looks_like_split_word_misread(text: str) -> bool:
    """Detect a single-word mixed-case name broken by a letter read as a space (e.g. 'Riven oy', 'Riven L oy').

    Legitimate multi-word names printed in Title Case ('Night Owl'), ALL CAPS ('NIGHT OWL'),
    or all lowercase ('night owl') return False.
    """
    toks = text.strip().split()
    if len(toks) < 2 or _is_uniform_letter_spaced(text):
        return False
    first_starts_upper = bool(toks[0]) and toks[0][0].isupper()
    has_lower_continuation = any(bool(t) and t[0].islower() for t in toks[1:])
    return first_starts_upper and has_lower_continuation


def reconcile_player_igns(
    conn: sqlite3.Connection,
    match_id: str,
    *,
    draft: Optional[DraftResult] = None,
    lineup: Optional[DraftResult] = None,
    postgame: Optional[PostGameResult] = None,
    postgame_slots: Optional[Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]]] = None,
    hud_slot_map: Optional[object] = None,
) -> int:
    """Cross-check draft, line-up and results-screen IGN readings per canonical slot (T-0198).

    Every screen counts as one reading (never an unconditional override):
    - Readings with empty text or missing confidence are ignored (missing confidence stays missing).
    - Results rows are bound via `postgame_slots` to their canonical player slot; unmapped rows are ignored.
    - Reconciliation only acts when >=2 distinct sources cover a slot.
    - Lookalikes (folding case, spaces, punctuation, 1/I/l, 0/O, and short edge extra tokens, plus a
      low-confidence 1-char OCR typo on >=4-char names when confidence differs by >=0.25) cluster as agreement.
    - Within an agreeing or strict-majority cluster, clean spellings beat edge-noisy ones and mixed-case
      spellings are preserved at the highest real confidence; a stored reading is never replaced by a
      lower-confidence reading except on a strict multi-source majority override.
    - Real disagreements without a strict multi-source majority store NULL.
    """
    readings: Dict[Tuple[str, int], List[Tuple[str, str, float]]] = {}

    def add(side: str, slot: Optional[int], source: str, ign: Optional[str], conf: Optional[float]) -> None:
        if ign is None or slot is None or conf is None:
            return
        cleaned = ign.strip()
        if not cleaned:
            return
        readings.setdefault((side, int(slot)), []).append((source, cleaned, float(conf)))

    for source, res in (("draft", draft), ("lineup", lineup)):
        if res is None:
            continue
        for s in list(res.blue_picks) + list(res.red_picks):
            add(s.side, s.slot, source, s.ign, s.ign_confidence)
    if postgame is not None and postgame_slots:
        for row in postgame.rows:
            if not row.ign:
                continue
            mapped = postgame_slots.get((row.side, row.slot))
            if mapped is None:
                continue
            target_slot, _ = mapped
            if target_slot is None:
                continue
            pg_conf = row.field_confidences.get("ign")
            if pg_conf is None:
                pg_conf = row.confidence
            add(row.side, target_slot, "postgame", row.ign, pg_conf)

    hud_raw_by_slot: Dict[Tuple[str, int], List[str]] = {}
    if hud_slot_map is not None:
        bindings = getattr(hud_slot_map, "bindings", None) or {}
        for b in bindings.values():
            c_slot = getattr(b, "canonical_slot", None)
            raw_h = getattr(b, "hud_ign_raw", None)
            b_side = getattr(b, "side", None)
            if c_slot is not None and raw_h and str(raw_h).strip() and b_side:
                hud_raw_by_slot.setdefault((str(b_side), int(c_slot)), []).append(str(raw_h).strip())

    present_screens: set[str] = set()
    if draft is not None:
        present_screens.add("draft")
    if lineup is not None:
        present_screens.add("lineup")
    if postgame is not None:
        present_screens.add("postgame")
    if hud_raw_by_slot:
        present_screens.add("hud")

    if not readings and not present_screens:
        return 0

    screen_has_lower: Dict[str, bool] = {}
    for source, res in (("draft", draft), ("lineup", lineup)):
        if res is not None:
            screen_has_lower[source] = any(
                any(ch.islower() for ch in (s.ign or ""))
                for s in (*res.blue_picks, *res.red_picks)
            )
    if postgame is not None:
        screen_has_lower["postgame"] = any(
            any(ch.islower() for ch in (r.ign or ""))
            for r in postgame.rows
        )
    hud_has_lower = any(
        any(ch.islower() for ch in raw_h)
        for raw_list in hud_raw_by_slot.values()
        for raw_h in raw_list
    )

    source_rank = {"draft": 3, "postgame": 2, "lineup": 1}

    def distinct_sources(cl: List[Tuple[str, str, float]]) -> set:
        return {src for src, _, _ in cl}

    def _hud_confirms_ign(side_k: str, slot_k: int, ign_val: str) -> bool:
        """Return True when a HUD reading for `(side_k, slot_k)` matches `ign_val` folded + space structure."""
        fi = _fold_ign_lookalike(ign_val)
        if not fi:
            return False
        for raw_h in hud_raw_by_slot.get((side_k, slot_k), ()):
            if _fold_ign_lookalike(raw_h) == fi and _space_structure_matches(raw_h, ign_val):
                return True
        return False

    def cluster_sources(side_k: str, slot_k: int, cl: List[Tuple[str, str, float]]) -> set[str]:
        """Return distinct screens confirming `cl`, including HUD when raw text matches folded + space structure (T-0277)."""
        srcs: set[str] = {src for src, _, _ in cl}
        if any(_hud_confirms_ign(side_k, slot_k, ign_m) for _, ign_m, _ in cl):
            srcs.add("hud")
        return srcs

    def _is_leading_char_drop(a: str, b: str) -> bool:
        """Return True when one folded string is strictly the other with its leading character dropped (T-0309)."""
        return (len(a) == len(b) + 1 and a[1:] == b) or (len(b) == len(a) + 1 and b[1:] == a)

    def readings_agree(
        side_k: str,
        slot_k: int,
        a: Tuple[str, str, float],
        b: Tuple[str, str, float],
    ) -> bool:
        _, ign_a, conf_a = a
        _, ign_b, conf_b = b
        fa = _fold_ign_lookalike(ign_a)
        fb = _fold_ign_lookalike(ign_b)
        if not fa or not fb:
            return False
        if fa == fb:
            return _space_structure_matches(ign_a, ign_b)
        if _is_edge_expansion_of(ign_a, ign_b) or _is_edge_expansion_of(ign_b, ign_a):
            return True
        if (
            min(len(fa), len(fb)) >= 4
            and _is_single_edit(fa, fb)
            and not _is_leading_char_drop(fa, fb)
            and abs(conf_a - conf_b) >= 0.25
            and _space_structure_matches(ign_a, ign_b)
        ):
            low_ign = ign_a if conf_a < conf_b else ign_b
            if _hud_confirms_ign(side_k, slot_k, low_ign):
                return False
            return True
        return False

    def cluster(
        side_k: str,
        slot_k: int,
        items: List[Tuple[str, str, float]],
    ) -> List[List[Tuple[str, str, float]]]:
        clusters: List[List[Tuple[str, str, float]]] = []
        for item in items:
            matched_idxs = [
                idx for idx, cl in enumerate(clusters)
                if any(readings_agree(side_k, slot_k, item, other) for other in cl)
            ]
            if not matched_idxs:
                clusters.append([item])
            else:
                primary = clusters[matched_idxs[0]]
                primary.append(item)
                for extra_idx in reversed(matched_idxs[1:]):
                    primary.extend(clusters.pop(extra_idx))
        return clusters

    def rank_key(it: Tuple[str, str, float]) -> Tuple[float, int, int, int, int]:
        src, ign, conf = it
        has_lower = 1 if any(ch.islower() for ch in ign) else 0
        mixed_scr = 1 if screen_has_lower.get(src, False) else 0
        compact = 0 if (" " in ign) else 1
        return (conf, has_lower, mixed_scr, compact, source_rank.get(src, 0))

    def can_distinguish_lookalikes(it: Tuple[str, str, float]) -> bool:
        """True when a reading comes from a screen that is not capitals-only (can tell case and 1/I/l, 0/O apart)."""
        return screen_has_lower.get(it[0], False)

    def _exact_confirming_screens(
        side_k: str,
        slot_k: int,
        sp: str,
        peers: Sequence[Tuple[str, str, float]],
    ) -> set[str]:
        """Return distinct distinguishable screens confirming the exact spelling `sp` (T-0309)."""
        srcs: set[str] = {src for src, ign_p, _ in peers if ign_p == sp}
        if hud_has_lower:
            for raw_h in hud_raw_by_slot.get((side_k, slot_k), ()):
                if _normalize_ign_glyphs(raw_h.strip()) == sp:
                    srcs.add("hud")
                    break
        return srcs

    def pick_from_cluster(
        side_k: str,
        slot_k: int,
        cl: List[Tuple[str, str, float]],
    ) -> Tuple[str, float, str, bool]:
        clean_pool = [
            it for it in cl
            if not any(_is_edge_expansion_of(it[1], other[1]) for other in cl if other is not it)
        ]
        pool = clean_pool if clean_pool else cl
        best = max(pool, key=rank_key)
        folded_best = _fold_ign_lookalike(best[1])
        folded_peers = [it for it in pool if _fold_ign_lookalike(it[1]) == folded_best]
        caps_peers = [it for it in folded_peers if not can_distinguish_lookalikes(it)]

        def _has_l_contradiction(it: Tuple[str, str, float]) -> bool:
            return any(_caps_distinguishes_l_over_i(it[1], cp[1]) for cp in caps_peers)

        # When spellings agree only through folding (1/I/l, 0/O, case), take those characters from
        # a reading on a screen that can distinguish them, whatever the capitals-only reading's
        # confidence. Conversely, when a capitals-only screen prints unambiguous 'L' where a
        # mixed-case reading has 'i'/'I', prefer an uncontradicted mixed-case peer or the
        # capitals-only reading that can tell 'L' from 'I' (T-0205, T-0209, T-0177).
        if not can_distinguish_lookalikes(best):
            distinguishable = [
                it for it in folded_peers
                if can_distinguish_lookalikes(it) and not _has_l_contradiction(it)
            ]
            if distinguishable:
                best = max(distinguishable, key=rank_key)
        elif _has_l_contradiction(best):
            uncontradicted_mixed = [
                it for it in folded_peers
                if can_distinguish_lookalikes(it) and not _has_l_contradiction(it)
            ]
            if uncontradicted_mixed:
                best = max(uncontradicted_mixed, key=rank_key)
            else:
                l_confirming_caps = [
                    cp for cp in caps_peers if _caps_distinguishes_l_over_i(best[1], cp[1])
                ]
                if l_confirming_caps:
                    best = max(l_confirming_caps, key=rank_key)

        # T-0309: Among distinguishable folded peers, if an exact spelling is confirmed by strictly
        # more distinguishable screens than `best`'s exact spelling — backed either by >=2 full screens
        # (draft/lineup/postgame) or by draft + HUD — prefer that multi-screen confirmed spelling.
        # Single-frame postgame + tiny HUD alone never overrides draft's exact spelling on a lookalike.
        exact_majority_won = False
        if can_distinguish_lookalikes(best) and not _has_l_contradiction(best):
            dist_peers = [
                it for it in folded_peers
                if can_distinguish_lookalikes(it) and not _has_l_contradiction(it)
            ]
            best_exact_n = len(_exact_confirming_screens(side_k, slot_k, best[1], dist_peers))
            qualified_winners: List[Tuple[int, Tuple[str, str, float]]] = []
            for it in dist_peers:
                srcs_it = _exact_confirming_screens(side_k, slot_k, it[1], dist_peers)
                non_hud = srcs_it - {"hud"}
                if (
                    len(srcs_it) >= 2
                    and len(srcs_it) > best_exact_n
                    and (len(non_hud) >= 2 or "draft" in non_hud)
                ):
                    qualified_winners.append((len(srcs_it), it))
            if qualified_winners:
                top_n = max(n for n, _ in qualified_winners)
                best = max((it for n, it in qualified_winners if n == top_n), key=rank_key)
                exact_majority_won = True

        spelling = best[1]
        # Confidence always comes from a real reading of the kept exact spelling, never another spelling.
        same = [it for it in pool if it[1] == spelling]
        top_same = max(same, key=lambda it: (it[2], source_rank.get(it[0], 0)))
        return spelling, round(top_same[2], 4), top_same[0], exact_majority_won

    def _space_confirming_sources(
        side_k: str,
        slot_k: int,
        candidate: str,
        items: Sequence[Tuple[str, str, float]],
    ) -> set[str]:
        """Return distinct screens that confirm `candidate`'s interior space structure (T-0277)."""
        srcs: set[str] = {
            src for src, ign_s, _ in items if _has_interior_space(ign_s) and _space_structure_matches(candidate, ign_s)
        }
        for raw_h in hud_raw_by_slot.get((side_k, slot_k), ()):
            if _has_interior_space(raw_h) and _space_structure_matches(candidate, raw_h):
                srcs.add("hud")
        return srcs

    changed = 0
    rows = conn.execute(
        "SELECT side, slot, ign, ign_confidence, ign_source FROM vod_players WHERE match_id = ?",
        (match_id,),
    ).fetchall()
    for side, slot, cur_ign, cur_conf, cur_src in rows:
        slot_i = int(slot)
        rd = readings.get((side, slot_i)) or []
        if len(distinct_sources(rd)) < 2:
            if cur_ign is not None:
                # T-0309: A name read only on the end-of-game results screen (draft/lineup missed the slot)
                # is kept only when another screen (HUD) confirms it; otherwise store NULL.
                if (
                    cur_src == "postgame"
                    and len(present_screens) >= 2
                    and "hud" not in cluster_sources(side, slot_i, rd)
                ):
                    conn.execute(
                        "UPDATE vod_players SET ign = NULL, ign_confidence = NULL, ign_source = NULL "
                        "WHERE match_id = ? AND side = ? AND slot = ?",
                        (match_id, side, slot),
                    )
                    changed += 1
                    continue
                # T-0309: When only one screen in {draft, lineup, postgame} read this slot, a disagreeing
                # HUD reading on the same slot is a 1-vs-1 cross-screen disagreement -> store NULL.
                slot_hud = hud_raw_by_slot.get((side, slot_i)) or []
                if slot_hud and rd and "hud" not in cluster_sources(side, slot_i, rd):
                    conn.execute(
                        "UPDATE vod_players SET ign = NULL, ign_confidence = NULL, ign_source = NULL "
                        "WHERE match_id = ? AND side = ? AND slot = ?",
                        (match_id, side, slot),
                    )
                    changed += 1
                    continue
            # T-0277: Even when only one screen read this slot (e.g. draft missed and results backfilled,
            # or vice versa), never keep an interior-spaced reading that no other screen confirms when
            # multiple screens exist in the match or when it looks like a letter-read-as-space split.
            if cur_ign is not None and _has_interior_space(cur_ign):
                conf_srcs = _space_confirming_sources(side, slot_i, cur_ign, rd)
                if cur_src:
                    conf_srcs.add(str(cur_src))
                if len(conf_srcs) < 2 and (len(present_screens) >= 2 or _looks_like_split_word_misread(cur_ign)):
                    conn.execute(
                        "UPDATE vod_players SET ign = NULL, ign_confidence = NULL, ign_source = NULL "
                        "WHERE match_id = ? AND side = ? AND slot = ?",
                        (match_id, side, slot),
                    )
                    changed += 1
            continue
        clusters = cluster(side, slot_i, rd)
        clusters.sort(
            key=lambda cl: (len(cluster_sources(side, slot_i, cl)), max(it[2] for it in cl)),
            reverse=True,
        )
        is_majority_override = False
        exact_majority_won = False
        win_cluster: List[Tuple[str, str, float]] = []
        chosen_ign: Optional[str]
        chosen_conf: Optional[float]
        chosen_src: Optional[str]
        if len(clusters) == 1:
            win_cluster = clusters[0]
            chosen_ign, chosen_conf, chosen_src, exact_majority_won = pick_from_cluster(side, slot_i, win_cluster)
        elif len(cluster_sources(side, slot_i, clusters[0])) > len(cluster_sources(side, slot_i, clusters[1])):
            is_majority_override = True
            win_cluster = clusters[0]
            chosen_ign, chosen_conf, chosen_src, exact_majority_won = pick_from_cluster(side, slot_i, win_cluster)
        else:
            # Real disagreement without a strict multi-source majority: store NULL, never a guess.
            chosen_ign = None
            chosen_conf = None
            chosen_src = None

        # T-0277: If the chosen spelling still carries a non-letter-spaced interior space, require at least
        # 2 distinct screens to confirm that exact interior spacing; otherwise store NULL.
        if chosen_ign is not None and _has_interior_space(chosen_ign):
            if len(_space_confirming_sources(side, slot_i, chosen_ign, win_cluster)) < 2:
                chosen_ign = None
                chosen_conf = None
                chosen_src = None

        cur_is_caps_only = (
            cur_ign is not None
            and not any(ch.islower() for ch in cur_ign)
            and (cur_src is None or not screen_has_lower.get(cur_src, False))
        )
        win_caps = [it for it in win_cluster if not can_distinguish_lookalikes(it)]
        is_caps_refinement = (
            chosen_ign is not None
            and cur_ign is not None
            and (
                (
                    cur_is_caps_only
                    and _fold_ign_lookalike(chosen_ign) == _fold_ign_lookalike(cur_ign)
                    and screen_has_lower.get(chosen_src or "", False)
                )
                or (
                    not cur_is_caps_only
                    and _fold_ign_lookalike(chosen_ign) == _fold_ign_lookalike(cur_ign)
                    and any(_caps_distinguishes_l_over_i(cur_ign, cp[1]) for cp in win_caps)
                    and not any(_caps_distinguishes_l_over_i(chosen_ign, cp[1]) for cp in win_caps)
                )
            )
        )
        is_exact_spelling_majority = (
            exact_majority_won
            and chosen_ign is not None
            and cur_ign is not None
            and chosen_ign != cur_ign
            and _fold_ign_lookalike(chosen_ign) == _fold_ign_lookalike(cur_ign)
        )
        # Never replace a stored reading with a lower-confidence one (unless a strict multi-source majority
        # overrode a lone misread, a multi-screen exact spelling overrode a 1-screen lookalike, a capitals-only
        # reading is refined by a distinguishable screen, or a real disagreement cleared it to NULL).
        if (
            chosen_ign is not None
            and chosen_conf is not None
            and not is_majority_override
            and not is_exact_spelling_majority
            and not is_caps_refinement
            and cur_ign is not None
            and cur_conf is not None
            and chosen_conf < float(cur_conf)
        ):
            continue

        if chosen_ign == cur_ign and chosen_conf == cur_conf and chosen_src == cur_src:
            continue
        conn.execute(
            "UPDATE vod_players SET ign = ?, ign_confidence = ?, ign_source = ? "
            "WHERE match_id = ? AND side = ? AND slot = ?",
            (chosen_ign, chosen_conf, chosen_src, match_id, side, slot),
        )
        changed += 1
    if changed:
        conn.commit()
    return changed
