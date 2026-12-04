"""Post-Game 5v5 stat table OCR with x-band column binding, per-field confidence, and HUD reconciliation."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from draftvision.hud_slots import ign_similarity
from draftvision.ocr.draft import HeroResolver
from draftvision.ocr.engines import AppleVisionEngine, OCRBox, parse_gold_value
from draftvision.profiles import LayoutProfile
from draftvision.schema import draft_fingerprints

_KDA_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})")
_PCT_RE = re.compile(r"(\d{1,3})\s*%")
_MVP_SCORE_RE = re.compile(r"\b(\d{1,2}\.\d)\b")
_GOLD_K_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*[kK]\b")
_INT_STAT_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{4,6})\b")
_ROLE_EDGE_NOISE_RE = re.compile(r"^(?:[•·€§ẠA-Z]\s+)|(?:\s+[€§A-Z])$")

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

    def as_dict(self) -> Dict:
        return {
            "rows": [asdict(r) for r in self.rows],
            "blue_kills": self.blue_kills,
            "red_kills": self.red_kills,
            "blue_gold": self.blue_gold,
            "red_gold": self.red_gold,
            "winner_side": self.winner_side,
            "reconciled_with_hud": self.reconciled_with_hud,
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


_ROLE_EDGE_NOISE_RE = re.compile(r"^(?:[•·€§¶ẠA-Z]\s+|\d{1,2}\s+)|(?:\s+(?:[€§¶→&'A-Z]|T/))$")


def _clean_card_label(text: str) -> str:
    """Strip single-character role-icon and level OCR artifacts around post-game hero/IGN labels."""
    s = text.strip()
    s = re.sub(r"^[•·€§¶@]+\s*", "", s)
    s = re.sub(r"\s*[•·€§¶→&'@]+$", "", s)
    # Strip isolated 1-letter role badge / level prefix/suffix separated by whitespace (e.g. 'C Lutpiii', '21 Kiboy', 'alekk Z').
    for _ in range(2):
        s = _ROLE_EDGE_NOISE_RE.sub("", s).strip()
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
    # Handle 1-char leading role-icon glued to hero name (e.g. 'ẠLANCELOT' -> 'LANCELOT', 'VUZHONG' -> 'YU ZHONG').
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
        elif txt.isdigit() and gpm is None and _in_band(rx, bands.get("gpm")):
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


def parse_postgame_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
    resolver: Optional[HeroResolver] = None,
    hud_blue_kills: Optional[int] = None,
    hud_red_kills: Optional[int] = None,
    hud_blue_gold: Optional[int] = None,
    hud_red_gold: Optional[int] = None,
) -> PostGameResult:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = profile.get("postgame", "stats_table").to_pixels(w, h)
    table_crop = frame_bgr[y1:y2, x1:x2]
    vision = vision_engine or AppleVisionEngine(recognition_level="accurate", unit="line")
    table_upscale = 1.0 if profile.postgame_layout == "mirrored_cards" else 1.5
    boxes = vision.read_boxes(table_crop, upscale=table_upscale)
    bands = profile.postgame_bands or None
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
    if winner_side != parsed.winner_side:
        parsed = replace(parsed, winner_side=winner_side)

    return reconcile_postgame_with_hud(
        parsed,
        hud_blue_kills=hud_blue_kills,
        hud_red_kills=hud_red_kills,
        hud_blue_gold=hud_blue_gold,
        hud_red_gold=hud_red_gold,
    )


def save_postgame_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    result: PostGameResult,
    *,
    backfill_players: bool = True,
) -> None:
    """Persist post-game rows (including per-field confidences) and optionally backfill post-swap heroes."""
    if result.winner_side is not None:
        conn.execute(
            "UPDATE vod_matches SET winner_side = COALESCE(?, winner_side) WHERE match_id = ?",
            (result.winner_side, match_id),
        )
    for row in result.rows:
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
                row.slot,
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
        backfill_players_from_postgame(conn, match_id, result, commit=False)
    conn.commit()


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
    # Leading/trailing single-char icon artifacts (e.g., role icon fused onto IGN -> 'ASANZ', '& Skylar', '121 Kiboy').
    stripped_lead = re.sub(r"^[^A-Za-z0-9]+", "", raw_ign.strip()).strip()
    if stripped_lead and stripped_lead not in variants:
        variants.append(stripped_lead)
    parts = stripped_lead.split()
    if len(parts) >= 2 and (len(parts[0]) <= 3 or parts[0].isdigit()):
        tail = " ".join(parts[1:]).strip()
        if tail and tail not in variants:
            variants.append(tail)
    if len(stripped_lead) >= 4:
        variants.append(stripped_lead[1:])
        variants.append(stripped_lead[:-1])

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
    commit: bool = True,
) -> int:
    """Backfill final post-swap heroes into `vod_players` (matched by IGN when present) and recompute fingerprints."""
    existing = conn.execute(
        "SELECT side, slot, ign FROM vod_players WHERE match_id = ?",
        (match_id,),
    ).fetchall()
    existing_by_side: Dict[str, List[Tuple[int, Optional[str]]]] = {"blue": [], "red": []}
    for side, slot, ign in existing:
        existing_by_side[side].append((int(slot), ign))

    updated = 0
    used_by_side: Dict[str, set[int]] = {"blue": set(), "red": set()}
    for row in result.rows:
        if row.hero is None and row.ign is None:
            continue
        target_slot = row.slot
        canonical_ign = row.ign
        side_existing = existing_by_side.get(row.side, [])
        if row.ign and side_existing:
            m_slot, m_ign = _match_postgame_ign_to_known(
                row.ign,
                side_existing,
                used_slots=used_by_side[row.side],
            )
            if m_slot is not None:
                target_slot = m_slot
                canonical_ign = m_ign or row.ign
        used_by_side[row.side].add(target_slot)

        hero_conf = row.field_confidences.get("hero", row.confidence) if row.hero is not None else None
        ign_conf = row.field_confidences.get("ign", row.confidence) if canonical_ign is not None else None
        conn.execute(
            """
            INSERT INTO vod_players (match_id, side, slot, ign, hero, hero_confidence, ign_confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, side, slot) DO UPDATE SET
                ign=COALESCE(vod_players.ign, excluded.ign),
                ign_confidence=COALESCE(vod_players.ign_confidence, excluded.ign_confidence),
                hero=COALESCE(excluded.hero, vod_players.hero),
                hero_confidence=COALESCE(excluded.hero_confidence, vod_players.hero_confidence)
            """,
            (match_id, row.side, target_slot, canonical_ign, row.hero, hero_conf, ign_conf),
        )
        updated += 1

    # Recompute canonical fingerprints from final post-swap vod_players + bans.
    pick_rows = conn.execute(
        "SELECT side, slot, hero FROM vod_players WHERE match_id = ? ORDER BY side, slot",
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
    return updated
