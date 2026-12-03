"""Post-Game 5v5 stat table OCR with x-band column binding, per-field confidence, and HUD reconciliation."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from draftvision.ocr.draft import HeroResolver
from draftvision.ocr.engines import AppleVisionEngine, OCRBox, parse_gold_value
from draftvision.profiles import LayoutProfile

_KDA_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})")
_PCT_RE = re.compile(r"(\d{1,3})\s*%")
_MVP_SCORE_RE = re.compile(r"\b(\d{1,2}\.\d)\b")
_GOLD_K_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*[kK]\b")
_INT_STAT_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{4,6})\b")

# Normalized x-bands within each team's half of the 5v5 side-by-side table.
DEFAULT_POSTGAME_BANDS: Dict[str, Tuple[float, float]] = {
    "name": (0.00, 0.44),
    "kda": (0.24, 0.64),
    "gold": (0.42, 0.78),
    "mvp": (0.68, 1.00),
    "kp": (0.60, 1.00),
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


def _rel_x(box: OCRBox, half_origin: float, half_width: float) -> float:
    cx = box.bbox[0] + box.bbox[2] / 2.0
    return (cx - half_origin) / max(1.0, half_width)


def _in_band(rx: float, band: Tuple[float, float]) -> bool:
    return band[0] <= rx <= band[1]


def _parse_single_player_tokens(
    side: str,
    slot: int,
    tokens: Sequence[OCRBox],
    *,
    half_origin: float,
    half_width: float,
    resolver: Optional[HeroResolver] = None,
    bands: Dict[str, Tuple[float, float]] = DEFAULT_POSTGAME_BANDS,
) -> PostGamePlayerRow:
    if not tokens:
        return PostGamePlayerRow(side=side, slot=slot)

    ordered = sorted(tokens, key=lambda b: (b.bbox[0], b.bbox[1]))
    field_confs: Dict[str, float] = {}

    kills = deaths = assists = None
    for b in ordered:
        rx = _rel_x(b, half_origin, half_width)
        if not _in_band(rx, bands["kda"]):
            continue
        kda_m = _KDA_RE.search(b.text)
        if kda_m:
            kills, deaths, assists = int(kda_m.group(1)), int(kda_m.group(2)), int(kda_m.group(3))
            field_confs["kda"] = round(b.confidence, 4)
            break

    kp: Optional[float] = None
    for b in ordered:
        rx = _rel_x(b, half_origin, half_width)
        if not _in_band(rx, bands["kp"]):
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
        rx = _rel_x(b, half_origin, half_width)
        txt = b.text.strip()
        if "/" in txt or "%" in txt:
            continue
        if _in_band(rx, bands["gold"]):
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

    # MVP score strictly bound to the MVP x-band so a dropped-K gold decimal (e.g. 13.1 in gold band) never becomes mvp_score!
    mvp_score: Optional[float] = None
    is_mvp: Optional[int] = None
    for idx_b, b in enumerate(ordered):
        if idx_b == gold_box_id:
            continue
        rx = _rel_x(b, half_origin, half_width)
        txt = b.text.strip()
        if re.search(r"\bMVP\b", txt, re.IGNORECASE) and _in_band(rx, bands["mvp"]):
            is_mvp = 1
            field_confs["is_mvp"] = round(b.confidence, 4)
        if "k" in txt.lower() or "%" in txt or "/" in txt:
            continue
        if _in_band(rx, bands["mvp"]) and mvp_score is None:
            sm = _MVP_SCORE_RE.search(txt)
            if sm:
                val = float(sm.group(1))
                if 1.0 <= val <= 20.0:
                    mvp_score = val
                    field_confs["mvp_score"] = round(b.confidence, 4)

    # Damage stats only populated from tokens strictly outside the gold band (never shifted into gold!).
    hero_damage = damage_taken = turret_damage = None
    dmg_tokens: List[Tuple[int, float]] = []
    for idx_b, b in enumerate(ordered):
        if idx_b == gold_box_id:
            continue
        rx = _rel_x(b, half_origin, half_width)
        txt = b.text.strip()
        if "/" in txt or "%" in txt or _GOLD_K_RE.search(txt):
            continue
        if rx > bands["gold"][1]:
            im = _INT_STAT_RE.search(txt)
            if im:
                dmg_tokens.append((int(im.group(1).replace(",", "")), round(b.confidence, 4)))
            elif txt.isdigit() and gpm is None:
                val = int(txt)
                if 200 <= val <= 1500:
                    gpm = float(val)
                    field_confs["gpm"] = round(b.confidence, 4)

    if len(dmg_tokens) >= 1:
        hero_damage, field_confs["hero_damage"] = dmg_tokens[0]
    if len(dmg_tokens) >= 2:
        damage_taken, field_confs["damage_taken"] = dmg_tokens[1]
    if len(dmg_tokens) >= 3:
        turret_damage, field_confs["turret_damage"] = dmg_tokens[2]

    # Name / Hero tokens strictly inside the name x-band: never run fuzzy/prefix matching on IGN!
    text_tokens: List[OCRBox] = []
    for b in ordered:
        rx = _rel_x(b, half_origin, half_width)
        if not _in_band(rx, bands["name"]):
            continue
        txt = b.text.strip()
        if not txt or _KDA_RE.search(txt) or _PCT_RE.search(txt) or _INT_STAT_RE.search(txt):
            continue
        if re.fullmatch(r"[\d.,kK/]+", txt) or txt.upper() in ("MVP", "GOLD", "GPM", "KDA", "DMG"):
            continue
        text_tokens.append(b)

    ign: Optional[str] = None
    hero: Optional[str] = None
    hero_match_kind: Optional[str] = None
    if len(text_tokens) >= 2:
        # First label is IGN, second label is hero name.
        ign_box = text_tokens[0]
        hero_box = text_tokens[1]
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
        # Single label in name band is player IGN unless it is an exact canonical hero name.
        if resolver is not None:
            resolved, kind, mult = resolver.resolve_with_kind(
                only.text.strip(),
                allow_fuzzy=False,
                allow_prefix=False,
            )
            if resolved is not None:
                hero = resolved
                hero_match_kind = kind
                field_confs["hero"] = round(only.confidence * mult, 4)
            else:
                ign = only.text.strip()
                field_confs["ign"] = round(only.confidence, 4)
        else:
            ign = only.text.strip()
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
    bands: Dict[str, Tuple[float, float]] = DEFAULT_POSTGAME_BANDS,
) -> PostGameResult:
    """Parse Apple Vision OCR boxes from a 5v5 side-by-side post-game stats table."""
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
                    bands=bands,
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
    boxes = vision.read_boxes(table_crop, upscale=1.5)
    parsed = parse_postgame_lines(boxes, table_crop.shape[1], table_crop.shape[0], resolver=resolver)
    return reconcile_postgame_with_hud(
        parsed,
        hud_blue_kills=hud_blue_kills,
        hud_red_kills=hud_red_kills,
        hud_blue_gold=hud_blue_gold,
        hud_red_gold=hud_red_gold,
    )


def save_postgame_to_db(conn: sqlite3.Connection, match_id: str, result: PostGameResult) -> None:
    """Persist post-game player rows into `vod_player_postgame` without overwriting known values with NULL."""
    for row in result.rows:
        conn.execute(
            """
            INSERT INTO vod_player_postgame (
                match_id, side, slot, hero, kills, deaths, assists, gold, gpm,
                hero_damage, damage_taken, turret_damage, teamfight_participation,
                mvp_score, is_mvp, final_items_json, reconciled_with_hud, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                confidence=COALESCE(excluded.confidence, vod_player_postgame.confidence)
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
            ),
        )
    conn.commit()
