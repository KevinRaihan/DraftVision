"""Post-Game 5v5 stat table OCR and live HUD reconciliation (ADR-0007)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from draftvision.ocr.draft import HeroResolver
from draftvision.ocr.engines import AppleVisionEngine, OCRBox, parse_gold_value
from draftvision.profiles import LayoutProfile

_KDA_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})")
_PCT_RE = re.compile(r"(\d{1,3})\s*%")
_MVP_SCORE_RE = re.compile(r"\b(\d{1,2}\.\d)\b")
_INT_STAT_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d{4,6})\b")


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


def _parse_single_player_tokens(
    side: str,
    slot: int,
    tokens: Sequence[OCRBox],
    *,
    resolver: Optional[HeroResolver] = None,
) -> PostGamePlayerRow:
    if not tokens:
        return PostGamePlayerRow(side=side, slot=slot)

    ordered = sorted(tokens, key=lambda b: b.bbox[0])
    joined = " ".join(b.text for b in ordered)

    kills = deaths = assists = None
    kda_m = _KDA_RE.search(joined)
    if kda_m:
        kills, deaths, assists = int(kda_m.group(1)), int(kda_m.group(2)), int(kda_m.group(3))

    kp = None
    pct_m = _PCT_RE.search(joined)
    if pct_m:
        pct_val = int(pct_m.group(1))
        if 0 <= pct_val <= 100:
            kp = round(pct_val / 100.0, 4)

    mvp_score = None
    is_mvp: Optional[int] = 1 if re.search(r"\bMVP\b", joined, re.IGNORECASE) else None
    for b in ordered:
        if "k" in b.text.lower() or "%" in b.text or "/" in b.text:
            continue
        sm = _MVP_SCORE_RE.search(b.text)
        if sm:
            val = float(sm.group(1))
            if 1.0 <= val <= 20.0:
                mvp_score = val
                break

    # Collect numeric stats: gold (e.g. 12.4K or 4-5 digit integer) and optional damage figures.
    gold: Optional[int] = None
    gpm: Optional[float] = None
    large_ints: List[int] = []
    for b in ordered:
        txt = b.text.strip()
        if "/" in txt or "%" in txt:
            continue
        if re.search(r"\d+(\.\d+)?\s*[kK]\b", txt):
            g = parse_gold_value(txt)
            if g is not None and gold is None:
                gold = g
                continue
        im = _INT_STAT_RE.search(txt)
        if im:
            large_ints.append(int(im.group(1).replace(",", "")))
        elif txt.isdigit():
            val = int(txt)
            if 200 <= val <= 1500 and gpm is None and gold is not None:
                gpm = float(val)

    hero_damage = damage_taken = turret_damage = None
    if gold is None and large_ints:
        # First large integer in standard scoreboard order is player gold; subsequent ones are damage stats.
        gold = large_ints[0]
        dmg_vals = large_ints[1:]
    else:
        dmg_vals = large_ints

    if len(dmg_vals) >= 1:
        hero_damage = dmg_vals[0]
    if len(dmg_vals) >= 2:
        damage_taken = dmg_vals[1]
    if len(dmg_vals) >= 3:
        turret_damage = dmg_vals[2]

    hero: Optional[str] = None
    ign: Optional[str] = None
    for b in ordered:
        txt = b.text.strip()
        if not txt or _KDA_RE.search(txt) or _PCT_RE.search(txt) or _INT_STAT_RE.search(txt):
            continue
        if re.fullmatch(r"[\d.,kK/]+", txt) or txt.upper() in ("MVP", "GOLD", "GPM", "KDA", "DMG"):
            continue
        if resolver is not None and hero is None:
            resolved = resolver.resolve(txt)
            if resolved is not None:
                hero = resolved
                continue
        if ign is None:
            ign = txt

    conf = round(sum(b.confidence for b in ordered) / len(ordered), 4)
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
        confidence=conf,
    )


def parse_postgame_lines(
    boxes: Sequence[OCRBox],
    width: int,
    height: int,
    *,
    resolver: Optional[HeroResolver] = None,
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
        for slot in range(5):
            rows.append(
                _parse_single_player_tokens(
                    side, slot, buckets[(side, slot)], resolver=resolver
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
    """Persist post-game player rows into `vod_player_postgame`."""
    for row in result.rows:
        conn.execute(
            """
            INSERT INTO vod_player_postgame (
                match_id, side, slot, hero, kills, deaths, assists, gold, gpm,
                hero_damage, damage_taken, turret_damage, teamfight_participation,
                mvp_score, is_mvp, final_items_json, reconciled_with_hud, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, side, slot) DO UPDATE SET
                hero=excluded.hero,
                kills=excluded.kills,
                deaths=excluded.deaths,
                assists=excluded.assists,
                gold=excluded.gold,
                gpm=excluded.gpm,
                hero_damage=excluded.hero_damage,
                damage_taken=excluded.damage_taken,
                turret_damage=excluded.turret_damage,
                teamfight_participation=excluded.teamfight_participation,
                mvp_score=excluded.mvp_score,
                is_mvp=excluded.is_mvp,
                final_items_json=excluded.final_items_json,
                reconciled_with_hud=excluded.reconciled_with_hud,
                confidence=excluded.confidence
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
