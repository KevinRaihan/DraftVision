"""3-tier Apple Silicon HUD OCR reader producing ADR-0007 HUDFrameReading rows."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.ocr.engines import (
    FixedFontDigitMatcher,
    RapidOCREngine,
    parse_game_clock,
    parse_gold_value,
)
from draftvision.profiles import LayoutProfile
from draftvision.scene import SceneDecision


@dataclass(frozen=True)
class HUDFrameReading:
    frame_idx: int
    vod_time_s: float
    scene: str
    is_valid: bool
    game_clock_s: Optional[float] = None
    clock_confidence: Optional[float] = None
    blue_kills: Optional[int] = None
    red_kills: Optional[int] = None
    kills_confidence: Optional[float] = None
    blue_gold: Optional[int] = None
    red_gold: Optional[int] = None
    gold_confidence: Optional[float] = None
    blue_turrets: Optional[int] = None
    red_turrets: Optional[int] = None
    turrets_confidence: Optional[float] = None
    blue_turtles: Optional[int] = None
    red_turtles: Optional[int] = None
    turtles_confidence: Optional[float] = None
    blue_lords: Optional[int] = None
    red_lords: Optional[int] = None
    lords_confidence: Optional[float] = None
    game_index: int = 0
    pause_started_vod_s: Optional[float] = None

    def as_dict(self) -> Dict:
        return asdict(self)


def vod_time_to_frame_key(vod_time_s: float) -> int:
    """Convert absolute VOD timestamp (seconds) to a deterministic millisecond row key."""
    return max(0, int(round(vod_time_s * 1000.0)))


def parse_counter_int(text: Optional[str], *, min_val: int = 0, max_val: int = 99) -> Optional[int]:
    """Parse small integer HUD counters (kills, turrets, turtles, lords)."""
    if not text:
        return None
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    digits = re.sub(r"[^\d]", "", cleaned)
    if not digits or len(digits) > 3:
        return None
    val = int(digits)
    if not (min_val <= val <= max_val):
        return None
    return val


def ensure_match_row(
    conn: sqlite3.Connection,
    match_id: str,
    *,
    source_url: Optional[str] = None,
    profile_name: Optional[str] = None,
) -> None:
    """Create or validate `vod_matches` row; refuse binding an existing match_id to a different source_url."""
    existing = conn.execute(
        "SELECT source_url, profile_name FROM vod_matches WHERE match_id = ?",
        (match_id,),
    ).fetchone()
    if existing is not None:
        prev_url = existing["source_url"]
        if prev_url and source_url and prev_url != source_url:
            raise ValueError(
                f"match_id {match_id!r} already exists with source_url={prev_url!r}; "
                f"refusing overwrite with {source_url!r}"
            )
        if not prev_url and source_url:
            conn.execute(
                "UPDATE vod_matches SET source_url = COALESCE(source_url, ?), profile_name = COALESCE(profile_name, ?) WHERE match_id = ?",
                (source_url, profile_name, match_id),
            )
        return
    conn.execute(
        "INSERT INTO vod_matches (match_id, source_url, profile_name) VALUES (?, ?, ?)",
        (match_id, source_url, profile_name),
    )


class HUDReader:
    """
    Profile-driven top-bar HUD OCR using Tier 1 consensus fixed-font NCC with Tier 2 RapidOCR fallback.

    Enforces ADR-0007: non-live frames (`is_valid=False`) emit all-NULL telemetry, single-digit
    counter reads that disagree on padded 3x re-OCR or stored templates are rejected rather than
    learned, and Tier 1 periodically re-verifies against Tier 2.
    """

    def __init__(
        self,
        profile: LayoutProfile,
        *,
        rapid_engine: Optional[RapidOCREngine] = None,
        digit_matcher: Optional[FixedFontDigitMatcher] = None,
        min_confidence: float = 0.55,
        reverify_interval: int = 10,
    ) -> None:
        self.profile = profile
        self.rapid = rapid_engine or RapidOCREngine()
        self.tier1 = digit_matcher if digit_matcher is not None else FixedFontDigitMatcher()
        self.min_confidence = min_confidence
        self.reverify_interval = max(1, reverify_interval)
        self.tier1_hits = 0
        self.tier2_hits = 0
        self._tier1_since_verify: Dict[str, int] = {}

    def _crop(self, frame_bgr: np.ndarray, key: str) -> Optional[np.ndarray]:
        top_bar = self.profile.groups.get("top_bar") or {}
        if key not in top_bar:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = top_bar[key].to_pixels(w, h)
        crop = frame_bgr[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def _font_bank_key(self, key: str) -> Optional[str]:
        if key in ("blue_kills", "red_kills"):
            return f"{self.profile.name}:kills"
        if key in ("blue_turret", "red_turret", "blue_turtle", "red_turtle", "blue_lord", "red_lord"):
            return f"{self.profile.name}:counters"
        return None

    @staticmethod
    def _is_light_bg(crop: np.ndarray) -> bool:
        border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
        return float(np.median(border)) > 180.0

    @staticmethod
    def _clean_light_counter_crop(crop: np.ndarray) -> np.ndarray:
        """Isolate dark neutral digit ink on bright light-background HUD bars (removes adjacent colored icons)."""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Colored broadcast icons (teal turtle/lord/turret) have high saturation; black digits have low S and low V.
        ink_mask = (hsv[:, :, 2] < 135) & (hsv[:, :, 1] < 95)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        cleaned = np.full_like(gray, 245, dtype=np.uint8)
        cleaned[ink_mask] = gray[ink_mask]
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    def _read_padded_upscale(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        up = cv2.resize(crop, (0, 0), fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
        pad_val = (245, 245, 245) if self._is_light_bg(crop) else (20, 20, 20)
        padded = cv2.copyMakeBorder(up, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=pad_val)
        return self.rapid.read_line(padded)

    def _read_text(
        self,
        frame_bgr: np.ndarray,
        key: str,
        *,
        vod_time_s: Optional[float] = None,
    ) -> Tuple[Optional[str], float]:
        crop = self._crop(frame_bgr, key)
        if crop is None:
            return (None, 0.0)
        roi_tag = self._font_bank_key(key)
        is_light_counter = (
            roi_tag is not None
            and roi_tag.endswith(":counters")
            and crop.shape[0] <= 64
            and crop.shape[1] <= 64
            and self._is_light_bg(crop)
        )
        work_crop = self._clean_light_counter_crop(crop) if is_light_counter else crop

        needs_reverify = (
            roi_tag is not None
            and self._tier1_since_verify.get(key, 0) >= self.reverify_interval
        )
        t1_before_reverify: Optional[str] = None
        if roi_tag is not None:
            if not needs_reverify:
                t1_txt, t1_conf = self.tier1.read(roi_tag, work_crop)
                if t1_txt is not None and t1_conf >= self.min_confidence:
                    self.tier1_hits += 1
                    self._tier1_since_verify[key] = self._tier1_since_verify.get(key, 0) + 1
                    return (t1_txt, t1_conf)
            else:
                t1_before_reverify, _ = self.tier1.read(roi_tag, work_crop)

        if is_light_counter:
            t2_txt, t2_conf = self._read_padded_upscale(work_crop)
        else:
            t2_txt, t2_conf = self.rapid.read_line(work_crop)
        self.tier2_hits += 1
        self._tier1_since_verify[key] = 0

        if roi_tag is None:
            return (t2_txt, t2_conf)

        cleaned = re.sub(r"\s+", "", t2_txt or "")
        # Cross-check small single-digit '1' reads against padded 3x upscale to catch clipped '7' -> '1' (T-0124).
        # Light counters already read via padded 3x upscale above; run the cross-check for raw dark-bar reads.
        disagreed = False
        if (
            not is_light_counter
            and cleaned == "1"
            and work_crop.shape[0] <= 64
            and work_crop.shape[1] <= 64
        ):
            up_txt, up_conf = self._read_padded_upscale(work_crop)
            up_clean = re.sub(r"\s+", "", up_txt or "")
            if up_clean == "7":
                disagreed = True
                if up_conf >= 0.60:
                    t2_txt, t2_conf = ("7", up_conf)
                    cleaned = "7"
                else:
                    return (None, 0.0)
            elif up_clean.isdigit() and up_clean != cleaned and up_conf >= 0.65:
                return (None, 0.0)

        # If periodic Tier-2 recheck disagrees with a learned Tier-1 template, evict the wrong template (T-0124).
        if (
            needs_reverify
            and t1_before_reverify is not None
            and cleaned.isdigit()
            and t2_conf >= self.min_confidence
            and t1_before_reverify != cleaned
        ):
            self.tier1.evict(roi_tag, set(t1_before_reverify) | set(cleaned))
        elif cleaned.isdigit() and not self.tier1.verify(roi_tag, work_crop, cleaned):
            return (None, 0.0)

        if cleaned.isdigit() and t2_conf >= 0.85 and not disagreed:
            self.tier1.learn(
                roi_tag,
                work_crop,
                cleaned,
                confidence=t2_conf,
                field_key=key,
                vod_time_s=vod_time_s,
            )
        return (t2_txt, t2_conf)

    def read_clock(self, clock_crop: np.ndarray) -> Tuple[Optional[float], float]:
        t2_txt, t2_conf = self.rapid.read_line(clock_crop)
        self.tier2_hits += 1
        parsed = parse_game_clock(t2_txt)
        return (parsed, t2_conf if parsed is not None else 0.0)

    def _read_pair_int(
        self,
        frame_bgr: np.ndarray,
        blue_key: str,
        red_key: str,
        *,
        max_val: int,
        vod_time_s: Optional[float] = None,
    ) -> Tuple[Optional[int], Optional[int], Optional[float]]:
        b_txt, b_conf = self._read_text(frame_bgr, blue_key, vod_time_s=vod_time_s)
        r_txt, r_conf = self._read_text(frame_bgr, red_key, vod_time_s=vod_time_s)
        b_val = parse_counter_int(b_txt, max_val=max_val) if b_conf >= self.min_confidence else None
        r_val = parse_counter_int(r_txt, max_val=max_val) if r_conf >= self.min_confidence else None
        confs = [c for v, c in ((b_val, b_conf), (r_val, r_conf)) if v is not None]
        pair_conf = round(min(confs), 4) if confs else None
        return (b_val, r_val, pair_conf)

    def _read_pair_gold(
        self,
        frame_bgr: np.ndarray,
        *,
        vod_time_s: Optional[float] = None,
    ) -> Tuple[Optional[int], Optional[int], Optional[float]]:
        b_txt, b_conf = self._read_text(frame_bgr, "blue_gold", vod_time_s=vod_time_s)
        r_txt, r_conf = self._read_text(frame_bgr, "red_gold", vod_time_s=vod_time_s)
        b_val = parse_gold_value(b_txt) if b_conf >= self.min_confidence else None
        r_val = parse_gold_value(r_txt) if r_conf >= self.min_confidence else None
        if b_val is not None and not (500 <= b_val <= 200000):
            b_val = None
        if r_val is not None and not (500 <= r_val <= 200000):
            r_val = None
        confs = [c for v, c in ((b_val, b_conf), (r_val, r_conf)) if v is not None]
        pair_conf = round(min(confs), 4) if confs else None
        return (b_val, r_val, pair_conf)

    def read_frame(self, frame_bgr: np.ndarray, decision: SceneDecision) -> HUDFrameReading:
        """Read all top-bar metrics for one frame, respecting SceneDecision validity."""
        abs_key = vod_time_to_frame_key(decision.vod_time_s)
        if not decision.is_valid:
            return HUDFrameReading(
                frame_idx=abs_key,
                vod_time_s=decision.vod_time_s,
                scene=decision.scene,
                is_valid=False,
                game_index=decision.game_index,
                pause_started_vod_s=decision.pause_started_vod_s,
            )

        vt = decision.vod_time_s
        b_kills, r_kills, kills_conf = self._read_pair_int(frame_bgr, "blue_kills", "red_kills", max_val=99, vod_time_s=vt)
        b_gold, r_gold, gold_conf = self._read_pair_gold(frame_bgr, vod_time_s=vt)
        b_turrets, r_turrets, turrets_conf = self._read_pair_int(frame_bgr, "blue_turret", "red_turret", max_val=9, vod_time_s=vt)
        b_turtles, r_turtles, turtles_conf = self._read_pair_int(frame_bgr, "blue_turtle", "red_turtle", max_val=10, vod_time_s=vt)
        b_lords, r_lords, lords_conf = self._read_pair_int(frame_bgr, "blue_lord", "red_lord", max_val=15, vod_time_s=vt)

        return HUDFrameReading(
            frame_idx=abs_key,
            vod_time_s=decision.vod_time_s,
            scene=decision.scene,
            is_valid=True,
            game_clock_s=decision.game_clock_s,
            clock_confidence=round(decision.clock_confidence, 4) if decision.game_clock_s is not None else None,
            blue_kills=b_kills,
            red_kills=r_kills,
            kills_confidence=kills_conf,
            blue_gold=b_gold,
            red_gold=r_gold,
            gold_confidence=gold_conf,
            blue_turrets=b_turrets,
            red_turrets=r_turrets,
            turrets_confidence=turrets_conf,
            blue_turtles=b_turtles,
            red_turtles=r_turtles,
            turtles_confidence=turtles_conf,
            blue_lords=b_lords,
            red_lords=r_lords,
            lords_confidence=lords_conf,
            game_index=decision.game_index,
            pause_started_vod_s=decision.pause_started_vod_s,
        )


def _pair_update_sql(b_col: str, r_col: str, c_col: str) -> str:
    """Replace `(b_col, r_col, c_col)` atomically ONLY when excluded is valid and higher-or-equal confidence."""
    cond = (
        f"excluded.is_valid = 1 AND (excluded.{b_col} IS NOT NULL OR excluded.{r_col} IS NOT NULL) "
        f"AND (vod_hud_frames.{c_col} IS NULL OR COALESCE(excluded.{c_col}, -1.0) >= COALESCE(vod_hud_frames.{c_col}, -1.0))"
    )
    return (
        f"{b_col} = CASE WHEN {cond} THEN excluded.{b_col} ELSE vod_hud_frames.{b_col} END,\n"
        f"                {r_col} = CASE WHEN {cond} THEN excluded.{r_col} ELSE vod_hud_frames.{r_col} END,\n"
        f"                {c_col} = CASE WHEN {cond} THEN excluded.{c_col} ELSE vod_hud_frames.{c_col} END"
    )


def save_hud_frames_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    frames: Sequence[HUDFrameReading],
    *,
    commit: bool = True,
) -> int:
    """Persist HUDFrameReading rows keyed on absolute VOD time; values + confidences replace atomically only on better reads."""
    clock_cond = (
        "excluded.is_valid = 1 AND excluded.game_clock_s IS NOT NULL "
        "AND (vod_hud_frames.clock_confidence IS NULL OR COALESCE(excluded.clock_confidence, -1.0) >= COALESCE(vod_hud_frames.clock_confidence, -1.0))"
    )
    upsert_sql = f"""
            INSERT INTO vod_hud_frames (
                match_id, frame_idx, vod_time_s, scene, is_valid,
                game_clock_s, clock_confidence,
                blue_kills, red_kills, kills_confidence,
                blue_gold, red_gold, gold_confidence,
                blue_turrets, red_turrets, turrets_confidence,
                blue_turtles, red_turtles, turtles_confidence,
                blue_lords, red_lords, lords_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, frame_idx) DO UPDATE SET
                vod_time_s = CASE WHEN excluded.is_valid = 1 OR vod_hud_frames.is_valid = 0 THEN excluded.vod_time_s ELSE vod_hud_frames.vod_time_s END,
                scene = CASE WHEN excluded.is_valid = 1 OR vod_hud_frames.is_valid = 0 THEN excluded.scene ELSE vod_hud_frames.scene END,
                is_valid = CASE WHEN vod_hud_frames.is_valid = 1 OR excluded.is_valid = 1 THEN 1 ELSE 0 END,
                game_clock_s = CASE WHEN {clock_cond} THEN excluded.game_clock_s ELSE vod_hud_frames.game_clock_s END,
                clock_confidence = CASE WHEN {clock_cond} THEN excluded.clock_confidence ELSE vod_hud_frames.clock_confidence END,
                {_pair_update_sql('blue_kills', 'red_kills', 'kills_confidence')},
                {_pair_update_sql('blue_gold', 'red_gold', 'gold_confidence')},
                {_pair_update_sql('blue_turrets', 'red_turrets', 'turrets_confidence')},
                {_pair_update_sql('blue_turtles', 'red_turtles', 'turtles_confidence')},
                {_pair_update_sql('blue_lords', 'red_lords', 'lords_confidence')}
            """
    for f in frames:
        row_key = vod_time_to_frame_key(f.vod_time_s)
        conn.execute(
            upsert_sql,
            (
                match_id,
                row_key,
                f.vod_time_s,
                f.scene,
                1 if f.is_valid else 0,
                f.game_clock_s,
                f.clock_confidence,
                f.blue_kills,
                f.red_kills,
                f.kills_confidence,
                f.blue_gold,
                f.red_gold,
                f.gold_confidence,
                f.blue_turrets,
                f.red_turrets,
                f.turrets_confidence,
                f.blue_turtles,
                f.red_turtles,
                f.turtles_confidence,
                f.blue_lords,
                f.red_lords,
                f.lords_confidence,
            ),
        )
    if commit:
        conn.commit()
    return len(frames)


def load_hud_frames_from_db(conn: sqlite3.Connection, match_id: str) -> List[HUDFrameReading]:
    """Load all stored `vod_hud_frames` for `match_id` ordered deterministically by `frame_idx`."""
    rows = conn.execute(
        """
        SELECT
            frame_idx, vod_time_s, scene, is_valid,
            game_clock_s, clock_confidence,
            blue_kills, red_kills, kills_confidence,
            blue_gold, red_gold, gold_confidence,
            blue_turrets, red_turrets, turrets_confidence,
            blue_turtles, red_turtles, turtles_confidence,
            blue_lords, red_lords, lords_confidence
        FROM vod_hud_frames
        WHERE match_id = ?
        ORDER BY frame_idx ASC
        """,
        (match_id,),
    ).fetchall()
    return [
        HUDFrameReading(
            frame_idx=int(r[0]),
            vod_time_s=float(r[1]),
            scene=str(r[2]),
            is_valid=bool(r[3]),
            game_clock_s=float(r[4]) if r[4] is not None else None,
            clock_confidence=float(r[5]) if r[5] is not None else None,
            blue_kills=int(r[6]) if r[6] is not None else None,
            red_kills=int(r[7]) if r[7] is not None else None,
            kills_confidence=float(r[8]) if r[8] is not None else None,
            blue_gold=int(r[9]) if r[9] is not None else None,
            red_gold=int(r[10]) if r[10] is not None else None,
            gold_confidence=float(r[11]) if r[11] is not None else None,
            blue_turrets=int(r[12]) if r[12] is not None else None,
            red_turrets=int(r[13]) if r[13] is not None else None,
            turrets_confidence=float(r[14]) if r[14] is not None else None,
            blue_turtles=int(r[15]) if r[15] is not None else None,
            red_turtles=int(r[16]) if r[16] is not None else None,
            turtles_confidence=float(r[17]) if r[17] is not None else None,
            blue_lords=int(r[18]) if r[18] is not None else None,
            red_lords=int(r[19]) if r[19] is not None else None,
            lords_confidence=float(r[20]) if r[20] is not None else None,
        )
        for r in rows
    ]
