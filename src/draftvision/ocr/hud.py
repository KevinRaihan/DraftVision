"""3-tier Apple Silicon HUD OCR reader producing ADR-0007 HUDFrameReading rows."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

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

    def as_dict(self) -> Dict:
        return asdict(self)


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


class HUDReader:
    """
    Profile-driven top-bar HUD OCR using Tier 1 fixed-font NCC with Tier 2 RapidOCR fallback.

    Enforces ADR-0007: non-live frames (`is_valid=False`) emit all-NULL telemetry, and
    any field below `min_confidence` or absent from the active broadcast profile stays `None`.
    """

    def __init__(
        self,
        profile: LayoutProfile,
        *,
        rapid_engine: Optional[RapidOCREngine] = None,
        digit_matcher: Optional[FixedFontDigitMatcher] = None,
        min_confidence: float = 0.55,
    ) -> None:
        self.profile = profile
        self.rapid = rapid_engine or RapidOCREngine()
        self.tier1 = digit_matcher if digit_matcher is not None else FixedFontDigitMatcher()
        self.min_confidence = min_confidence
        self.tier1_hits = 0
        self.tier2_hits = 0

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

    def _read_text(self, frame_bgr: np.ndarray, key: str) -> Tuple[Optional[str], float]:
        crop = self._crop(frame_bgr, key)
        if crop is None:
            return (None, 0.0)
        roi_tag = self._font_bank_key(key)

        if roi_tag is not None:
            t1_txt, t1_conf = self.tier1.read(roi_tag, crop)
            if t1_txt is not None and t1_conf >= self.min_confidence:
                self.tier1_hits += 1
                return (t1_txt, t1_conf)

        t2_txt, t2_conf = self.rapid.read_line(crop)
        self.tier2_hits += 1
        if roi_tag is not None and t2_txt and t2_conf >= 0.85:
            self.tier1.learn(roi_tag, crop, t2_txt)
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
    ) -> Tuple[Optional[int], Optional[int], Optional[float]]:
        b_txt, b_conf = self._read_text(frame_bgr, blue_key)
        r_txt, r_conf = self._read_text(frame_bgr, red_key)
        b_val = parse_counter_int(b_txt, max_val=max_val) if b_conf >= self.min_confidence else None
        r_val = parse_counter_int(r_txt, max_val=max_val) if r_conf >= self.min_confidence else None
        confs = [c for v, c in ((b_val, b_conf), (r_val, r_conf)) if v is not None]
        pair_conf = round(min(confs), 4) if confs else None
        return (b_val, r_val, pair_conf)

    def _read_pair_gold(self, frame_bgr: np.ndarray) -> Tuple[Optional[int], Optional[int], Optional[float]]:
        b_txt, b_conf = self._read_text(frame_bgr, "blue_gold")
        r_txt, r_conf = self._read_text(frame_bgr, "red_gold")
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
        if not decision.is_valid:
            return HUDFrameReading(
                frame_idx=decision.frame_idx,
                vod_time_s=decision.vod_time_s,
                scene=decision.scene,
                is_valid=False,
            )

        b_kills, r_kills, kills_conf = self._read_pair_int(frame_bgr, "blue_kills", "red_kills", max_val=99)
        b_gold, r_gold, gold_conf = self._read_pair_gold(frame_bgr)
        b_turrets, r_turrets, turrets_conf = self._read_pair_int(frame_bgr, "blue_turret", "red_turret", max_val=9)
        b_turtles, r_turtles, turtles_conf = self._read_pair_int(frame_bgr, "blue_turtle", "red_turtle", max_val=10)
        b_lords, r_lords, lords_conf = self._read_pair_int(frame_bgr, "blue_lord", "red_lord", max_val=15)

        return HUDFrameReading(
            frame_idx=decision.frame_idx,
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
        )


def save_hud_frames_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    frames: Sequence[HUDFrameReading],
) -> int:
    """Persist HUDFrameReading rows into `vod_hud_frames`."""
    for f in frames:
        conn.execute(
            """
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
                scene=excluded.scene,
                is_valid=excluded.is_valid,
                game_clock_s=excluded.game_clock_s,
                clock_confidence=excluded.clock_confidence,
                blue_kills=excluded.blue_kills,
                red_kills=excluded.red_kills,
                kills_confidence=excluded.kills_confidence,
                blue_gold=excluded.blue_gold,
                red_gold=excluded.red_gold,
                gold_confidence=excluded.gold_confidence,
                blue_turrets=excluded.blue_turrets,
                red_turrets=excluded.red_turrets,
                turrets_confidence=excluded.turrets_confidence,
                blue_turtles=excluded.blue_turtles,
                red_turtles=excluded.red_turtles,
                turtles_confidence=excluded.turtles_confidence,
                blue_lords=excluded.blue_lords,
                red_lords=excluded.red_lords,
                lords_confidence=excluded.lords_confidence
            """,
            (
                match_id,
                f.frame_idx,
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
    conn.commit()
    return len(frames)
