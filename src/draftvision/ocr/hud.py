"""3-tier Apple Silicon HUD OCR reader producing ADR-0007 HUDFrameReading rows."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.ocr.engines import (
    FixedFontDigitMatcher,
    RapidOCREngine,
    has_non_ascii_digit,
    is_ascii_digits,
    parse_game_clock,
    parse_gold_value,
    read_double_one,
    read_lone_bar,
    read_lone_digit,
    digits_before_colon,
    lone_ink,
    read_lone_seven,
    read_lone_zero,
)
from draftvision.profiles import LayoutProfile
from draftvision.scene import SceneDecision


_KILL_KEYS = ("blue_kills", "red_kills")
_OBJECTIVE_KEYS = ("blue_turret", "red_turret", "blue_turtle", "red_turtle", "blue_lord", "red_lord")

# A blue value, a red value and the confidence of the pair.
_Pair = Tuple[Optional[int], Optional[int], Optional[float]]
_CLIENT_BARS = ("client_bar", "client_bar_2026")
# A clock with one digit left of the colon. Some broadcasts print 1:25, so it can be right.
_ONE_MINUTE_RE = re.compile(r"^\s*[1Il]\s*:")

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
    if has_non_ascii_digit(cleaned):
        return None
    digits = re.sub(r"[^0-9]", "", cleaned)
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


def _plain_bar_is_on_screen(own: Sequence[Optional[int]], plain: Sequence[Optional[int]]) -> bool:
    """Whether the numbers read in the plain bar's boxes can be trusted over the ones in the broadcast's own (T-0344).

    One bar's boxes can cut a digit off the other's numbers, so a number may only be missing from the broadcast's own
    boxes or be cut short there, never the other way round.
    """
    return None not in plain and all(a is None or str(a) in str(b) for a, b in zip(own, plain, strict=True))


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
        self._bar = "top_bar"

    def _crop(self, frame_bgr: np.ndarray, key: str) -> Optional[np.ndarray]:
        top_bar = self.profile.groups.get(self._bar) or {}
        if key not in top_bar:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = top_bar[key].to_pixels(w, h)
        crop = frame_bgr[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def _font_bank_key(self, key: str) -> Optional[str]:
        """Name the digit memory of a counter. Each has its own (T-0322).

        The same digit looks different in the next counter when that one has another color or stands elsewhere in its
        box, so one memory for all of them turned right reads down.
        """
        if key not in _KILL_KEYS + _OBJECTIVE_KEYS:
            return None
        return f"{self.profile.name}:{key}" if self._bar == "top_bar" else f"{self.profile.name}:{self._bar}:{key}"

    @staticmethod
    def _is_light_bg(crop: np.ndarray) -> bool:
        border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
        return float(np.median(border)) > 180.0

    @staticmethod
    def _clean_light_counter_crop(crop: np.ndarray) -> np.ndarray:
        """Isolate the digit on bright light-background HUD bars (removes adjacent colored icons)."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        digit = lone_ink(crop)
        if digit is not None:
            # Digits printed in dark blue or teal would lose most of their ink to the color rule below (T-0322).
            ink_mask = cv2.dilate(digit.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        else:
            # Colored broadcast icons (teal turtle/lord/turret) have high saturation; black digits have low S and low V.
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            ink_mask = (hsv[:, :, 2] < 135) & (hsv[:, :, 1] < 95)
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
        if roi_tag is not None:
            zero, likeness = read_lone_zero(crop)
            if zero is not None:
                return (zero, likeness)
        is_light_counter = (
            key in _OBJECTIVE_KEYS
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
                known = t1_txt is not None and t1_conf >= self.min_confidence
                if known and not (t1_txt == "1" and read_lone_seven(crop)[0] is not None):
                    self.tier1_hits += 1
                    self._tier1_since_verify[key] = self._tier1_since_verify.get(key, 0) + 1
                    return (t1_txt, t1_conf)
            else:
                t1_before_reverify, _ = self.tier1.read(roi_tag, work_crop)

        if is_light_counter:
            t2_txt, t2_conf = self._read_padded_upscale(work_crop)
            cleaned_try = re.sub(r"\s+", "", t2_txt or "")
            if (not is_ascii_digits(cleaned_try) or t2_conf < self.min_confidence):
                raw_txt, raw_conf = self.rapid.read_line(crop)
                raw_clean = re.sub(r"\s+", "", raw_txt or "")
                if is_ascii_digits(raw_clean) and len(raw_clean) == 1 and raw_conf >= 0.85:
                    t2_txt, t2_conf = (raw_clean, raw_conf)
                    work_crop = crop
        else:
            t2_txt, t2_conf = self.rapid.read_line(work_crop)
        if roi_tag is not None and (
            t2_conf < self.min_confidence or not is_ascii_digits(re.sub(r"\s+", "", t2_txt or ""))
        ):
            unsure = t2_txt
            t2_txt, t2_conf = read_lone_digit(self.rapid.read_line, crop)
            if t2_txt is None:
                # Not held against the learned digits: they take two 1s whose feet touch for a single digit.
                ones, likeness = read_double_one(crop, unsure)
                if ones is not None:
                    self.tier2_hits += 1
                    self._tier1_since_verify[key] = 0
                    return (ones, likeness)
            if t2_txt is None:
                t2_txt, t2_conf = read_lone_bar(crop)
        self.tier2_hits += 1
        self._tier1_since_verify[key] = 0

        if roi_tag is None:
            return (t2_txt, t2_conf)

        cleaned = re.sub(r"\s+", "", t2_txt or "")
        # Cross-check small single-digit '1' reads against padded 3x upscale to catch clipped '7' -> '1' (T-0124).
        # Light counters already read via padded 3x upscale above; run the cross-check for raw dark-bar reads.
        disagreed = False
        seven, seven_conf = read_lone_seven(crop) if cleaned == "1" else (None, 0.0)
        if seven is not None:
            disagreed = True
            t2_txt, t2_conf, cleaned = seven, seven_conf, seven
        elif (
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
            elif is_ascii_digits(up_clean) and up_clean != cleaned and up_conf >= 0.65:
                return (None, 0.0)

        # If periodic Tier-2 recheck disagrees with a learned Tier-1 template, evict the wrong template (T-0124).
        if (
            needs_reverify
            and t1_before_reverify is not None
            and is_ascii_digits(cleaned)
            and t2_conf >= self.min_confidence
            and t1_before_reverify != cleaned
        ):
            self.tier1.evict(roi_tag, set(t1_before_reverify) | set(cleaned))
        elif is_ascii_digits(cleaned) and not self.tier1.verify(roi_tag, work_crop, cleaned):
            # A thin digit a pixel wider than the learned one no longer looks like it. It is kept when another view of
            # it reads the same and both reads are sure (T-0322).
            again, again_conf = self.rapid.read_line(crop) if is_light_counter else self._read_padded_upscale(crop)
            if min(t2_conf, again_conf) < 0.85 or re.sub(r"\s+", "", again or "") != cleaned:
                return (None, 0.0)
            disagreed = True

        if is_ascii_digits(cleaned) and t2_conf >= 0.85 and not disagreed:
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
        if parsed is not None and _ONE_MINUTE_RE.match(t2_txt or "") and self._is_minute_eleven(clock_crop, parsed):
            parsed += 600.0
        return (parsed, t2_conf if parsed is not None else 0.0)

    def _is_minute_eleven(self, clock_crop: np.ndarray, parsed: float) -> bool:
        """Whether a clock read as 1:25 is an 11:25 whose two bars were taken for a single 1 (T-0322)."""
        if digits_before_colon(clock_crop) == 2:
            return True
        # Slanted bars can touch. Stretched, they are read apart; a real 1:25 still reads the same.
        stretched = cv2.resize(clock_crop, None, fx=1.5, fy=1.0, interpolation=cv2.INTER_CUBIC)
        return parse_game_clock(self.rapid.read_line(stretched)[0]) == parsed + 600.0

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

    def _read_objectives(self, frame_bgr: np.ndarray, vod_time_s: float) -> Dict[str, _Pair]:
        return {
            name: self._read_pair_int(frame_bgr, f"blue_{name}", f"red_{name}", max_val=most, vod_time_s=vod_time_s)
            for name, most in (("turret", 9), ("turtle", 10), ("lord", 15))
        }

    def _all_read(self, objectives: Dict[str, _Pair], bar: str = "top_bar") -> bool:
        """Whether every tower, turtle and lord count that a bar prints was read."""
        printed = [name for name in objectives if f"blue_{name}" in (self.profile.groups.get(bar) or {})]
        return bool(printed) and all(None not in objectives[name][:2] for name in printed)

    def _read_kills_and_gold(self, frame_bgr: np.ndarray, vod_time_s: float) -> Tuple[_Pair, _Pair]:
        return (
            self._read_pair_int(frame_bgr, "blue_kills", "red_kills", max_val=99, vod_time_s=vod_time_s),
            self._read_pair_gold(frame_bgr, vod_time_s=vod_time_s),
        )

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
        self._bar = "top_bar"
        kills, gold = self._read_kills_and_gold(frame_bgr, vt)
        own = (*kills[:2], *gold[:2])
        if None in own:
            # T-0344: many broadcasts show the client's plain bar for a part of the game.
            for bar in _CLIENT_BARS:
                if bar not in self.profile.groups:
                    continue
                self._bar = bar
                plain_kills, plain_gold = self._read_kills_and_gold(frame_bgr, vt)
                if _plain_bar_is_on_screen(own, (*plain_kills[:2], *plain_gold[:2])):
                    kills, gold = plain_kills, plain_gold
                    break
                self._bar = "top_bar"
        b_kills, r_kills, kills_conf = kills
        b_gold, r_gold, gold_conf = gold
        objectives = self._read_objectives(frame_bgr, vt)
        if self._bar != "top_bar":
            # The plain bar's boxes also fit the kills and gold of a few broadcasts, but not their other counters.
            plain_bar, self._bar = self._bar, "top_bar"
            on_own_bar = self._read_objectives(frame_bgr, vt)
            if self._all_read(on_own_bar):
                objectives = on_own_bar
            elif not self._all_read(objectives, plain_bar):
                objectives = {key: (None, None, None) for key in objectives}
        b_turrets, r_turrets, turrets_conf = objectives["turret"]
        b_turtles, r_turtles, turtles_conf = objectives["turtle"]
        b_lords, r_lords, lords_conf = objectives["lord"]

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


_HUD_COUNTER_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("blue_kills", "red_kills", "kills_confidence"),
    ("blue_gold", "red_gold", "gold_confidence"),
    ("blue_turrets", "red_turrets", "turrets_confidence"),
    ("blue_turtles", "red_turtles", "turtles_confidence"),
    ("blue_lords", "red_lords", "lords_confidence"),
)


def _raw_counters_dict(f: HUDFrameReading) -> Optional[Dict[str, Optional[float]]]:
    if not f.is_valid:
        return None
    out: Dict[str, Optional[float]] = {}
    for b_col, r_col, c_col in _HUD_COUNTER_PAIRS:
        out[b_col] = getattr(f, b_col)
        out[r_col] = getattr(f, r_col)
        out[c_col] = getattr(f, c_col)
    return out


def _merge_pair(
    existing_raw: Dict[str, Optional[float]],
    new_f: HUDFrameReading,
    b_col: str,
    r_col: str,
    c_col: str,
) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    old_b = existing_raw.get(b_col)
    old_r = existing_raw.get(r_col)
    old_c = existing_raw.get(c_col)
    new_b = getattr(new_f, b_col)
    new_r = getattr(new_f, r_col)
    new_c = getattr(new_f, c_col)
    if (
        new_f.is_valid
        and (new_b is not None or new_r is not None)
        and (old_c is None or (new_c if new_c is not None else -1.0) >= float(old_c))
    ):
        return (new_b, new_r, new_c)
    return (
        int(old_b) if old_b is not None else None,
        int(old_r) if old_r is not None else None,
        float(old_c) if old_c is not None else None,
    )


def save_hud_frames_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    frames: Sequence[HUDFrameReading],
    *,
    commit: bool = True,
) -> int:
    """Persist HUDFrameReading rows keyed on absolute VOD time with atomic confidence-gated merging and raw backup."""
    existing_rows: Dict[int, Sequence[Any]] = {}
    if frames:
        keys = [vod_time_to_frame_key(f.vod_time_s) for f in frames]
        min_k, max_k = min(keys), max(keys)
        for row in conn.execute(
            """
            SELECT
                frame_idx, vod_time_s, scene, is_valid,
                game_clock_s, clock_confidence,
                blue_kills, red_kills, kills_confidence,
                blue_gold, red_gold, gold_confidence,
                blue_turrets, red_turrets, turrets_confidence,
                blue_turtles, red_turtles, turtles_confidence,
                blue_lords, red_lords, lords_confidence,
                game_index, raw_counters_json
            FROM vod_hud_frames
            WHERE match_id = ? AND frame_idx BETWEEN ? AND ?
            """,
            (match_id, min_k, max_k),
        ):
            existing_rows[int(row[0])] = row

    upsert_sql = """
        INSERT INTO vod_hud_frames (
            match_id, frame_idx, vod_time_s, scene, is_valid,
            game_clock_s, clock_confidence,
            blue_kills, red_kills, kills_confidence,
            blue_gold, red_gold, gold_confidence,
            blue_turrets, red_turrets, turrets_confidence,
            blue_turtles, red_turtles, turtles_confidence,
            blue_lords, red_lords, lords_confidence,
            game_index, raw_counters_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id, frame_idx) DO UPDATE SET
            vod_time_s = excluded.vod_time_s,
            scene = excluded.scene,
            is_valid = excluded.is_valid,
            game_clock_s = excluded.game_clock_s,
            clock_confidence = excluded.clock_confidence,
            blue_kills = excluded.blue_kills,
            red_kills = excluded.red_kills,
            kills_confidence = excluded.kills_confidence,
            blue_gold = excluded.blue_gold,
            red_gold = excluded.red_gold,
            gold_confidence = excluded.gold_confidence,
            blue_turrets = excluded.blue_turrets,
            red_turrets = excluded.red_turrets,
            turrets_confidence = excluded.turrets_confidence,
            blue_turtles = excluded.blue_turtles,
            red_turtles = excluded.red_turtles,
            turtles_confidence = excluded.turtles_confidence,
            blue_lords = excluded.blue_lords,
            red_lords = excluded.red_lords,
            lords_confidence = excluded.lords_confidence,
            game_index = excluded.game_index,
            raw_counters_json = excluded.raw_counters_json
    """

    for f in frames:
        row_key = vod_time_to_frame_key(f.vod_time_s)
        prev = existing_rows.get(row_key)
        vals: Tuple[Any, ...]
        if prev is None:
            raw_obj = _raw_counters_dict(f)
            raw_json = json.dumps(raw_obj) if raw_obj is not None else None
            vals = (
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
                int(f.game_index),
                raw_json,
            )
        else:
            prev_valid = bool(prev[3])
            merged_valid = prev_valid or f.is_valid
            merged_vod = f.vod_time_s if (f.is_valid or not prev_valid) else float(prev[1])
            merged_scene = f.scene if (f.is_valid or not prev_valid) else str(prev[2])
            merged_gidx = int(f.game_index) if (f.is_valid or not prev_valid) else int(prev[21])

            old_clk = float(prev[4]) if prev[4] is not None else None
            old_clk_c = float(prev[5]) if prev[5] is not None else None
            merged_clk: Optional[float]
            merged_clk_c: Optional[float]
            if (
                f.is_valid
                and f.game_clock_s is not None
                and (old_clk_c is None or (f.clock_confidence if f.clock_confidence is not None else -1.0) >= old_clk_c)
            ):
                merged_clk = f.game_clock_s
                merged_clk_c = f.clock_confidence
            else:
                merged_clk = old_clk
                merged_clk_c = old_clk_c

            if prev[22]:
                prev_raw = json.loads(prev[22])
            else:
                prev_raw = {
                    "blue_kills": prev[6],
                    "red_kills": prev[7],
                    "kills_confidence": prev[8],
                    "blue_gold": prev[9],
                    "red_gold": prev[10],
                    "gold_confidence": prev[11],
                    "blue_turrets": prev[12],
                    "red_turrets": prev[13],
                    "turrets_confidence": prev[14],
                    "blue_turtles": prev[15],
                    "red_turtles": prev[16],
                    "turtles_confidence": prev[17],
                    "blue_lords": prev[18],
                    "red_lords": prev[19],
                    "lords_confidence": prev[20],
                }

            merged_raw: Dict[str, Optional[float]] = {}
            for b_col, r_col, c_col in _HUD_COUNTER_PAIRS:
                mb, mr, mc = _merge_pair(prev_raw, f, b_col, r_col, c_col)
                merged_raw[b_col] = mb
                merged_raw[r_col] = mr
                merged_raw[c_col] = mc

            raw_json = json.dumps(merged_raw) if merged_valid else None
            vals = (
                match_id,
                row_key,
                merged_vod,
                merged_scene,
                1 if merged_valid else 0,
                merged_clk if merged_valid else None,
                merged_clk_c if merged_valid else None,
                merged_raw["blue_kills"] if merged_valid else None,
                merged_raw["red_kills"] if merged_valid else None,
                merged_raw["kills_confidence"] if merged_valid else None,
                merged_raw["blue_gold"] if merged_valid else None,
                merged_raw["red_gold"] if merged_valid else None,
                merged_raw["gold_confidence"] if merged_valid else None,
                merged_raw["blue_turrets"] if merged_valid else None,
                merged_raw["red_turrets"] if merged_valid else None,
                merged_raw["turrets_confidence"] if merged_valid else None,
                merged_raw["blue_turtles"] if merged_valid else None,
                merged_raw["red_turtles"] if merged_valid else None,
                merged_raw["turtles_confidence"] if merged_valid else None,
                merged_raw["blue_lords"] if merged_valid else None,
                merged_raw["red_lords"] if merged_valid else None,
                merged_raw["lords_confidence"] if merged_valid else None,
                merged_gidx,
                raw_json,
            )

        conn.execute(upsert_sql, vals)
        # Keep in-memory cache fresh if the same call contains duplicate vod_time_s entries.
        existing_rows[row_key] = (
            row_key,
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            vals[6],
            vals[7],
            vals[8],
            vals[9],
            vals[10],
            vals[11],
            vals[12],
            vals[13],
            vals[14],
            vals[15],
            vals[16],
            vals[17],
            vals[18],
            vals[19],
            vals[20],
            vals[21],
            vals[22],
            vals[23],
        )

    if commit:
        conn.commit()
    return len(frames)


def update_smoothed_hud_frames_in_db(
    conn: sqlite3.Connection,
    match_id: str,
    frames: Sequence[HUDFrameReading],
    *,
    commit: bool = False,
) -> int:
    """Write smoothed HUD counter columns and resolved game_index back to `vod_hud_frames` (preserving `raw_counters_json`)."""
    sql = """
        UPDATE vod_hud_frames
        SET
            blue_kills = ?, red_kills = ?, kills_confidence = ?,
            blue_gold = ?, red_gold = ?, gold_confidence = ?,
            blue_turrets = ?, red_turrets = ?, turrets_confidence = ?,
            blue_turtles = ?, red_turtles = ?, turtles_confidence = ?,
            blue_lords = ?, red_lords = ?, lords_confidence = ?,
            game_index = ?
        WHERE match_id = ? AND frame_idx = ?
    """
    updated = 0
    for f in frames:
        row_key = f.frame_idx if f.frame_idx == vod_time_to_frame_key(f.vod_time_s) else vod_time_to_frame_key(f.vod_time_s)
        cur = conn.execute(
            sql,
            (
                f.blue_kills if f.is_valid else None,
                f.red_kills if f.is_valid else None,
                f.kills_confidence if f.is_valid else None,
                f.blue_gold if f.is_valid else None,
                f.red_gold if f.is_valid else None,
                f.gold_confidence if f.is_valid else None,
                f.blue_turrets if f.is_valid else None,
                f.red_turrets if f.is_valid else None,
                f.turrets_confidence if f.is_valid else None,
                f.blue_turtles if f.is_valid else None,
                f.red_turtles if f.is_valid else None,
                f.turtles_confidence if f.is_valid else None,
                f.blue_lords if f.is_valid else None,
                f.red_lords if f.is_valid else None,
                f.lords_confidence if f.is_valid else None,
                int(f.game_index),
                match_id,
                row_key,
            ),
        )
        updated += cur.rowcount
    if commit:
        conn.commit()
    return updated


def load_hud_frames_from_db(
    conn: sqlite3.Connection,
    match_id: str,
    *,
    use_raw: bool = False,
) -> List[HUDFrameReading]:
    """Load all stored `vod_hud_frames` for `match_id` ordered deterministically by `frame_idx`.

    When `use_raw=True`, restores the unsmoothed counter readings from `raw_counters_json`
    so `rebuild_derived_events` can re-smooth across overlapping windows without double-smoothing.
    """
    rows = conn.execute(
        """
        SELECT
            frame_idx, vod_time_s, scene, is_valid,
            game_clock_s, clock_confidence,
            blue_kills, red_kills, kills_confidence,
            blue_gold, red_gold, gold_confidence,
            blue_turrets, red_turrets, turrets_confidence,
            blue_turtles, red_turtles, turtles_confidence,
            blue_lords, red_lords, lords_confidence,
            game_index, raw_counters_json
        FROM vod_hud_frames
        WHERE match_id = ?
        ORDER BY frame_idx ASC
        """,
        (match_id,),
    ).fetchall()
    out: List[HUDFrameReading] = []
    for r in rows:
        is_valid = bool(r[3])
        raw = json.loads(r[22]) if (use_raw and is_valid and r[22]) else None

        def _ci(
            idx: int,
            key: str,
            raw_map: Optional[Dict[str, Any]] = raw,
            row_val: Sequence[Any] = r,
        ) -> Optional[int]:
            v = raw_map.get(key) if raw_map is not None else row_val[idx]
            return int(v) if v is not None else None

        def _cf(
            idx: int,
            key: str,
            raw_map: Optional[Dict[str, Any]] = raw,
            row_val: Sequence[Any] = r,
        ) -> Optional[float]:
            v = raw_map.get(key) if raw_map is not None else row_val[idx]
            return float(v) if v is not None else None

        out.append(
            HUDFrameReading(
                frame_idx=int(r[0]),
                vod_time_s=float(r[1]),
                scene=str(r[2]),
                is_valid=is_valid,
                game_clock_s=float(r[4]) if r[4] is not None else None,
                clock_confidence=float(r[5]) if r[5] is not None else None,
                blue_kills=_ci(6, "blue_kills"),
                red_kills=_ci(7, "red_kills"),
                kills_confidence=_cf(8, "kills_confidence"),
                blue_gold=_ci(9, "blue_gold"),
                red_gold=_ci(10, "red_gold"),
                gold_confidence=_cf(11, "gold_confidence"),
                blue_turrets=_ci(12, "blue_turrets"),
                red_turrets=_ci(13, "red_turrets"),
                turrets_confidence=_cf(14, "turrets_confidence"),
                blue_turtles=_ci(15, "blue_turtles"),
                red_turtles=_ci(16, "red_turtles"),
                turtles_confidence=_cf(17, "turtles_confidence"),
                blue_lords=_ci(18, "blue_lords"),
                red_lords=_ci(19, "red_lords"),
                lords_confidence=_cf(20, "lords_confidence"),
                game_index=int(r[21]) if r[21] is not None else 0,
            )
        )
    return out
