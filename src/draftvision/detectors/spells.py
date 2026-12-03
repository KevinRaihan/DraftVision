"""Battle spell and ultimate cooldown tracker with ADR-0007 cast-time recovery."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.catalog.spells import (
    BATTLE_SPELLS,
    SPELLS_BY_NAME,
    back_project_cast_window,
)
from draftvision.profiles import LayoutProfile, ROI

GAMEPLAY_SCENES = frozenset({"IN_GAME", "SCOREBOARD"})

DEFAULT_STRIP_ROIS: Dict[str, ROI] = {
    "blue_ult_pips": ROI(0.0044, 0.3432, 0.0063, 0.3422),
    "red_ult_pips": ROI(0.9896, 0.3432, 0.0063, 0.3422),
    "blue_spell_icons": ROI(0.0417, 0.3664, 0.0198, 0.3663),
    "red_spell_icons": ROI(0.9385, 0.3664, 0.0198, 0.3663),
}

_ICON_SIZE = 38
_YY, _XX = np.ogrid[:_ICON_SIZE, :_ICON_SIZE]
_CIRCLE_MASK = ((_XX - 18.5) ** 2 + (_YY - 18.5) ** 2) <= (13.5**2)
_RING_MASK = _CIRCLE_MASK & ~((np.abs(_YY - 18.5) <= 6) & (np.abs(_XX - 18.5) <= 10))

_DY_GRID, _DX_GRID = np.mgrid[:_ICON_SIZE, :_ICON_SIZE]
_DY_GRID = _DY_GRID - 18.5
_DX_GRID = _DX_GRID - 18.5
_RR_GRID = np.sqrt(_DX_GRID * _DX_GRID + _DY_GRID * _DY_GRID)
_CCW_ANGLE = np.mod(np.arctan2(-_DX_GRID, -_DY_GRID), 2.0 * np.pi)
_POLAR_RING = (_RR_GRID >= 8.0) & (_RR_GRID <= 14.0)
_POLAR_WEDGES: Tuple[np.ndarray, ...] = tuple(
    _POLAR_RING
    & (_CCW_ANGLE >= k * (2.0 * np.pi / 24.0))
    & (_CCW_ANGLE < (k + 1) * (2.0 * np.pi / 24.0))
    for k in range(24)
)

_DIGIT_CONFUSION_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})


@dataclass(frozen=True)
class SpellMatch:
    spell_name: Optional[str]
    variant: Optional[str]
    confidence: float
    margin: float


@dataclass(frozen=True)
class SpellSlotReading:
    side: str
    slot: int
    spell_name: Optional[str]
    spell_variant: Optional[str]
    spell_confidence: float
    is_on_cooldown: Optional[bool]
    step_ratio: float
    v_mean: float
    remaining_cd_s: Optional[int]
    ocr_confidence: float
    ult_ready: Optional[bool]
    ult_green_ratio: float
    radial_remaining_frac: Optional[float] = None
    occluded: bool = False


@dataclass(frozen=True)
class SpellEvent:
    side: str
    slot: Optional[int]
    hero: Optional[str]
    spell_name: Optional[str]
    event_type: str
    vod_time_s: float
    game_clock_s: Optional[float]
    t_cast_s: Optional[float]
    t_cast_min_s: Optional[float]
    t_cast_max_s: Optional[float]
    observed_cd_s: Optional[float]
    estimated_ready_s: Optional[float]
    cooldown_source: Optional[str]
    confidence: float
    dedup_key: Optional[str] = None
    hud_slot: Optional[int] = None
    game_index: int = 0

    def resolved_dedup_key(self) -> str:
        if self.dedup_key and self.dedup_key.strip():
            return self.dedup_key.strip()
        prefix = "" if self.game_index <= 0 else f"g{self.game_index}:"
        tag = (self.spell_name or "ult").lower()
        # T-0133: Always key on physical HUD row (`h{hud_slot}`) so pre-draft & post-draft reruns converge!
        eff_hud = self.hud_slot if self.hud_slot is not None else self.slot
        slot_key = f"h{eff_hud}" if eff_hud is not None else "h?"
        # Key SPELL_USED on quantized estimated_ready_s when known so cutaways & overlapping reruns converge (T-0116).
        if self.event_type == "SPELL_USED" and self.estimated_ready_s is not None:
            ready_bucket = int(round(self.estimated_ready_s / 8.0) * 8)
            return f"{prefix}spell_used:{self.side}:{slot_key}:{tag}:r{ready_bucket}"
        anchor_t = int(round(self.game_clock_s if self.game_clock_s is not None else self.vod_time_s))
        return f"{prefix}{self.event_type.lower()}:{self.side}:{slot_key}:{tag}:{anchor_t}"

    def as_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["dedup_key"] = self.resolved_dedup_key()
        return d


def extract_slot_boxes(
    strip_roi: ROI,
    frame_w: int,
    frame_h: int,
    n_slots: int = 5,
) -> List[Tuple[int, int, int, int]]:
    """Slice a vertical strip ROI into `n_slots` evenly spaced square pixel boxes."""
    if n_slots < 1:
        raise ValueError(f"n_slots must be >= 1, got {n_slots}")
    x1, y1, x2, y2 = strip_roi.to_pixels(frame_w, frame_h)
    box = max(4, x2 - x1)
    half = box / 2.0
    if n_slots == 1:
        cy = 0.5 * (y1 + y2)
        top = max(0, min(frame_h - box, round(cy - half)))
        return [(x1, top, min(frame_w, x1 + box), min(frame_h, top + box))]

    first_cy = y1 + half
    last_cy = y2 - half
    stride = (last_cy - first_cy) / float(n_slots - 1)
    boxes: List[Tuple[int, int, int, int]] = []
    for slot in range(n_slots):
        cy = first_cy + slot * stride
        top = max(0, min(frame_h - box, round(cy - half)))
        boxes.append((x1, top, min(frame_w, x1 + box), min(frame_h, top + box)))
    return boxes


def get_player_strip_boxes(
    profile: LayoutProfile,
    frame_w: int,
    frame_h: int,
) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Return 5 ult-pip boxes and 5 battle-spell boxes per side from `profile`."""
    hud_cards = profile.groups.get("hud_cards") or {}
    out: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for key, fallback in DEFAULT_STRIP_ROIS.items():
        roi = hud_cards.get(key, fallback)
        out[key] = extract_slot_boxes(roi, frame_w, frame_h, n_slots=5)
    return out


def detect_ult_ready(
    pip_bgr: np.ndarray,
    *,
    green_threshold: float = 0.25,
) -> Tuple[bool, float]:
    """Return `(is_ready, green_ratio)` for a 12x12 ultimate-ready indicator pip."""
    if pip_bgr is None or pip_bgr.size == 0:
        return (False, 0.0)
    hsv = cv2.cvtColor(pip_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    green = (h >= 40) & (h <= 80) & (s >= 120) & (v >= 130)
    ratio = float(green.mean())
    return (ratio >= green_threshold, round(ratio, 4))


def _normalize_icon(crop_bgr: np.ndarray) -> np.ndarray:
    if crop_bgr.shape[0] == _ICON_SIZE and crop_bgr.shape[1] == _ICON_SIZE:
        return crop_bgr
    interp = cv2.INTER_AREA if crop_bgr.shape[0] > _ICON_SIZE else cv2.INTER_CUBIC
    return cv2.resize(crop_bgr, (_ICON_SIZE, _ICON_SIZE), interpolation=interp)


def measure_spell_cooldown_signals(
    crop_bgr: np.ndarray,
    *,
    ready_v_baseline: Optional[float] = None,
    step_threshold: float = 1.35,
    dim_ratio_threshold: float = 0.68,
) -> Tuple[bool, float, float]:
    """Classify a battle spell icon as on-cooldown vs ready using its radial sweep seam.

    MLBB draws a dark remaining sector ending clockwise at 12 o'clock, producing a sharp
    dark-to-bright brightness jump across `x = center` in the upper half of the circle.
    A brightness-drop fallback relative to `ready_v_baseline` covers the first ~1s after cast.
    """
    icon = _normalize_icon(crop_bgr)
    gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
    v_mean = float(hsv[:, :, 2][_CIRCLE_MASK].mean())

    ratios = [
        float(gray[3:12, cx + 1].mean() / max(float(gray[3:12, cx - 1].mean()), 1.0))
        for cx in (18, 19)
    ]
    step_ratio = max(ratios)

    on_cd = step_ratio >= step_threshold
    if not on_cd and ready_v_baseline is not None and ready_v_baseline >= 50.0:
        if v_mean <= ready_v_baseline * dim_ratio_threshold:
            on_cd = True
    return (on_cd, round(step_ratio, 4), round(v_mean, 2))


def parse_countdown_text(text: Optional[str], *, max_cd_s: int = 120) -> Optional[int]:
    """Parse a clean positive integer countdown in `[1, max_cd_s]` from OCR text."""
    if not text:
        return None
    cleaned = text.strip().translate(_DIGIT_CONFUSION_MAP)
    cleaned = re.sub(r"[\s.,'\"`\-_]+", "", cleaned)
    if not cleaned or not cleaned.isdigit():
        return None
    if len(cleaned) > 3:
        return None
    value = int(cleaned)
    if value < 1 or value > max_cd_s:
        return None
    return value


def read_countdown_seconds(
    crop_bgr: np.ndarray,
    read_line_fn: Callable[[np.ndarray], Tuple[Optional[str], float]],
    *,
    max_cd_s: int = 120,
    min_confidence: float = 0.35,
) -> Tuple[Optional[int], float]:
    """Read centered white countdown digits from an on-cooldown battle spell icon."""
    icon = _normalize_icon(crop_bgr)
    center = icon[10:28, 5:33]
    up = cv2.resize(center, (168, 108), interpolation=cv2.INTER_LANCZOS4)
    padded = cv2.copyMakeBorder(up, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    text, conf = read_line_fn(padded)
    parsed = parse_countdown_text(text, max_cd_s=max_cd_s)
    if parsed is not None and conf >= min_confidence:
        return (parsed, round(float(conf), 4))

    up3 = cv2.resize(center, (112, 72), interpolation=cv2.INTER_CUBIC)
    padded3 = cv2.copyMakeBorder(up3, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    text3, conf3 = read_line_fn(padded3)
    parsed3 = parse_countdown_text(text3, max_cd_s=max_cd_s)
    if parsed3 is not None and conf3 >= min_confidence:
        return (parsed3, round(float(conf3), 4))
    return (None, 0.0)


@dataclass(frozen=True)
class _PreparedSpellTemplate:
    spell_name: str
    variant: Optional[str]
    rgb_circle: np.ndarray
    gray_circle: np.ndarray
    rgb_ring: np.ndarray
    gray_ring: np.ndarray


def _unit_zero_mean(vec: np.ndarray) -> np.ndarray:
    centered = vec.astype(np.float32) - float(vec.mean())
    norm = float(np.linalg.norm(centered))
    return centered / norm if norm > 1e-6 else np.zeros_like(centered)


class SpellTemplateMatcher:
    """Identifies all 12 canonical MLBB battle spells (plus Ice/Flame/Bloody Retribution)."""

    def __init__(
        self,
        spells_dir: Path | str,
        *,
        min_score: float = 0.42,
        min_margin: float = 0.03,
    ) -> None:
        self.spells_dir = Path(spells_dir)
        self.min_score = min_score
        self.min_margin = min_margin
        self._templates: List[_PreparedSpellTemplate] = []
        self._base_gray: Dict[str, np.ndarray] = {}
        self._load_templates()

    def _prepare(self, spell_name: str, variant: Optional[str], img_bgr: np.ndarray) -> _PreparedSpellTemplate:
        icon = _normalize_icon(img_bgr)
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        return _PreparedSpellTemplate(
            spell_name=spell_name,
            variant=variant,
            rgb_circle=_unit_zero_mean(icon[_CIRCLE_MASK].ravel()),
            gray_circle=_unit_zero_mean(gray[_CIRCLE_MASK].ravel()),
            rgb_ring=_unit_zero_mean(icon[_RING_MASK].ravel()),
            gray_ring=_unit_zero_mean(gray[_RING_MASK].ravel()),
        )

    def _load_templates(self) -> None:
        for spec in BATTLE_SPELLS:
            path = self.spells_dir / f"{spec.skill_id}.png"
            if not path.exists():
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            icon = _normalize_icon(img)
            self._base_gray[spec.name] = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)
            self._templates.append(self._prepare(spec.name, None, icon))
            if spec.name == "Retribution":
                hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
                for variant_name, target_h in (("Ice", 105), ("Flame", 175), ("Bloody", 148)):
                    shifted = hsv.copy()
                    shifted[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) - 18 + target_h) % 180).astype(np.uint8)
                    tinted = cv2.cvtColor(shifted, cv2.COLOR_HSV2BGR)
                    self._templates.append(self._prepare("Retribution", variant_name, tinted))

    @property
    def template_count(self) -> int:
        return len(self._templates)

    def match(self, crop_bgr: np.ndarray, *, on_cooldown: bool = False) -> SpellMatch:
        if not self._templates or crop_bgr is None or crop_bgr.size == 0:
            return SpellMatch(None, None, 0.0, 0.0)
        icon = _normalize_icon(crop_bgr)
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        mask = _RING_MASK if on_cooldown else _CIRCLE_MASK
        q_rgb = _unit_zero_mean(icon[mask].ravel())
        q_gray = _unit_zero_mean(gray[mask].ravel())

        best_per_spell: Dict[str, Tuple[float, Optional[str]]] = {}
        for tmpl in self._templates:
            t_rgb = tmpl.rgb_ring if on_cooldown else tmpl.rgb_circle
            t_gray = tmpl.gray_ring if on_cooldown else tmpl.gray_circle
            score = 0.70 * float(np.dot(q_rgb, t_rgb)) + 0.30 * float(np.dot(q_gray, t_gray))
            prev = best_per_spell.get(tmpl.spell_name)
            if prev is None or score > prev[0]:
                best_per_spell[tmpl.spell_name] = (score, tmpl.variant)

        ranked = sorted(best_per_spell.items(), key=lambda kv: kv[1][0], reverse=True)
        top_name, (top_score, top_var) = ranked[0]
        second_score = ranked[1][1][0] if len(ranked) > 1 else 0.0
        margin = top_score - second_score
        if top_score < self.min_score or margin < self.min_margin:
            return SpellMatch(None, None, round(max(0.0, top_score), 4), round(max(0.0, margin), 4))
        return SpellMatch(
            spell_name=top_name,
            variant=top_var,
            confidence=round(min(1.0, max(0.0, top_score)), 4),
            margin=round(max(0.0, margin), 4),
        )

    def estimate_remaining_fraction(
        self,
        crop_bgr: np.ndarray,
        spell_name: str,
    ) -> Optional[float]:
        """Estimate remaining cooldown fraction `[0.0, 1.0]` from the polar radial sweep."""
        tmpl_gray = self._base_gray.get(spell_name)
        if tmpl_gray is None or crop_bgr is None or crop_bgr.size == 0:
            return None
        icon = _normalize_icon(crop_bgr)
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)

        ratios = np.full(24, np.nan, dtype=np.float32)
        for k, wedge in enumerate(_POLAR_WEDGES):
            mask = wedge & (tmpl_gray >= 25.0)
            if int(mask.sum()) >= 3:
                ratios[k] = float(np.median(gray[mask] / tmpl_gray[mask]))

        valid = ratios[~np.isnan(ratios)]
        if len(valid) < 8:
            return None
        bright_ref = float(np.percentile(valid, 85))
        if bright_ref < 0.2:
            return None
        norm = ratios / bright_ref

        best_k = 0
        best_sse = float("inf")
        for k in range(1, 24):
            left = norm[:k]
            left = left[~np.isnan(left)]
            right = norm[k:]
            right = right[~np.isnan(right)]
            if len(left) == 0 or len(right) == 0:
                continue
            if float(right.mean()) - float(left.mean()) < 0.18:
                continue
            sse = float(((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum())
            if sse < best_sse:
                best_sse = sse
                best_k = k
        return round(best_k / 24.0, 4)


def is_countdown_consistent_with_radial(
    remaining_cd_s: int,
    spell_name: str,
    radial_frac: Optional[float],
    *,
    tolerance: float = 0.16,
) -> bool:
    """Cross-check OCR countdown against physical radial sweep angle (ADR-0007)."""
    if radial_frac is None or spell_name not in SPELLS_BY_NAME:
        return True
    spec = SPELLS_BY_NAME[spell_name]
    min_eff_cd = spec.base_cd_s * 0.80
    if spec.kill_cd_reduction > 0.0:
        min_eff_cd *= 1.0 - spec.kill_cd_reduction
    if spec.cancel_refund_s > 0.0:
        min_eff_cd = max(10.0, min_eff_cd - spec.cancel_refund_s)
    frac_low = remaining_cd_s / spec.base_cd_s
    frac_high = min(1.0, remaining_cd_s / max(min_eff_cd, 1.0))
    return (frac_low - tolerance) <= radial_frac <= (frac_high + tolerance)


def _verify_countdown_slope(
    samples: Sequence[Tuple[float, int]],
    *,
    min_points: int = 3,
    min_span_s: float = 1.0,
    slope_min: float = -1.35,
    slope_max: float = -0.65,
) -> Tuple[bool, float]:
    """Verify `dr/dt ~ -1.0 s/s` over at least `min_points` observations."""
    if len(samples) < min_points:
        return (False, 0.0)
    ts = np.array([p[0] for p in samples], dtype=np.float64)
    rs = np.array([p[1] for p in samples], dtype=np.float64)
    span = float(ts[-1] - ts[0])
    if span < min_span_s:
        return (False, 0.0)
    # Reject upward jumps > 1s (integer floor quantization can hold steady, never climb sharply).
    diffs = np.diff(rs)
    if np.any(diffs > 1.0):
        return (False, 0.0)
    t_centered = ts - ts.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom <= 1e-6:
        return (False, 0.0)
    slope = float(np.dot(t_centered, rs - rs.mean()) / denom)
    return (slope_min <= slope <= slope_max, round(slope, 4))


class PlayerSpellTracker:
    """State machine tracking one player's battle spell and ultimate pip across frames."""

    def __init__(
        self,
        side: str,
        slot: int,
        *,
        hero: Optional[str] = None,
        spell_name: Optional[str] = None,
        has_pyt: Optional[bool] = None,
        kills_and_assists: Optional[int] = None,
        pyt_mode: str = "unknown",
        killed_target: Optional[bool] = None,
        channel_canceled: Optional[bool] = None,
        cast_debounce_frames: int = 2,
        ready_debounce_frames: int = 2,
        ult_debounce_frames: int = 2,
        mid_cd_min_samples: int = 3,
    ) -> None:
        if spell_name is not None and spell_name not in SPELLS_BY_NAME:
            raise ValueError(f"Unknown canonical battle spell: {spell_name!r}")
        self.side = side
        self.slot = slot
        self.canonical_slot: Optional[int] = slot
        self.hero = hero
        self.spell_name: Optional[str] = spell_name
        self.has_pyt = has_pyt
        self.kills_and_assists = kills_and_assists
        self.pyt_mode = pyt_mode
        self.killed_target = killed_target
        self.channel_canceled = channel_canceled
        self.cast_debounce_frames = max(1, cast_debounce_frames)
        self.ready_debounce_frames = max(1, ready_debounce_frames)
        self.ult_debounce_frames = max(1, ult_debounce_frames)
        self.mid_cd_min_samples = max(3, mid_cd_min_samples)
        self.game_index: int = 0

        self._spell_votes: Counter[str] = Counter()
        if spell_name is not None:
            self._spell_votes[spell_name] = 100

        self.spell_state: str = "UNKNOWN"
        self._ready_streak: int = 0
        self._pending_cast: List[Tuple[float, float, Optional[int], float, float, float]] = []
        self._pending_ready: List[Tuple[float, float, float]] = []
        self._mid_cd_samples: List[Tuple[float, int, float, float]] = []
        self._ready_v_samples: List[float] = []
        self._active_cd_emitted: bool = False
        self._last_cast_ready_s: Optional[float] = None
        self._last_ready_clock_s: Optional[float] = None
        self._last_ready_step_ratio: float = 1.0

        self.ult_state: str = "UNKNOWN"
        self._ult_ready_streak: int = 0
        self._ult_off_pending: List[Tuple[float, float, float]] = []
        self._last_ult_ready_clock_s: Optional[float] = None
        self._last_ult_green_ratio: float = 0.0

    def reset_game(self, *, keep_seeded_spell: bool = False, game_index: Optional[int] = None) -> None:
        """Reset spell votes, cooldown memory, and ult state at a game boundary (T-0116/T-0134)."""
        self.game_index = (self.game_index + 1) if game_index is None else int(game_index)
        if not keep_seeded_spell:
            self.spell_name = None
            self._spell_votes.clear()
        self.spell_state = "UNKNOWN"
        self._ready_streak = 0
        self._pending_cast.clear()
        self._pending_ready.clear()
        self._mid_cd_samples.clear()
        self._ready_v_samples.clear()
        self._active_cd_emitted = False
        self._last_cast_ready_s = None
        self._last_ready_clock_s = None
        self.ult_state = "UNKNOWN"
        self._ult_ready_streak = 0
        self._ult_off_pending.clear()
        self._last_ult_ready_clock_s = None
        self._last_ult_green_ratio = 0.0

    @property
    def ready_v_baseline(self) -> Optional[float]:
        if not self._ready_v_samples:
            return None
        return float(np.median(self._ready_v_samples[-15:]))

    def _update_spell_identity(self, reading: SpellSlotReading) -> None:
        if reading.spell_name is None or reading.spell_name not in SPELLS_BY_NAME:
            return
        weight = 3 if (reading.is_on_cooldown is False and reading.spell_confidence >= 0.55) else 1
        if reading.spell_confidence >= 0.45:
            self._spell_votes[reading.spell_name] += weight
            top_name, top_votes = self._spell_votes.most_common(1)[0]
            if top_votes >= 2 or self.spell_name is None:
                self.spell_name = top_name

    def _enter_occluded(self) -> None:
        self.spell_state = "OCCLUDED"
        self._ready_streak = 0
        self._pending_cast.clear()
        self._pending_ready.clear()
        self._mid_cd_samples.clear()
        self._active_cd_emitted = False

        self.ult_state = "OCCLUDED"
        self._ult_ready_streak = 0
        self._ult_off_pending.clear()

    def update(
        self,
        reading: SpellSlotReading,
        *,
        scene: str,
        vod_time_s: float,
        game_clock_s: Optional[float],
    ) -> List[SpellEvent]:
        """Advance battle spell and ult state machines by one frame."""
        if scene not in GAMEPLAY_SCENES or game_clock_s is None or reading.occluded:
            self._enter_occluded()
            return []

        events: List[SpellEvent] = []
        self._update_spell_identity(reading)

        if reading.is_on_cooldown is False and reading.v_mean > 0.0:
            self._ready_v_samples.append(reading.v_mean)
            if len(self._ready_v_samples) > 30:
                self._ready_v_samples.pop(0)

        events.extend(self._step_battle_spell(reading, vod_time_s=vod_time_s, game_clock_s=game_clock_s))
        events.extend(self._step_ult_pip(reading, vod_time_s=vod_time_s, game_clock_s=game_clock_s))
        return events

    def _step_battle_spell(
        self,
        reading: SpellSlotReading,
        *,
        vod_time_s: float,
        game_clock_s: float,
    ) -> List[SpellEvent]:
        events: List[SpellEvent] = []
        on_cd = reading.is_on_cooldown
        if on_cd is None:
            return events

        if on_cd is False:
            self._pending_cast.clear()
            self._mid_cd_samples.clear()
            ready_signal_conf = round(
                min(1.0, max(0.0, (1.0 - max(0.0, reading.step_ratio - 1.0)) * max(reading.spell_confidence, 0.25))),
                4,
            )
            if self.spell_state in ("ON_COOLDOWN", "MID_COOLDOWN_PENDING"):
                self._pending_ready.append((vod_time_s, game_clock_s, ready_signal_conf))
                if len(self._pending_ready) >= self.ready_debounce_frames:
                    first_vod, first_clk, conf = self._pending_ready[0]
                    # Only clear an active cooldown cycle if we aren't clearly mid-cooldown from a glitch.
                    in_prior_cd = (
                        self._last_cast_ready_s is not None
                        and first_clk < self._last_cast_ready_s - 5.0
                    )
                    if (
                        not in_prior_cd
                        and self.spell_name is not None
                        and (self._active_cd_emitted or self.spell_state == "ON_COOLDOWN")
                    ):
                        events.append(
                            SpellEvent(
                                side=self.side,
                                slot=self.canonical_slot,
                                hud_slot=self.slot,
                                hero=self.hero,
                                spell_name=self.spell_name,
                                event_type="SPELL_READY",
                                vod_time_s=round(first_vod, 3),
                                game_clock_s=round(first_clk, 2),
                                t_cast_s=None,
                                t_cast_min_s=None,
                                t_cast_max_s=None,
                                observed_cd_s=0.0,
                                estimated_ready_s=round(first_clk, 2),
                                cooldown_source=None,
                                confidence=round(min(1.0, max(0.0, conf)), 4),
                                game_index=self.game_index,
                            )
                        )
                    self.spell_state = "READY"
                    self._ready_streak = len(self._pending_ready)
                    self._last_ready_clock_s = game_clock_s
                    self._pending_ready.clear()
                    if not in_prior_cd:
                        self._active_cd_emitted = False
            else:
                self._pending_ready.clear()
                self._ready_streak += 1
                self._last_ready_clock_s = game_clock_s
                if self._ready_streak >= 2:
                    self.spell_state = "READY"
            return events

        # on_cd is True
        self._pending_ready.clear()
        if self.spell_state == "READY":
            self._pending_cast.append(
                (
                    vod_time_s,
                    game_clock_s,
                    reading.remaining_cd_s,
                    reading.ocr_confidence,
                    reading.step_ratio,
                    reading.spell_confidence,
                )
            )
            if len(self._pending_cast) >= self.cast_debounce_frames:
                first_vod, first_clk, _, _, first_step, first_sconf = self._pending_cast[0]
                if self.spell_name is not None:
                    # Estimate remaining_s at first_clk from any valid OCR read in the debounce window.
                    obs_cd: Optional[float] = None
                    ocr_conf_used: Optional[float] = None
                    for _, t_i, rem_i, c_i, _, _ in self._pending_cast:
                        if rem_i is not None:
                            obs_cd = round(float(rem_i) + max(0.0, t_i - first_clk), 2)
                            ocr_conf_used = float(c_i)
                            break

                    spec = SPELLS_BY_NAME[self.spell_name]
                    # Guard against mid-cooldown READY misreads fabricating a fresh observed_edge cast (T-0116):
                    # 1. If we already emitted an active cooldown whose estimated_ready_s is still ahead, suppress!
                    est_ready = round(first_clk + obs_cd, 2) if obs_cd is not None else None
                    is_same_active_cd = (
                        self._last_cast_ready_s is not None
                        and (
                            (est_ready is not None and abs(est_ready - self._last_cast_ready_s) <= 5.0)
                            or first_clk < self._last_cast_ready_s - 4.0
                        )
                    )
                    # 2. If OCR countdown is present, verify it's a plausible fresh cast (not mid-cooldown!).
                    min_fresh_ratio = 0.50 if spec.kill_cd_reduction > 0.0 else 0.65
                    is_plausible_fresh = obs_cd is None or obs_cd >= (spec.base_cd_s * min_fresh_ratio)

                    if is_same_active_cd:
                        self.spell_state = "ON_COOLDOWN"
                        self._active_cd_emitted = True
                        self._ready_streak = 0
                        self._pending_cast.clear()
                        return events

                    if not is_plausible_fresh:
                        # Mid-cooldown countdown seen after false READY glitch -> route to slope-gated mid-CD!
                        self.spell_state = "MID_COOLDOWN_PENDING"
                        self._ready_streak = 0
                        self._mid_cd_samples.clear()
                        for v_i, t_i, rem_i, c_i, _, _ in self._pending_cast:
                            if rem_i is not None:
                                self._mid_cd_samples.append((t_i, rem_i, v_i, c_i))
                        self._pending_cast.clear()
                        return events

                    # Floored HUD clock bracket: [min(first_clk - 1, last_ready_clk), first_clk + 1.0].
                    t_min = round(
                        max(
                            0.0,
                            min(
                                first_clk - 1.0,
                                self._last_ready_clock_s if self._last_ready_clock_s is not None else first_clk - 1.0,
                            ),
                        ),
                        2,
                    )
                    t_max = round(first_clk + 1.0, 2)
                    t_exact = round(first_clk, 2)
                    # Never fabricate estimated_ready_s when no countdown OCR was read (ADR-0007 / T-0116).
                    est_ready_out = est_ready if obs_cd is not None else None
                    # Real reading-derived confidence (no artificial 0.75 floor!).
                    if ocr_conf_used is not None:
                        real_conf = ocr_conf_used
                    else:
                        step_strength = min(1.0, max(0.0, (first_step - 1.0) / 2.2))
                        real_conf = step_strength * max(0.1, min(1.0, first_sconf))

                    events.append(
                        SpellEvent(
                            side=self.side,
                            slot=self.canonical_slot,
                            hud_slot=self.slot,
                            hero=self.hero,
                            spell_name=self.spell_name,
                            event_type="SPELL_USED",
                            vod_time_s=round(first_vod, 3),
                            game_clock_s=t_exact,
                            t_cast_s=t_exact,
                            t_cast_min_s=t_min,
                            t_cast_max_s=t_max,
                            observed_cd_s=obs_cd,
                            estimated_ready_s=est_ready_out,
                            cooldown_source="observed_edge",
                            confidence=round(min(1.0, max(0.0, real_conf)), 4),
                            game_index=self.game_index,
                        )
                    )
                    self._active_cd_emitted = True
                    if est_ready_out is not None:
                        self._last_cast_ready_s = est_ready_out
                self.spell_state = "ON_COOLDOWN"
                self._ready_streak = 0
                self._pending_cast.clear()
            return events

        if self.spell_state in ("UNKNOWN", "OCCLUDED"):
            self.spell_state = "MID_COOLDOWN_PENDING"
            self._ready_streak = 0
            self._mid_cd_samples.clear()
            self._active_cd_emitted = False

        if self.spell_state == "MID_COOLDOWN_PENDING":
            if reading.remaining_cd_s is not None and self.spell_name is not None:
                max_cd = int(SPELLS_BY_NAME[self.spell_name].base_cd_s)
                if 1 <= reading.remaining_cd_s <= max_cd:
                    # Keep only strictly advancing timestamps (dedupe same game_clock_s ticks).
                    if not self._mid_cd_samples or game_clock_s > self._mid_cd_samples[-1][0]:
                        self._mid_cd_samples.append(
                            (game_clock_s, reading.remaining_cd_s, vod_time_s, reading.ocr_confidence)
                        )
                    elif self._mid_cd_samples and game_clock_s == self._mid_cd_samples[-1][0]:
                        if reading.ocr_confidence > self._mid_cd_samples[-1][3]:
                            self._mid_cd_samples[-1] = (
                                game_clock_s,
                                reading.remaining_cd_s,
                                vod_time_s,
                                reading.ocr_confidence,
                            )

                if len(self._mid_cd_samples) >= self.mid_cd_min_samples:
                    window = self._mid_cd_samples[-max(self.mid_cd_min_samples, 5):]
                    ok_slope, _ = _verify_countdown_slope(
                        [(s[0], s[1]) for s in window],
                        min_points=self.mid_cd_min_samples,
                    )
                    if ok_slope:
                        t_last, r_last, vod_last, _ = window[-1]
                        mean_conf = float(np.mean([s[3] for s in window]))
                        cw = back_project_cast_window(
                            self.spell_name,
                            t_last,
                            float(r_last),
                            observed_edge=False,
                            has_pyt=self.has_pyt,
                            kills_and_assists=self.kills_and_assists,
                            pyt_mode=self.pyt_mode,
                            killed_target=self.killed_target,
                            channel_canceled=self.channel_canceled,
                        )
                        self.spell_state = "ON_COOLDOWN"
                        self._mid_cd_samples.clear()
                        same_as_prior = (
                            self._last_cast_ready_s is not None
                            and cw.estimated_ready_s is not None
                            and abs(cw.estimated_ready_s - self._last_cast_ready_s) <= 5.0
                        )
                        if not cw.impossible_cast and not same_as_prior:
                            events.append(
                                SpellEvent(
                                    side=self.side,
                                    slot=self.canonical_slot,
                                    hud_slot=self.slot,
                                    hero=self.hero,
                                    spell_name=self.spell_name,
                                    event_type="SPELL_USED",
                                    vod_time_s=round(vod_last, 3),
                                    game_clock_s=round(t_last, 2),
                                    t_cast_s=cw.t_cast_s,
                                    t_cast_min_s=cw.t_cast_min_s,
                                    t_cast_max_s=cw.t_cast_max_s,
                                    observed_cd_s=float(r_last),
                                    estimated_ready_s=cw.estimated_ready_s,
                                    cooldown_source=cw.cooldown_source,
                                    confidence=round(min(1.0, max(0.0, mean_conf)), 4),
                                    game_index=self.game_index,
                                )
                            )
                            self._active_cd_emitted = True
                            if cw.estimated_ready_s is not None:
                                self._last_cast_ready_s = cw.estimated_ready_s
                        elif same_as_prior:
                            self._active_cd_emitted = True
                    elif len(self._mid_cd_samples) >= 8:
                        # Drop oldest stale sample so recovery from a single bad OCR read stays live.
                        self._mid_cd_samples.pop(0)

        return events

    def _step_ult_pip(
        self,
        reading: SpellSlotReading,
        *,
        vod_time_s: float,
        game_clock_s: float,
    ) -> List[SpellEvent]:
        if reading.ult_ready is None:
            return []
        if reading.ult_ready:
            self._ult_off_pending.clear()
            self._ult_ready_streak += 1
            self._last_ult_ready_clock_s = game_clock_s
            self._last_ult_green_ratio = max(self._last_ult_green_ratio, reading.ult_green_ratio)
            if self._ult_ready_streak >= 2:
                self.ult_state = "READY"
            return []

        if self.ult_state == "READY":
            # Derive confidence from the observed drop from real READY green ratio (never 1.0 on a covered pip).
            drop_conf = max(0.0, min(0.95, self._last_ult_green_ratio - reading.ult_green_ratio))
            self._ult_off_pending.append((vod_time_s, game_clock_s, drop_conf))
            if len(self._ult_off_pending) >= self.ult_debounce_frames:
                first_vod, first_clk, conf = self._ult_off_pending[0]
                self.ult_state = "ON_COOLDOWN"
                self._ult_ready_streak = 0
                self._ult_off_pending.clear()
                t_exact = round(first_clk, 2)
                t_min = round(
                    max(
                        0.0,
                        min(
                            first_clk - 1.0,
                            self._last_ult_ready_clock_s
                            if self._last_ult_ready_clock_s is not None
                            else first_clk - 1.0,
                        ),
                    ),
                    2,
                )
                t_max = round(first_clk + 1.0, 2)
                return [
                    SpellEvent(
                        side=self.side,
                        slot=self.canonical_slot,
                        hud_slot=self.slot,
                        hero=self.hero,
                        spell_name=None,
                        event_type="ULT_USED",
                        vod_time_s=round(first_vod, 3),
                        game_clock_s=t_exact,
                        t_cast_s=t_exact,
                        t_cast_min_s=t_min,
                        t_cast_max_s=t_max,
                        observed_cd_s=None,
                        estimated_ready_s=None,
                        cooldown_source="ult_pip",
                        confidence=round(min(0.95, max(0.0, conf)), 4),
                        game_index=self.game_index,
                    )
                ]
        else:
            self._ult_ready_streak = 0
            self.ult_state = "ON_COOLDOWN"
        return []


class MatchSpellTracker:
    """Runs battle-spell + ultimate tracking across all 10 players in a match."""

    def __init__(
        self,
        profile: LayoutProfile,
        *,
        matcher: Optional[SpellTemplateMatcher] = None,
        read_line_fn: Optional[Callable[[np.ndarray], Tuple[Optional[str], float]]] = None,
        heroes: Optional[Dict[Tuple[str, int], str]] = None,
        seeded_spells: Optional[Dict[Tuple[str, int], str]] = None,
        has_pyt: Optional[Dict[Tuple[str, int], Optional[bool]]] = None,
        pyt_mode: str = "unknown",
        slot_map=None,
    ) -> None:
        self.profile = profile
        self.matcher = matcher
        self._read_line_fn = read_line_fn
        self._frame_luma_samples: List[float] = []
        self._card_luma_samples: Dict[Tuple[str, int], List[float]] = {}
        self.players: Dict[Tuple[str, int], PlayerSpellTracker] = {}
        heroes_map = heroes or {}
        spells_map = seeded_spells or {}
        pyt_map = has_pyt or {}
        for side in ("blue", "red"):
            for slot in range(5):
                key = (side, slot)
                self.players[key] = PlayerSpellTracker(
                    side=side,
                    slot=slot,
                    hero=heroes_map.get(key),
                    spell_name=spells_map.get(key),
                    has_pyt=pyt_map.get(key),
                    pyt_mode=pyt_mode,
                )
        self.game_index: int = 0
        if slot_map is not None:
            self.apply_slot_map(slot_map)

    def reset_game(self, *, game_index: Optional[int] = None) -> None:
        """Reset all 10 player spell votes, cooldown memory, and luma baselines on game boundaries (T-0116/T-0134)."""
        self.game_index = (self.game_index + 1) if game_index is None else int(game_index)
        self._frame_luma_samples.clear()
        self._card_luma_samples.clear()
        for tracker in self.players.values():
            tracker.reset_game(game_index=self.game_index)

    def apply_slot_map(self, slot_map) -> None:
        """Bind each HUD row `(side, hud_slot)` to its canonical draft slot & hero (NULL when unsure)."""
        for (side, hud_slot), tracker in self.players.items():
            c_slot, c_hero = slot_map.resolve(side, hud_slot)
            tracker.canonical_slot = c_slot
            if c_hero is not None:
                tracker.hero = c_hero
            elif c_slot is None:
                tracker.hero = None

    def _frame_is_globally_faded(self, frame_bgr: np.ndarray) -> bool:
        """Detect global screen fade / darkening (e.g. 60% brightness transition) across the live frame."""
        cur_luma = float(cv2.cvtColor(frame_bgr[::8, ::8], cv2.COLOR_BGR2GRAY).mean())
        if cur_luma < 15.0:
            return True
        if self._frame_luma_samples:
            baseline = float(np.median(self._frame_luma_samples[-20:]))
            if baseline >= 25.0 and cur_luma < baseline * 0.78:
                return True
        self._frame_luma_samples.append(cur_luma)
        if len(self._frame_luma_samples) > 30:
            self._frame_luma_samples.pop(0)
        return False

    def _card_surround_occluded(self, frame_bgr: np.ndarray, side: str, slot: int, sx1: int, sy1: int, sx2: int, sy2: int) -> bool:
        """Detect a single card covered by a dark banner/solid overlay without dimming the entire screen."""
        h, w = frame_bgr.shape[:2]
        # Sample a small card band adjacent to the spell icon (away from screen edge)
        band_x1 = max(0, sx2 + 4) if side == "blue" else max(0, sx1 - 44)
        band_x2 = min(w, sx2 + 44) if side == "blue" else max(1, sx1 - 4)
        band = frame_bgr[max(0, sy1 - 8) : min(h, sy2 + 8), band_x1:band_x2]
        if band.size == 0:
            return False
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        std_luma = float(gray.std())
        key = (side, slot)
        samples = self._card_luma_samples.setdefault(key, [])
        if std_luma < 4.5 and mean_luma < 40.0:
            return True
        if len(samples) >= 2:
            base = float(np.median(samples[-15:]))
            if base >= 30.0 and mean_luma < base * 0.65:
                return True
        samples.append(mean_luma)
        if len(samples) > 20:
            samples.pop(0)
        return False

    def read_frame_slots(self, frame_bgr: np.ndarray) -> List[SpellSlotReading]:
        """Inspect all 10 player ult pips and battle spell icons in one BGR frame."""
        h, w = frame_bgr.shape[:2]
        boxes = get_player_strip_boxes(self.profile, w, h)
        readings: List[SpellSlotReading] = []

        if self._frame_is_globally_faded(frame_bgr):
            return [
                SpellSlotReading(
                    side=side,
                    slot=slot,
                    spell_name=self.players[(side, slot)].spell_name,
                    spell_variant=None,
                    spell_confidence=0.0,
                    is_on_cooldown=None,
                    step_ratio=1.0,
                    v_mean=0.0,
                    remaining_cd_s=None,
                    ocr_confidence=0.0,
                    ult_ready=None,
                    ult_green_ratio=0.0,
                    occluded=True,
                )
                for side in ("blue", "red")
                for slot in range(5)
            ]

        for side in ("blue", "red"):
            pip_boxes = boxes[f"{side}_ult_pips"]
            spell_boxes = boxes[f"{side}_spell_icons"]
            for slot in range(5):
                tracker = self.players[(side, slot)]
                px1, py1, px2, py2 = pip_boxes[slot]
                sx1, sy1, sx2, sy2 = spell_boxes[slot]
                pip_crop = frame_bgr[py1:py2, px1:px2]
                spell_crop = frame_bgr[sy1:sy2, sx1:sx2]

                ult_ready, ult_green = detect_ult_ready(pip_crop)
                on_cd, step_ratio, v_mean = measure_spell_cooldown_signals(
                    spell_crop,
                    ready_v_baseline=tracker.ready_v_baseline,
                )

                # Guard against solid-black cutaway/fade frames OR single covered cards (T-0116).
                card_covered = self._card_surround_occluded(frame_bgr, side, slot, sx1, sy1, sx2, sy2)
                occluded = (v_mean < 12.0 and not ult_ready) or card_covered
                if occluded:
                    readings.append(
                        SpellSlotReading(
                            side=side,
                            slot=slot,
                            spell_name=tracker.spell_name,
                            spell_variant=None,
                            spell_confidence=0.0,
                            is_on_cooldown=None,
                            step_ratio=step_ratio,
                            v_mean=v_mean,
                            remaining_cd_s=None,
                            ocr_confidence=0.0,
                            ult_ready=None,
                            ult_green_ratio=ult_green,
                            occluded=True,
                        )
                    )
                    continue

                match = (
                    self.matcher.match(spell_crop, on_cooldown=on_cd)
                    if self.matcher is not None
                    else SpellMatch(tracker.spell_name, None, 1.0 if tracker.spell_name else 0.0, 1.0)
                )
                effective_spell = tracker.spell_name or match.spell_name
                max_cd = int(SPELLS_BY_NAME[effective_spell].base_cd_s) if effective_spell in SPELLS_BY_NAME else 120

                rem_cd: Optional[int] = None
                ocr_conf = 0.0
                radial_frac: Optional[float] = None
                if on_cd:
                    if self.matcher is not None and effective_spell is not None:
                        radial_frac = self.matcher.estimate_remaining_fraction(spell_crop, effective_spell)
                    if self._read_line_fn is not None:
                        cand_cd, cand_conf = read_countdown_seconds(
                            spell_crop,
                            self._read_line_fn,
                            max_cd_s=max_cd,
                        )
                        if cand_cd is not None and (
                            effective_spell is None
                            or is_countdown_consistent_with_radial(cand_cd, effective_spell, radial_frac)
                        ):
                            rem_cd = cand_cd
                            ocr_conf = cand_conf

                readings.append(
                    SpellSlotReading(
                        side=side,
                        slot=slot,
                        spell_name=match.spell_name,
                        spell_variant=match.variant,
                        spell_confidence=match.confidence,
                        is_on_cooldown=on_cd,
                        step_ratio=step_ratio,
                        v_mean=v_mean,
                        remaining_cd_s=rem_cd,
                        ocr_confidence=ocr_conf,
                        ult_ready=ult_ready,
                        ult_green_ratio=ult_green,
                        radial_remaining_frac=radial_frac,
                        occluded=False,
                    )
                )

        # Simultaneous mass-drop guard: if >= 4 players lose READY spell or READY ult on the exact same frame,
        # treat as an unflagged fade/overlay/transition rather than 8+ simultaneous casts (T-0116).
        sim_spell_drops = sum(
            1
            for r in readings
            if not r.occluded
            and r.is_on_cooldown is True
            and self.players[(r.side, r.slot)].spell_state == "READY"
            and r.remaining_cd_s is None
        )
        sim_ult_drops = sum(
            1
            for r in readings
            if not r.occluded
            and r.ult_ready is False
            and self.players[(r.side, r.slot)].ult_state == "READY"
        )
        if sim_spell_drops >= 4 or sim_ult_drops >= 4:
            return [
                SpellSlotReading(
                    side=r.side,
                    slot=r.slot,
                    spell_name=self.players[(r.side, r.slot)].spell_name,
                    spell_variant=None,
                    spell_confidence=0.0,
                    is_on_cooldown=None,
                    step_ratio=r.step_ratio,
                    v_mean=r.v_mean,
                    remaining_cd_s=None,
                    ocr_confidence=0.0,
                    ult_ready=None,
                    ult_green_ratio=r.ult_green_ratio,
                    occluded=True,
                )
                for r in readings
            ]
        return readings

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        scene: str,
        vod_time_s: float,
        game_clock_s: Optional[float],
    ) -> Tuple[List[SpellSlotReading], List[SpellEvent]]:
        """Read all 10 slots and advance every player's tracker for one frame."""
        if scene not in GAMEPLAY_SCENES or game_clock_s is None:
            for tracker in self.players.values():
                tracker._enter_occluded()
            return ([], [])

        readings = self.read_frame_slots(frame_bgr)
        events: List[SpellEvent] = []
        for reading in readings:
            tracker = self.players[(reading.side, reading.slot)]
            events.extend(
                tracker.update(
                    reading,
                    scene=scene,
                    vod_time_s=vod_time_s,
                    game_clock_s=game_clock_s,
                )
            )
        return (readings, events)


def save_spell_events_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    events: Iterable[SpellEvent],
    *,
    ready_match_tol_s: float = 6.0,
) -> int:
    """Persist `SpellEvent` rows idempotently into `vod_spell_events`, matching casts by spell + ready time (T-0116)."""
    inserted = 0
    for e in events:
        eff_hud_slot = e.hud_slot if e.hud_slot is not None else e.slot
        # Deduplicate SPELL_USED across overlapping reruns / cutaways by matching (side, player, spell, estimated_ready_s).
        if e.event_type == "SPELL_USED" and e.spell_name is not None and e.estimated_ready_s is not None:
            existing = conn.execute(
                """
                SELECT spell_event_id, cooldown_source, confidence
                FROM vod_spell_events
                WHERE match_id = ?
                  AND game_index = ?
                  AND event_type = 'SPELL_USED'
                  AND side = ?
                  AND spell_name = ?
                  AND COALESCE(slot, hud_slot) = COALESCE(?, ?)
                  AND estimated_ready_s IS NOT NULL
                  AND ABS(estimated_ready_s - ?) <= ?
                LIMIT 1
                """,
                (
                    match_id,
                    int(e.game_index),
                    e.side,
                    e.spell_name,
                    e.slot,
                    eff_hud_slot,
                    e.estimated_ready_s,
                    ready_match_tol_s,
                ),
            ).fetchone()
            if existing is not None:
                continue

        cur = conn.execute(
            """
            INSERT INTO vod_spell_events (
                match_id, side, slot, hud_slot, hero, spell_name, event_type,
                vod_time_s, game_clock_s, t_cast_s, t_cast_min_s, t_cast_max_s,
                observed_cd_s, estimated_ready_s, cooldown_source, confidence, game_index, dedup_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, dedup_key) DO UPDATE SET
                slot = COALESCE(excluded.slot, vod_spell_events.slot),
                hero = COALESCE(excluded.hero, vod_spell_events.hero)
            WHERE (
                (excluded.slot IS NOT NULL AND vod_spell_events.slot IS NULL)
                OR (excluded.hero IS NOT NULL AND vod_spell_events.hero IS NULL)
            )
            """,
            (
                match_id,
                e.side,
                e.slot,
                eff_hud_slot,
                e.hero,
                e.spell_name,
                e.event_type,
                e.vod_time_s,
                e.game_clock_s,
                e.t_cast_s,
                e.t_cast_min_s,
                e.t_cast_max_s,
                e.observed_cd_s,
                e.estimated_ready_s,
                e.cooldown_source,
                e.confidence,
                int(e.game_index),
                e.resolved_dedup_key(),
            ),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted
