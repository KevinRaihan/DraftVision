"""Battle spell and ultimate cooldown tracker with ADR-0007 cast-time recovery."""

from __future__ import annotations

import math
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
from draftvision.ocr.engines import has_non_ascii_digit, is_ascii_digits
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
_POLAR_RING = (_RR_GRID >= 9.0) & (_RR_GRID <= 14.5)
_POLAR_WEDGES: Tuple[np.ndarray, ...] = tuple(
    _POLAR_RING
    & (_CCW_ANGLE >= k * (2.0 * np.pi / 24.0))
    & (_CCW_ANGLE < (k + 1) * (2.0 * np.pi / 24.0))
    for k in range(24)
)

_DIGIT_CONFUSION_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})

_RADIAL_COUNTDOWN_TOL = 0.05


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
    spell_margin: float = 0.0


@dataclass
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
    if not cleaned or not is_ascii_digits(cleaned):
        return None
    if len(cleaned) > 3:
        return None
    value = int(cleaned)
    if value < 1 or value > max_cd_s:
        return None
    return value


def read_countdown_candidates(
    crop_bgr: np.ndarray,
    read_line_fn: Callable[[np.ndarray], Tuple[Optional[str], float]],
    *,
    max_cd_s: int = 120,
    min_confidence: float = 0.35,
) -> List[Tuple[int, float, bool]]:
    """Collect `(value, confidence, full_text_parse)` countdown candidates over several preprocessings.

    Small HUD digits confuse 2/3, 5/9, 1/7 across scales, so every preview that OCR can read
    contributes candidates; texts with stray glyphs contribute their 1-3 digit runs (T-0118).
    """
    icon = _normalize_icon(crop_bgr)
    center = icon[10:28, 5:33]
    norm_center = cv2.normalize(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY), None, 0, 255, cv2.NORM_MINMAX)
    previews = [
        (cv2.resize(center, (168, 108), interpolation=cv2.INTER_LANCZOS4), 24, (20, 20, 20)),
        (cv2.resize(center, (112, 72), interpolation=cv2.INTER_CUBIC), 20, (20, 20, 20)),
        (cv2.resize(center, (224, 144), interpolation=cv2.INTER_LANCZOS4), 28, (20, 20, 20)),
        (cv2.resize(norm_center, (168, 108), interpolation=cv2.INTER_LANCZOS4), 24, (20, 20, 20)),
        (cv2.resize(center, (280, 180), interpolation=cv2.INTER_CUBIC), 32, (0, 0, 0)),
    ]
    found: Dict[int, Tuple[float, bool]] = {}
    order: List[int] = []
    for up, pad, color in previews:
        padded = cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=color)
        text, conf = read_line_fn(padded)
        if not text or conf < min_confidence:
            continue
        cleaned = re.sub(r"[\s.,'\"`\-_]+", "", text.strip().translate(_DIGIT_CONFUSION_MAP))
        if has_non_ascii_digit(cleaned):
            continue
        values: List[int] = []
        full = False
        if is_ascii_digits(cleaned) and len(cleaned) <= 3 and 1 <= int(cleaned) <= max_cd_s:
            values.append(int(cleaned))
            full = True
        if not full:
            for run in re.findall(r"[0-9]+", cleaned):
                if len(run) <= 3 and 1 <= int(run) <= max_cd_s:
                    values.append(int(run))
                for i in range(len(run)):
                    for length in (1, 2, 3):
                        slice_ = run[i : i + length]
                        if slice_ and len(slice_) == length and 1 <= int(slice_) <= max_cd_s:
                            values.append(int(slice_))
        for v in values:
            if v not in found:
                order.append(v)
                found[v] = (round(float(conf), 4), full)
            elif full and not found[v][1]:
                found[v] = (round(float(conf), 4), True)
            elif conf > found[v][0]:
                found[v] = (round(float(conf), 4), found[v][1])
    return [(v, found[v][0], found[v][1]) for v in order]


def read_countdown_seconds(
    crop_bgr: np.ndarray,
    read_line_fn: Callable[[np.ndarray], Tuple[Optional[str], float]],
    *,
    max_cd_s: int = 120,
    min_confidence: float = 0.35,
) -> Tuple[Optional[int], float]:
    """Read centered white countdown digits from an on-cooldown battle spell icon."""
    for value, conf, full in read_countdown_candidates(
        crop_bgr, read_line_fn, max_cd_s=max_cd_s, min_confidence=min_confidence
    ):
        if full:
            return (value, conf)
    return (None, 0.0)


@dataclass(frozen=True)
class _PreparedSpellTemplate:
    spell_name: str
    variant: Optional[str]
    rgb_circle: np.ndarray
    gray_circle: np.ndarray
    icon_bgr: np.ndarray
    icon_gray: np.ndarray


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
            icon_bgr=icon,
            icon_gray=gray,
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
                for variant_name, target_h in (
                    ("Ice", 116),
                    ("IceCyan", 102),
                    ("Flame", 5),
                    ("Bloody", 172),
                    ("BloodyViolet", 148),
                ):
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
        mask = _CIRCLE_MASK
        if on_cooldown:
            hsv_q = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
            digit_px = (_RR_GRID <= 12.5) & (hsv_q[:, :, 1] < 45) & (hsv_q[:, :, 2] > 175)
            reduced = _RING_MASK & ~digit_px
            mask = reduced if int(reduced.sum()) >= 40 else _RING_MASK
        q_rgb = _unit_zero_mean(icon[mask].ravel())
        q_gray = _unit_zero_mean(gray[mask].ravel())

        best_per_spell: Dict[str, Tuple[float, Optional[str]]] = {}
        for tmpl in self._templates:
            if on_cooldown:
                t_rgb = _unit_zero_mean(tmpl.icon_bgr[mask].ravel())
                t_gray = _unit_zero_mean(tmpl.icon_gray[mask].ravel())
            else:
                t_rgb = tmpl.rgb_circle
                t_gray = tmpl.gray_circle
            score = 0.70 * float(np.dot(q_rgb, t_rgb)) + 0.30 * float(np.dot(q_gray, t_gray))
            prev = best_per_spell.get(tmpl.spell_name)
            if prev is None or score > prev[0]:
                best_per_spell[tmpl.spell_name] = (score, tmpl.variant)

        ranked = sorted(best_per_spell.items(), key=lambda kv: kv[1][0], reverse=True)
        top_name, (top_score, top_var) = ranked[0]
        second_score = ranked[1][1][0] if len(ranked) > 1 else 0.0
        margin = top_score - second_score
        if top_score < self.min_score or margin < self.min_margin:
            full_match = SpellMatch(None, None, round(max(0.0, top_score), 4), round(max(0.0, margin), 4))
        else:
            full_match = SpellMatch(
                spell_name=top_name,
                variant=top_var,
                confidence=round(min(1.0, max(0.0, top_score)), 4),
                margin=round(max(0.0, margin), 4),
            )
        if not on_cooldown:
            return full_match

        # T-0118: Cross-check on-cooldown ring match against bright (non-darkened) wedges so a half-dark
        # cooldown sweep dipole (e.g. Ice/Bloody Retribution) never mimics a naturally half-dark spell (Arrival).
        gray_f = gray.astype(np.float32)
        w_means = np.array([float(gray_f[w].mean()) for w in _POLAR_WEDGES], dtype=np.float32)
        bright_ref = float(np.percentile(w_means, 85))
        bright_mask = np.zeros_like(_RING_MASK)
        bright_wedges = 0
        if bright_ref > 20.0:
            for k in range(24):
                if w_means[k] >= bright_ref * 0.65:
                    bright_mask |= (
                        _RING_MASK
                        & (_CCW_ANGLE >= k * (2.0 * np.pi / 24.0))
                        & (_CCW_ANGLE < (k + 1) * (2.0 * np.pi / 24.0))
                    )
                    bright_wedges += 1
        if bright_wedges < 6:
            return full_match
        hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
        use_mask = bright_mask & ~((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 180))
        if int(use_mask.sum()) < 40:
            return full_match

        bq_rgb = _unit_zero_mean(icon[use_mask].ravel())
        bq_gray = _unit_zero_mean(gray[use_mask].ravel())
        bright_per_spell: Dict[str, Tuple[float, Optional[str]]] = {}
        for tmpl in self._templates:
            sc = (
                0.70 * float(np.dot(bq_rgb, _unit_zero_mean(tmpl.icon_bgr[use_mask].ravel())))
                + 0.30 * float(np.dot(bq_gray, _unit_zero_mean(tmpl.icon_gray[use_mask].ravel())))
            )
            prev = bright_per_spell.get(tmpl.spell_name)
            if prev is None or sc > prev[0]:
                bright_per_spell[tmpl.spell_name] = (sc, tmpl.variant)

        b_ranked = sorted(bright_per_spell.items(), key=lambda kv: kv[1][0], reverse=True)
        b_name, (b_score, b_var) = b_ranked[0]
        b_second = b_ranked[1][1][0] if len(b_ranked) > 1 else 0.0
        b_margin = b_score - b_second

        if full_match.spell_name is not None:
            full_bright_sc = bright_per_spell.get(full_match.spell_name, (0.0, None))[0]
            if full_match.spell_name == b_name or full_bright_sc >= 0.42 or full_bright_sc >= b_score - 0.08:
                return full_match
            if b_score >= 0.46 and b_margin >= 0.07:
                return SpellMatch(b_name, b_var, round(min(1.0, max(0.0, b_score)), 4), round(max(0.0, b_margin), 4))
            return SpellMatch(None, None, round(max(0.0, b_score), 4), round(max(0.0, b_margin), 4))

        if b_score >= 0.50 and b_margin >= 0.08:
            return SpellMatch(b_name, b_var, round(min(1.0, max(0.0, b_score)), 4), round(max(0.0, b_margin), 4))
        return full_match

    def estimate_remaining_fraction(
        self,
        crop_bgr: np.ndarray,
        spell_name: str,
        *,
        ready_gray: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        """Estimate remaining cooldown fraction `[0.0, 1.0]` from the polar radial sweep (T-0118).

        Uses the player's captured READY icon brightness reference when available (falling back
        to the catalog icon), subtracts black-level floor, masks center white countdown digits,
        and supports near-100% / 100% dark fresh cooldowns (e.g. 109/120 or 120/120).
        """
        ref_gray = ready_gray if ready_gray is not None else self._base_gray.get(spell_name)
        if ref_gray is None or crop_bgr is None or crop_bgr.size == 0:
            return None
        icon = _normalize_icon(crop_bgr)
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
        # Exclude bright white center countdown digits from the polar ring ratio.
        not_digit = ~((_RR_GRID <= 12.0) & (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 175))

        ratios = np.full(24, np.nan, dtype=np.float32)
        for k, wedge in enumerate(_POLAR_WEDGES):
            mask = wedge & not_digit & (ref_gray >= 55.0)
            if int(mask.sum()) < 3:
                mask = wedge & not_digit & (ref_gray >= 35.0)
            if int(mask.sum()) >= 3:
                num = np.maximum(0.0, gray[mask] - 12.0)
                den = np.maximum(1.0, ref_gray[mask] - 12.0)
                ratios[k] = float(np.median(num / den))

        valid = ratios[~np.isnan(ratios)]
        if len(valid) < 6:
            return None
        top_ref = float(np.sort(valid)[-2:].mean()) if len(valid) >= 2 else float(valid.max())
        if ready_gray is not None:
            if top_ref < 0.65:
                return 1.0
            bright_ref = max(0.85, top_ref)
        else:
            if top_ref < 0.55:
                return 1.0
            bright_ref = max(0.25, top_ref)
        norm = np.clip(ratios / bright_ref, 0.0, 1.3)

        best_k = 0
        best_sse = float("inf")
        for k in range(1, 24):
            left = norm[:k]
            left = left[~np.isnan(left)]
            right = norm[k:]
            right = right[~np.isnan(right)]
            if len(left) == 0 or len(right) == 0:
                continue
            if float(right.mean()) - float(left.mean()) < 0.22:
                continue
            sse = float(((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum())
            if sse < best_sse:
                best_sse = sse
                best_k = k
        if best_k == 0 and float(np.nanmedian(norm)) < 0.65:
            return 1.0
        return round(best_k / 24.0, 4)


def is_countdown_consistent_with_radial(
    remaining_cd_s: int,
    spell_name: str,
    radial_frac: Optional[float],
    *,
    tolerance: float = 0.11,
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


def _confirm_agreeing_countdown(
    samples: Sequence[Tuple[float, int, float]],
    *,
    ready_tol_s: float = 2.0,
) -> Optional[Tuple[float, float]]:
    """Require at least 2 agreeing countdown readings implying the same ready time within `ready_tol_s` (T-0118).

    A reading later contradicted by a higher one (countdowns only fall) is OCR noise and drops out,
    so an early misread pair cannot outvote the true readings that follow it (T-0135).
    """
    if len(samples) < 2:
        return None
    kept = [
        s
        for i, s in enumerate(samples)
        if not any(later[0] > s[0] and later[1] > s[1] + 1 for later in samples[i + 1 :])
    ]
    # Prefer the latest agreeing pair so stale early OCR noise is ignored.
    for j in range(len(kept) - 1, 0, -1):
        tj, rj, cj = kept[j]
        for i in range(j - 1, -1, -1):
            ti, ri, ci = kept[i]
            if tj < ti:
                continue
            if rj > ri + 1:
                continue
            ready_i = ti + float(ri)
            ready_j = tj + float(rj)
            if abs(ready_j - ready_i) <= ready_tol_s:
                return (round(0.5 * (ready_i + ready_j), 2), round(0.5 * (ci + cj), 4))
    return None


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
        self._ready_spell_confirmations: Counter[str] = Counter()
        self._spell_locked: bool = spell_name is not None
        self._last_ready_spell_conf: float = 1.0 if spell_name is not None else 0.0
        self._ready_icon_gray: Optional[np.ndarray] = None
        if spell_name is not None:
            self._spell_votes[spell_name] = 100
            self._ready_spell_confirmations[spell_name] = 10

        self.spell_state: str = "UNKNOWN"
        self._ready_streak: int = 0
        self._pending_cast: List[Tuple[float, float, Optional[int], float, float, float, float]] = []
        self._pending_ready: List[Tuple[float, float, float]] = []
        self._mid_cd_samples: List[Tuple[float, int, float, float]] = []
        self._ready_v_samples: List[float] = []
        self._active_cd_emitted: bool = False
        self._last_cast_ready_s: Optional[float] = None
        self._last_ready_clock_s: Optional[float] = None
        self._last_ready_step_ratio: float = 1.0
        self._open_cast_event: Optional[SpellEvent] = None
        self._open_cast_cd_samples: List[Tuple[float, int, float]] = []
        self._tentative_events: List[SpellEvent] = []
        self._on_cd_cycle_frames: int = 0
        self.unresolved_cooldown_count: int = 0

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
            self._ready_spell_confirmations.clear()
            self._spell_locked = False
            self._last_ready_spell_conf = 0.0
        self._ready_icon_gray = None
        self.spell_state = "UNKNOWN"
        self._ready_streak = 0
        self._pending_cast.clear()
        self._pending_ready.clear()
        self._mid_cd_samples.clear()
        self._ready_v_samples.clear()
        self._active_cd_emitted = False
        self._last_cast_ready_s = None
        self._last_ready_clock_s = None
        self._open_cast_event = None
        self._open_cast_cd_samples.clear()
        self._tentative_events.clear()
        self._on_cd_cycle_frames = 0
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

    @property
    def ready_icon_gray(self) -> Optional[np.ndarray]:
        return self._ready_icon_gray

    @property
    def has_open_unresolved_cooldown(self) -> bool:
        return self._on_cd_cycle_frames >= 2 and not self._active_cd_emitted

    def _update_ready_icon(self, crop_bgr: np.ndarray) -> None:
        icon = _normalize_icon(crop_bgr)
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._ready_icon_gray is None:
            self._ready_icon_gray = gray
        else:
            self._ready_icon_gray = 0.80 * self._ready_icon_gray + 0.20 * gray

    def _finalize_open_unresolved_cycle(self) -> None:
        if self._on_cd_cycle_frames >= 2 and not self._active_cd_emitted:
            self.unresolved_cooldown_count += 1
        self._on_cd_cycle_frames = 0

    def _update_spell_identity(self, reading: SpellSlotReading) -> None:
        if reading.spell_name is None or reading.spell_name not in SPELLS_BY_NAME:
            return
        if self._spell_locked:
            if reading.is_on_cooldown is False and reading.spell_name == self.spell_name:
                self._last_ready_spell_conf = max(self._last_ready_spell_conf, reading.spell_confidence)
            return
        if reading.is_on_cooldown is False:
            if reading.spell_confidence >= 0.48:
                weight = 3 if reading.spell_confidence >= 0.55 else 2
                self._spell_votes[reading.spell_name] += weight
                self._ready_spell_confirmations[reading.spell_name] += 1
                top_name, _ = self._spell_votes.most_common(1)[0]
                self.spell_name = top_name
                if reading.spell_name == self.spell_name:
                    self._last_ready_spell_conf = max(self._last_ready_spell_conf, reading.spell_confidence)
                if self._ready_spell_confirmations[top_name] >= 2:
                    self._spell_locked = True
                    # Back-reconcile any tentative events emitted before READY-locking (a player's battle spell is fixed per game).
                    for tev in self._tentative_events:
                        if tev.event_type in ("SPELL_USED", "SPELL_READY") and tev.spell_name != top_name:
                            tev.spell_name = top_name
                            if (
                                tev.event_type == "SPELL_USED"
                                and tev.cooldown_source in ("back_projected_base", "back_projected_pyt_range")
                                and tev.game_clock_s is not None
                                and tev.observed_cd_s is not None
                            ):
                                cw = back_project_cast_window(
                                    top_name,
                                    tev.game_clock_s,
                                    tev.observed_cd_s,
                                    observed_edge=False,
                                    has_pyt=self.has_pyt,
                                    kills_and_assists=self.kills_and_assists,
                                    pyt_mode=self.pyt_mode,
                                    killed_target=self.killed_target,
                                    channel_canceled=self.channel_canceled,
                                )
                                tev.t_cast_min_s = cw.t_cast_min_s
                                tev.t_cast_max_s = cw.t_cast_max_s
                                tev.estimated_ready_s = cw.estimated_ready_s
                                tev.cooldown_source = cw.cooldown_source
                    self._tentative_events.clear()
        else:
            # Darkened on-cooldown frames require strong confidence + margin and >= 2 votes (blocks false Arrival matches).
            margin_ok = reading.spell_margin == 0.0 or reading.spell_margin >= 0.08
            if reading.spell_confidence >= 0.56 and margin_ok:
                self._spell_votes[reading.spell_name] += 1
                top_name, top_votes = self._spell_votes.most_common(1)[0]
                if top_votes >= 2:
                    self.spell_name = top_name

    def _enter_occluded(self) -> None:
        self.spell_state = "OCCLUDED"
        self._ready_streak = 0
        self._pending_cast.clear()
        self._pending_ready.clear()
        self._mid_cd_samples.clear()
        self._active_cd_emitted = False
        # Preserve `_open_cast_event` across cutaways so post-cutaway countdowns fill its ready time instead of duplicating!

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
            eff_ready_sconf = max(reading.spell_confidence, self._last_ready_spell_conf)
            ready_scale = min(1.0, eff_ready_sconf) if eff_ready_sconf > 0.0 else 1.0
            ready_signal_conf = round(
                min(1.0, max(0.0, (1.0 - max(0.0, reading.step_ratio - 1.0)) * ready_scale)),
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
                        ev_rdy = SpellEvent(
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
                        events.append(ev_rdy)
                        if not self._spell_locked:
                            self._tentative_events.append(ev_rdy)
                    self.spell_state = "READY"
                    self._ready_streak = len(self._pending_ready)
                    self._last_ready_clock_s = game_clock_s
                    self._pending_ready.clear()
                    if not in_prior_cd:
                        self._finalize_open_unresolved_cycle()
                        self._active_cd_emitted = False
                        self._open_cast_event = None
                        self._open_cast_cd_samples.clear()
            else:
                self._pending_ready.clear()
                self._ready_streak += 1
                self._last_ready_clock_s = game_clock_s
                if self._ready_streak >= 2:
                    self._finalize_open_unresolved_cycle()
                    self.spell_state = "READY"
                    self._open_cast_event = None
                    self._open_cast_cd_samples.clear()
            return events

        # on_cd is True
        self._pending_ready.clear()
        self._on_cd_cycle_frames += 1

        if self.spell_state == "ON_COOLDOWN":
            # T-0135 & T-0118: If the open cast had no confirmed countdown yet, wait for 2 agreeing readings
            # and fill `estimated_ready_s` / `observed_cd_s` on the open cast IN PLACE (never add a 2nd row!).
            if (
                self._open_cast_event is not None
                and self._open_cast_event.estimated_ready_s is None
                and self.spell_name is not None
                and reading.remaining_cd_s is not None
            ):
                spec = SPELLS_BY_NAME[self.spell_name]
                if 1 <= reading.remaining_cd_s <= int(spec.base_cd_s):
                    self._open_cast_cd_samples.append(
                        (game_clock_s, reading.remaining_cd_s, reading.ocr_confidence)
                    )
                    if len(self._open_cast_cd_samples) > 12:
                        self._open_cast_cd_samples.pop(0)
                    agreed = _confirm_agreeing_countdown(self._open_cast_cd_samples)
                    if agreed is not None:
                        est_ready, cd_conf = agreed
                        open_clk = self._open_cast_event.game_clock_s
                        if open_clk is not None and open_clk < est_ready <= open_clk + spec.base_cd_s + 5.0:
                            self._open_cast_event.estimated_ready_s = est_ready
                            self._open_cast_event.observed_cd_s = round(max(0.0, est_ready - open_clk), 2)
                            self._open_cast_event.confidence = round(
                                max(self._open_cast_event.confidence, cd_conf), 4
                            )
                            self._last_cast_ready_s = est_ready
                            self._open_cast_cd_samples.clear()
            return events

        if self.spell_state == "READY":
            self._pending_cast.append(
                (
                    vod_time_s,
                    game_clock_s,
                    reading.remaining_cd_s,
                    reading.ocr_confidence,
                    reading.step_ratio,
                    reading.spell_confidence,
                    reading.v_mean,
                )
            )
            if len(self._pending_cast) >= self.cast_debounce_frames:
                first_vod = self._pending_cast[0][0]
                first_clk = self._pending_cast[0][1]
                if self.spell_name is not None:
                    # T-0118/T-0135: the edge stores an open cast with no countdown; two agreeing
                    # readings on later frames fill it in place, so a misread pair at the edge
                    # is corrected by the true readings that follow instead of being stored.
                    cd_samples = [
                        (t_i, rem_i, c_i)
                        for _, t_i, rem_i, c_i, _, _, _ in self._pending_cast
                        if rem_i is not None
                    ]
                    spec = SPELLS_BY_NAME[self.spell_name]
                    min_eff_cd = spec.base_cd_s * 0.80
                    if spec.kill_cd_reduction > 0.0:
                        min_eff_cd *= 1.0 - spec.kill_cd_reduction
                    if spec.cancel_refund_s > 0.0:
                        min_eff_cd = max(10.0, min_eff_cd - spec.cancel_refund_s)
                    min_fresh_ratio = 0.50 if spec.kill_cd_reduction > 0.0 else 0.65
                    fresh_evidence = any(r >= spec.base_cd_s * min_fresh_ratio for _, r, _ in cd_samples)
                    # Guard against mid-cooldown READY misreads fabricating a fresh observed_edge cast (T-0116):
                    # if an active cooldown's ready time is still ahead, this edge belongs to it.
                    is_same_active_cd = (
                        self._last_cast_ready_s is not None and first_clk < self._last_cast_ready_s - 4.0
                    )
                    if is_same_active_cd:
                        self.spell_state = "ON_COOLDOWN"
                        self._active_cd_emitted = True
                        self._ready_streak = 0
                        self._pending_cast.clear()
                        return events
                    if cd_samples and not fresh_evidence:
                        # Every read is mid-cooldown: slope-gated back-projection, not a fresh edge.
                        self.spell_state = "MID_COOLDOWN_PENDING"
                        self._ready_streak = 0
                        self._mid_cd_samples.clear()
                        for v_i, t_i, rem_i, c_i, _, _, _ in self._pending_cast:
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
                    # T-0135 (S4): Derive confidence from BOTH radial-seam step AND ready-to-cooldown brightness drop
                    # so fresh 100%-dark casts (step_ratio ~ 1.0) reflect real transition strength instead of 0.005.
                    step_strength = max(
                        min(1.0, max(0.0, (st_i - 1.0) / 2.0))
                        for _, _, _, _, st_i, _, _ in self._pending_cast
                    )
                    base_v = self.ready_v_baseline
                    if base_v is not None and base_v >= 20.0:
                        dim_strength = max(
                            min(1.0, max(0.0, (1.0 - (vm_i / base_v)) / 0.60))
                            for _, _, _, _, _, _, vm_i in self._pending_cast
                        )
                    else:
                        dim_strength = 0.0
                    eff_sconf = max(
                        max(sc_i for _, _, _, _, _, sc_i, _ in self._pending_cast),
                        self._last_ready_spell_conf,
                    )
                    spell_scale = min(1.0, eff_sconf) if eff_sconf > 0.0 else 1.0
                    real_conf = max(step_strength, dim_strength) * spell_scale

                    ev = SpellEvent(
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
                        observed_cd_s=None,
                        estimated_ready_s=None,
                        cooldown_source="observed_edge",
                        confidence=round(min(1.0, max(0.0, real_conf)), 4),
                        game_index=self.game_index,
                    )
                    events.append(ev)
                    if not self._spell_locked:
                        self._tentative_events.append(ev)
                    self._active_cd_emitted = True
                    self._open_cast_event = ev
                    provisional_cd = max((r for _, r, _ in cd_samples), default=min_eff_cd)
                    self._last_cast_ready_s = first_clk + provisional_cd
                    self._open_cast_cd_samples = list(cd_samples)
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
                        # T-0135: If we already emitted an open cast with estimated_ready_s=None for this same
                        # cooldown before the cutaway, enrich it IN PLACE instead of emitting a duplicate row!
                        filled_open = False
                        if (
                            not cw.impossible_cast
                            and not same_as_prior
                            and cw.estimated_ready_s is not None
                            and self._open_cast_event is not None
                            and self._open_cast_event.estimated_ready_s is None
                            and self._open_cast_event.spell_name == self.spell_name
                            and self._open_cast_event.game_clock_s is not None
                        ):
                            spec = SPELLS_BY_NAME[self.spell_name]
                            open_clk = self._open_cast_event.game_clock_s
                            if (cw.estimated_ready_s - spec.base_cd_s - 8.0) <= open_clk <= (cw.estimated_ready_s + 2.0):
                                self._open_cast_event.estimated_ready_s = cw.estimated_ready_s
                                self._open_cast_event.observed_cd_s = round(
                                    max(0.0, cw.estimated_ready_s - open_clk), 2
                                )
                                self._open_cast_event.confidence = round(
                                    max(self._open_cast_event.confidence, min(1.0, max(0.0, mean_conf))), 4
                                )
                                self._last_cast_ready_s = cw.estimated_ready_s
                                self._active_cd_emitted = True
                                self._open_cast_cd_samples.clear()
                                filled_open = True

                        if not cw.impossible_cast and not same_as_prior and not filled_open:
                            ev = SpellEvent(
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
                            events.append(ev)
                            if not self._spell_locked:
                                self._tentative_events.append(ev)
                            self._active_cd_emitted = True
                            self._open_cast_event = ev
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
        self._card_covered_lumas: Dict[Tuple[str, int], List[float]] = {}
        self._card_portrait_refs: Dict[Tuple[str, int], np.ndarray] = {}
        self._card_name_refs: Dict[Tuple[str, int], np.ndarray] = {}
        # Pending candidate (p_ema, n_ema, agree_count, first_vod_s) for initial learning & stable replacement (T-0162).
        self._card_cand_refs: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, int, Optional[float]]] = {}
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
        self._card_covered_lumas.clear()
        self._card_portrait_refs.clear()
        self._card_name_refs.clear()
        self._card_cand_refs.clear()
        for tracker in self.players.values():
            tracker.reset_game(game_index=self.game_index)

    def count_unresolved_cooldowns(self) -> int:
        """Count cooldown cycles observed on-cooldown >=2 frames that never resolved to a SPELL_USED row (T-0118)."""
        return sum(
            tr.unresolved_cooldown_count + (1 if tr.has_open_unresolved_cooldown else 0)
            for tr in self.players.values()
        )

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

    @staticmethod
    def _card_identity_crops(
        frame_bgr: np.ndarray,
        side: str,
        px1: int,
        py1: int,
        px2: int,
        py2: int,
        sx1: int,
        sy1: int,
        sx2: int,
        sy2: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract a player card's own portrait crop and name-strip crop (T-0143)."""
        h, w = frame_bgr.shape[:2]
        cy = (sy1 + sy2) // 2
        r = max(14, (sy2 - sy1) // 2)
        cx = (px2 + sx1) // 2 if side == "blue" else (sx2 + px1) // 2
        p_crop = frame_bgr[max(0, cy - r) : min(h, cy + r), max(0, cx - r) : min(w, cx + r)]
        ny2 = max(1, py1 - 2)
        ny1 = max(0, ny2 - 22)
        nx1, nx2 = (max(0, px1), min(w, sx2)) if side == "blue" else (max(0, sx1), min(w, px2))
        n_crop = frame_bgr[ny1:ny2, nx1:nx2]
        return (p_crop, n_crop)

    @staticmethod
    def _norm_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size == 0 or b.size == 0 or a.shape != b.shape:
            return 0.0
        af = a.astype(np.float32).ravel()
        bf = b.astype(np.float32).ravel()
        af = af - float(af.mean())
        bf = bf - float(bf.mean())
        denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
        return float(np.dot(af, bf) / denom) if denom > 1e-6 else 0.0

    def _advance_card_candidate(
        self,
        key: Tuple[str, int],
        p_crop: np.ndarray,
        n_gray: np.ndarray,
        vod_time_s: Optional[float],
        *,
        min_frames: int = 4,
        min_span_s: float = 3.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Accumulate agreeing live frames for a card reference; return (p_ref, n_ref) once stable (T-0162)."""
        p_f = p_crop.astype(np.float32)
        n_f = n_gray.astype(np.float32)
        cand = self._card_cand_refs.get(key)
        if cand is not None:
            cp, cn, cnt, first_t = cand
            if self._norm_corr(p_f, cp) >= 0.72 and self._norm_corr(n_f, cn) >= 0.72:
                cp_next = 0.75 * cp + 0.25 * p_f
                cn_next = 0.75 * cn + 0.25 * n_f
                cnt_next = cnt + 1
                span_ok = (vod_time_s is None or first_t is None) or ((vod_time_s - first_t) >= min_span_s - 1e-6)
                if cnt_next >= min_frames and span_ok:
                    self._card_cand_refs.pop(key, None)
                    return (cp_next, cn_next)
                self._card_cand_refs[key] = (cp_next, cn_next, cnt_next, first_t)
                return None
        self._card_cand_refs[key] = (p_f, n_f, 1, vod_time_s)
        return None

    def _card_identity_visible(
        self,
        frame_bgr: np.ndarray,
        side: str,
        slot: int,
        px1: int,
        py1: int,
        px2: int,
        py2: int,
        sx1: int,
        sy1: int,
        sx2: int,
        sy2: int,
        *,
        can_learn_ref: bool,
        vod_time_s: Optional[float] = None,
    ) -> bool:
        """Return True only when this card's own portrait or name strip is recognised as visible (T-0143, T-0162)."""
        p_crop, n_crop = self._card_identity_crops(frame_bgr, side, px1, py1, px2, py2, sx1, sy1, sx2, sy2)
        if p_crop.size == 0 or n_crop.size == 0:
            return True
        p_gray = cv2.cvtColor(p_crop, cv2.COLOR_BGR2GRAY)
        n_gray = cv2.cvtColor(n_crop, cv2.COLOR_BGR2GRAY)
        key = (side, slot)
        # Solid flat black/empty card region is never a visible player card.
        if float(p_gray.std()) < 4.5 and float(p_gray.mean()) < 22.0:
            self._card_cand_refs.pop(key, None)
            return False

        textured_live = can_learn_ref and float(p_gray.std()) >= 12.0 and float(p_gray.mean()) >= 25.0
        p_ref = self._card_portrait_refs.get(key)
        n_ref = self._card_name_refs.get(key)
        if p_ref is None or n_ref is None:
            if textured_live:
                confirmed = self._advance_card_candidate(key, p_crop, n_gray, vod_time_s)
                if confirmed is not None:
                    self._card_portrait_refs[key], self._card_name_refs[key] = confirmed
            else:
                self._card_cand_refs.pop(key, None)
            return True

        p_ncc = self._norm_corr(p_crop, p_ref)
        n_ncc = self._norm_corr(n_gray, n_ref)
        # Name strip stays visible whether alive or dead (~0.95+); portrait stays visible when alive (~0.75+).
        # Broadcast panels (Turtle spawned, Item panels, First Item Priority) and wipes drop BOTH below 0.30.
        visible = (n_ncc >= 0.55) or (p_ncc >= 0.58 and n_ncc >= 0.35)
        if visible:
            self._card_cand_refs.pop(key, None)
            if can_learn_ref and p_ncc >= 0.70 and n_ncc >= 0.70:
                self._card_portrait_refs[key] = 0.90 * p_ref + 0.10 * p_crop.astype(np.float32)
                self._card_name_refs[key] = 0.90 * n_ref + 0.10 * n_gray.astype(np.float32)
            return True

        # Card does not match current reference: if it looks like a genuine live card and stays stable
        # for several agreeing frames/seconds, replace a poisoned initial reference rather than staying stuck (T-0162).
        if textured_live:
            confirmed = self._advance_card_candidate(key, p_crop, n_gray, vod_time_s)
            if confirmed is not None:
                self._card_portrait_refs[key], self._card_name_refs[key] = confirmed
                return True
        else:
            self._card_cand_refs.pop(key, None)
        return False

    def _card_surround_occluded(self, frame_bgr: np.ndarray, side: str, slot: int, sx1: int, sy1: int, sx2: int, sy2: int) -> bool:
        """Fallback flat-black cover check before per-card portrait/name references are established."""
        h, w = frame_bgr.shape[:2]
        band_x1 = max(0, sx2 + 4) if side == "blue" else max(0, sx1 - 44)
        band_x2 = min(w, sx2 + 44) if side == "blue" else max(1, sx1 - 4)
        band = frame_bgr[max(0, sy1 - 8) : min(h, sy2 + 8), band_x1:band_x2]
        if band.size == 0:
            return False
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        return float(gray.std()) < 3.5 and float(gray.mean()) < 22.0

    def read_frame_slots(
        self,
        frame_bgr: np.ndarray,
        *,
        vod_time_s: Optional[float] = None,
    ) -> List[SpellSlotReading]:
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

                # Match spell icon early so we only lock card portrait/name reference on clearly live cards
                # (either green ult pip OR recognized battle spell icon, ready or on-cooldown).
                pre_match = (
                    self.matcher.match(spell_crop, on_cooldown=on_cd)
                    if self.matcher is not None
                    else SpellMatch(tracker.spell_name, None, 1.0 if tracker.spell_name else 0.0, 1.0)
                )
                can_learn_card = bool(ult_ready or pre_match.spell_name is not None)
                card_visible = self._card_identity_visible(
                    frame_bgr,
                    side,
                    slot,
                    px1,
                    py1,
                    px2,
                    py2,
                    sx1,
                    sy1,
                    sx2,
                    sy2,
                    can_learn_ref=can_learn_card,
                    vod_time_s=vod_time_s,
                )
                # Guard against solid-black cutaway/fade frames OR broadcast panels/wipes covering this card (T-0116/T-0143).
                card_covered = (not card_visible) or self._card_surround_occluded(
                    frame_bgr, side, slot, sx1, sy1, sx2, sy2
                )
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

                match = pre_match
                effective_spell = tracker.spell_name or match.spell_name
                max_cd = int(SPELLS_BY_NAME[effective_spell].base_cd_s) if effective_spell in SPELLS_BY_NAME else 120

                if not on_cd:
                    tracker._update_ready_icon(spell_crop)

                rem_cd: Optional[int] = None
                ocr_conf = 0.0
                radial_frac: Optional[float] = None
                if on_cd:
                    if self.matcher is not None and effective_spell is not None:
                        radial_frac = self.matcher.estimate_remaining_fraction(
                            spell_crop,
                            effective_spell,
                            ready_gray=tracker.ready_icon_gray,
                        )
                    if self._read_line_fn is not None:
                        candidates = read_countdown_candidates(
                            spell_crop,
                            self._read_line_fn,
                            max_cd_s=max_cd,
                        )
                        if radial_frac is not None and effective_spell in SPELLS_BY_NAME:
                            # The sweep angle measures remaining/base directly; pick the candidate
                            # closest to it and reject all when none lands within tolerance (T-0118).
                            base_cd = SPELLS_BY_NAME[effective_spell].base_cd_s
                            best_dist = _RADIAL_COUNTDOWN_TOL
                            for value, conf, _full in candidates:
                                dist = abs(value / base_cd - radial_frac)
                                if dist <= best_dist:
                                    best_dist = dist
                                    rem_cd = value
                                    ocr_conf = conf
                        else:
                            for value, conf, full in candidates:
                                if full:
                                    rem_cd = value
                                    ocr_conf = conf
                                    break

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
                        spell_margin=match.margin,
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
        sim_occluded = sum(1 for r in readings if r.occluded)
        if sim_spell_drops >= 4 or sim_ult_drops >= 4 or sim_occluded >= 5:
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

        readings = self.read_frame_slots(frame_bgr, vod_time_s=vod_time_s)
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
    vod_span: Optional[Tuple[float, float]] = None,
    start_edge_guard_s: float = 6.0,
    end_edge_guard_s: float = 4.0,
) -> int:
    """Persist `SpellEvent` rows idempotently into `vod_spell_events`, matching and enriching open casts (T-0116/T-0135/T-0153).

    When `vod_span=(lo, hi)` is provided, old rows inside the reliably observed interior of that
    window are cleared before inserting new rows (even when `events` is empty), while rows outside
    the window and true casts near an artificial mid-VOD window edge (`lo > 0` or finite `hi`) are
    preserved so overlapping windowed reruns never drop edge-clipped casts.
    """
    if vod_span is not None:
        lo, hi = float(vod_span[0]), float(vod_span[1])
        clear_lo = lo + start_edge_guard_s if lo > 0.0 else lo
        clear_hi = hi - end_edge_guard_s if math.isfinite(hi) else float("inf")
        if clear_lo < clear_hi:
            if math.isfinite(clear_hi):
                conn.execute(
                    "DELETE FROM vod_spell_events WHERE match_id = ? AND vod_time_s >= ? AND vod_time_s < ?",
                    (match_id, clear_lo, clear_hi),
                )
            else:
                conn.execute(
                    "DELETE FROM vod_spell_events WHERE match_id = ? AND vod_time_s >= ?",
                    (match_id, clear_lo),
                )
    inserted = 0
    for e in events:
        eff_hud_slot = e.hud_slot if e.hud_slot is not None else e.slot
        gidx = int(e.game_index)
        base_cd = float(SPELLS_BY_NAME[e.spell_name].base_cd_s) if e.spell_name in SPELLS_BY_NAME else 120.0

        # Deduplicate SPELL_USED across overlapping reruns / cutaways by matching (side, player, spell, ready time / open cast)
        # within the same VOD window (<= 240s apart, so separate Game 1 & Game 2 runs at the same clock never collide — G3!).
        if e.event_type == "SPELL_USED" and e.spell_name is not None:
            if e.estimated_ready_s is not None:
                existing = conn.execute(
                    """
                    SELECT spell_event_id, slot, hero
                    FROM vod_spell_events
                    WHERE match_id = ?
                      AND game_index = ?
                      AND event_type = 'SPELL_USED'
                      AND side = ?
                      AND spell_name = ?
                      AND COALESCE(hud_slot, slot) = COALESCE(?, ?)
                      AND estimated_ready_s IS NOT NULL
                      AND ABS(estimated_ready_s - ?) <= ?
                      AND ABS(vod_time_s - ?) <= 240.0
                    LIMIT 1
                    """,
                    (
                        match_id,
                        gidx,
                        e.side,
                        e.spell_name,
                        eff_hud_slot,
                        e.slot,
                        e.estimated_ready_s,
                        ready_match_tol_s,
                        e.vod_time_s,
                    ),
                ).fetchone()
                if existing is not None:
                    if (e.slot is not None and existing[1] is None) or (e.hero is not None and existing[2] is None):
                        conn.execute(
                            "UPDATE vod_spell_events SET slot = COALESCE(?, slot), hero = COALESCE(?, hero) WHERE spell_event_id = ?",
                            (e.slot, e.hero, existing[0]),
                        )
                    continue

                # T-0135: If an open cast row (estimated_ready_s IS NULL) exists for this same cooldown,
                # fill its ready time & observed_cd_s in place instead of inserting a duplicate row!
                open_row = conn.execute(
                    """
                    SELECT spell_event_id, game_clock_s, confidence
                    FROM vod_spell_events
                    WHERE match_id = ?
                      AND game_index = ?
                      AND event_type = 'SPELL_USED'
                      AND side = ?
                      AND spell_name = ?
                      AND COALESCE(hud_slot, slot) = COALESCE(?, ?)
                      AND estimated_ready_s IS NULL
                      AND game_clock_s IS NOT NULL
                      AND game_clock_s BETWEEN ? AND ?
                      AND ABS(vod_time_s - ?) <= 240.0
                    ORDER BY ABS(game_clock_s - ?) ASC
                    LIMIT 1
                    """,
                    (
                        match_id,
                        gidx,
                        e.side,
                        e.spell_name,
                        eff_hud_slot,
                        e.slot,
                        e.estimated_ready_s - base_cd - 8.0,
                        e.estimated_ready_s + 2.0,
                        e.vod_time_s,
                        e.game_clock_s if e.game_clock_s is not None else e.estimated_ready_s - base_cd,
                    ),
                ).fetchone()
                if open_row is not None:
                    open_id, open_clk, open_conf = int(open_row[0]), float(open_row[1]), open_row[2]
                    filled_obs = round(max(0.0, e.estimated_ready_s - open_clk), 2)
                    filled_conf = round(max(float(open_conf or 0.0), float(e.confidence)), 4)
                    conn.execute(
                        """
                        UPDATE vod_spell_events
                        SET observed_cd_s = ?,
                            estimated_ready_s = ?,
                            confidence = ?,
                            slot = COALESCE(?, slot),
                            hero = COALESCE(?, hero)
                        WHERE spell_event_id = ?
                        """,
                        (filled_obs, e.estimated_ready_s, filled_conf, e.slot, e.hero, open_id),
                    )
                    continue
            elif e.game_clock_s is not None:
                # Open cast with estimated_ready_s=None: skip if an existing row already covers this cooldown!
                covering = conn.execute(
                    """
                    SELECT spell_event_id, slot, hero
                    FROM vod_spell_events
                    WHERE match_id = ?
                      AND game_index = ?
                      AND event_type = 'SPELL_USED'
                      AND side = ?
                      AND spell_name = ?
                      AND COALESCE(hud_slot, slot) = COALESCE(?, ?)
                      AND ABS(vod_time_s - ?) <= 240.0
                      AND (
                          (estimated_ready_s IS NOT NULL AND ? BETWEEN (estimated_ready_s - ? - 8.0) AND (estimated_ready_s + 2.0))
                          OR (estimated_ready_s IS NULL AND game_clock_s IS NOT NULL AND ABS(game_clock_s - ?) <= 8.0)
                      )
                    LIMIT 1
                    """,
                    (
                        match_id,
                        gidx,
                        e.side,
                        e.spell_name,
                        eff_hud_slot,
                        e.slot,
                        e.vod_time_s,
                        e.game_clock_s,
                        base_cd,
                        e.game_clock_s,
                    ),
                ).fetchone()
                if covering is not None:
                    if (e.slot is not None and covering[1] is None) or (e.hero is not None and covering[2] is None):
                        conn.execute(
                            "UPDATE vod_spell_events SET slot = COALESCE(?, slot), hero = COALESCE(?, hero) WHERE spell_event_id = ?",
                            (e.slot, e.hero, covering[0]),
                        )
                    continue

        dkey = e.resolved_dedup_key()
        # If an existing row shares `dkey` but is from a different game (>240s VOD time away), disambiguate `dkey` (G3)!
        clash = conn.execute(
            "SELECT vod_time_s FROM vod_spell_events WHERE match_id = ? AND dedup_key = ?",
            (match_id, dkey),
        ).fetchone()
        if clash is not None and abs(float(clash[0]) - float(e.vod_time_s)) > 240.0:
            dkey = f"{dkey}:v{int(round(e.vod_time_s // 240.0))}"

        cur = conn.execute(
            """
            INSERT INTO vod_spell_events (
                match_id, side, slot, hud_slot, hero, spell_name, event_type,
                vod_time_s, game_clock_s, t_cast_s, t_cast_min_s, t_cast_max_s,
                observed_cd_s, estimated_ready_s, cooldown_source, confidence, game_index, dedup_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, dedup_key) DO UPDATE SET
                slot = COALESCE(excluded.slot, vod_spell_events.slot),
                hero = COALESCE(excluded.hero, vod_spell_events.hero),
                observed_cd_s = COALESCE(vod_spell_events.observed_cd_s, excluded.observed_cd_s),
                estimated_ready_s = COALESCE(vod_spell_events.estimated_ready_s, excluded.estimated_ready_s),
                confidence = CASE
                    WHEN excluded.confidence IS NOT NULL AND (vod_spell_events.confidence IS NULL OR excluded.confidence > vod_spell_events.confidence)
                    THEN excluded.confidence
                    ELSE vod_spell_events.confidence
                END
            WHERE (
                (excluded.slot IS NOT NULL AND vod_spell_events.slot IS NULL)
                OR (excluded.hero IS NOT NULL AND vod_spell_events.hero IS NULL)
                OR (excluded.estimated_ready_s IS NOT NULL AND vod_spell_events.estimated_ready_s IS NULL)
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
                gidx,
                dkey,
            ),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted
