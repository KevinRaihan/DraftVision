"""Draft-constrained 10-hero minimap tracker, 18-turret watcher, and spatial analytics (T-0092)."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from draftvision.catalog.sync import safe_slug
from draftvision.events import VodEvent
from draftvision.ocr.hud import vod_time_to_frame_key
from draftvision.profiles import LayoutProfile

GAMEPLAY_SCENES = frozenset({"IN_GAME", "SCOREBOARD"})


@dataclass(frozen=True)
class TurretAnchor:
    turret_id: str
    owner_side: str  # 'blue' | 'red'
    lane: str        # 'top' | 'mid' | 'bot'
    tier: str        # 'outer' | 'inner' | 'inhib'
    x: float         # normalized [0, 1] inside full 336x338 minimap
    y: float

    @property
    def taker_side(self) -> str:
        return "red" if self.owner_side == "blue" else "blue"


# Verified pixel anchors on 336x338 Land of Dawn minimap (M6 World & MPL ID S16).
TURRET_ANCHORS: Tuple[TurretAnchor, ...] = (
    # Blue 9 turrets (bottom-left base)
    TurretAnchor("blue_top_outer", "blue", "top", "outer", 0.036, 0.256),
    TurretAnchor("blue_top_inner", "blue", "top", "inner", 0.042, 0.489),
    TurretAnchor("blue_top_inhib", "blue", "top", "inhib", 0.042, 0.742),
    TurretAnchor("blue_mid_outer", "blue", "mid", "outer", 0.380, 0.590),
    TurretAnchor("blue_mid_inner", "blue", "mid", "inner", 0.279, 0.696),
    TurretAnchor("blue_mid_inhib", "blue", "mid", "inhib", 0.193, 0.794),
    TurretAnchor("blue_bot_outer", "blue", "bot", "outer", 0.727, 0.962),
    TurretAnchor("blue_bot_inner", "blue", "bot", "inner", 0.442, 0.962),
    TurretAnchor("blue_bot_inhib", "blue", "bot", "inhib", 0.254, 0.949),
    # Red 9 turrets (top-right base)
    TurretAnchor("red_top_outer", "red", "top", "outer", 0.252, 0.065),
    TurretAnchor("red_top_inner", "red", "top", "inner", 0.542, 0.064),
    TurretAnchor("red_top_inhib", "red", "top", "inhib", 0.725, 0.068),
    TurretAnchor("red_mid_outer", "red", "mid", "outer", 0.601, 0.431),
    TurretAnchor("red_mid_inner", "red", "mid", "inner", 0.708, 0.318),
    TurretAnchor("red_mid_inhib", "red", "mid", "inhib", 0.790, 0.215),
    TurretAnchor("red_bot_outer", "red", "bot", "outer", 0.944, 0.726),
    TurretAnchor("red_bot_inner", "red", "bot", "inner", 0.944, 0.544),
    TurretAnchor("red_bot_inhib", "red", "bot", "inhib", 0.938, 0.276),
)


@dataclass(frozen=True)
class MinimapTrackPoint:
    frame_idx: int
    vod_time_s: float
    game_clock_s: Optional[float]
    side: str
    slot: int
    hero: Optional[str]
    x: Optional[float]
    y: Optional[float]
    visibility: str  # 'visible' | 'fog_last_seen' | 'dead' | 'occluded' | 'unknown'
    last_seen_clock_s: Optional[float]
    confidence: Optional[float]
    zone: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def classify_map_zone(x: float, y: float) -> str:
    """Classify a normalized `(x, y)` Land of Dawn coordinate into a strategic zone."""
    # Bases (corners)
    if x <= 0.22 and y >= 0.78:
        return "blue_base"
    if x >= 0.78 and y <= 0.22:
        return "red_base"
    # Objective pits (upper-left & lower-right river basins)
    if math.hypot(x - 0.35, y - 0.33) <= 0.11:
        return "turtle_pit"
    if math.hypot(x - 0.65, y - 0.67) <= 0.11:
        return "lord_pit"
    # Outer lanes
    if x <= 0.14 or y <= 0.14:
        return "top_lane"
    if x >= 0.86 or y >= 0.86:
        return "bot_lane"
    # Mid lane diagonal (x + y ~ 1.0)
    if abs((x + y) - 1.0) <= 0.11:
        return "mid_lane"
    # River diagonal (x - y ~ 0.0)
    if abs(x - y) <= 0.11:
        return "river"
    # Jungles split by river diagonal (blue bottom-left: y > x, red top-right: x > y)
    return "blue_jungle" if y > x else "red_jungle"


def detect_turret_standing(
    minimap_bgr: np.ndarray,
    anchor: TurretAnchor,
    *,
    game_clock_s: Optional[float] = None,
    patch_radius_px: int = 9,
    min_color_frac: float = 0.06,
) -> Tuple[bool, float]:
    """Return `(is_standing, color_frac)` for one of the 18 canonical Land of Dawn turrets."""
    h, w = minimap_bgr.shape[:2]
    cx = int(round(anchor.x * w))
    cy = int(round(anchor.y * h))
    x1, y1 = max(0, cx - patch_radius_px), max(0, cy - patch_radius_px)
    x2, y2 = min(w, cx + patch_radius_px + 1), min(h, cy + patch_radius_px + 1)
    patch = minimap_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return (False, 0.0)

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if anchor.owner_side == "blue":
        team_mask = (hue >= 92) & (hue <= 115) & (sat >= 115) & (val >= 115)
    else:
        team_mask = ((hue <= 10) | (hue >= 165)) & (sat >= 115) & (val >= 115)

    # Outer turrets wear a bright gold energy shield for the first 5 minutes (< 320s).
    if anchor.tier == "outer" and (game_clock_s is None or game_clock_s < 320.0):
        gold_mask = (hue >= 16) & (hue <= 34) & (sat >= 110) & (val >= 135)
        mask = team_mask | gold_mask
    else:
        mask = team_mask

    frac = float(mask.mean())
    return (frac >= min_color_frac, round(frac, 4))


def _patch_clear_terrain_frac(
    minimap_bgr: np.ndarray,
    anchor: TurretAnchor,
    *,
    patch_radius_px: int = 9,
) -> float:
    """Measure the fraction of a turret patch that shows clear, unobstructed minimap lane terrain (T-0142).

    When a hero icon, skill effect, ping, or minion cluster sits on top of a standing turret,
    both the turret's team color AND the clear lane terrain fraction drop near zero.
    A genuinely destroyed turret exposes plain low-saturation, mid-brightness lane terrain.
    """
    h, w = minimap_bgr.shape[:2]
    cx = int(round(anchor.x * w))
    cy = int(round(anchor.y * h))
    x1, y1 = max(0, cx - patch_radius_px), max(0, cy - patch_radius_px)
    x2, y2 = min(w, cx + patch_radius_px + 1), min(h, cy + patch_radius_px + 1)
    patch = minimap_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    clear = (hsv[:, :, 1] < 115) & (hsv[:, :, 2] < 175) & (hsv[:, :, 2] > 25)
    return round(float(clear.mean()), 4)


class TurretWatcher:
    """Watches all 18 Land of Dawn turrets with 3-state tracking (`unknown` / `standing` / `destroyed`) (T-0127/T-0142)."""

    def __init__(
        self,
        *,
        anchors: Sequence[TurretAnchor] = TURRET_ANCHORS,
        destroy_confirm_frames: int = 4,
        alive_confirm_frames: int = 3,
        min_clear_terrain_frac: float = 0.50,
    ) -> None:
        self.anchors = tuple(anchors)
        self.destroy_confirm_frames = max(1, destroy_confirm_frames)
        self.alive_confirm_frames = max(1, alive_confirm_frames)
        self.min_clear_terrain_frac = min_clear_terrain_frac
        # Explicit state per turret: 'unknown' | 'standing' | 'destroyed' | 'destroyed_prior'.
        self.state: Dict[str, str] = {a.turret_id: "unknown" for a in self.anchors}
        self.alive: Dict[str, bool] = {a.turret_id: True for a in self.anchors}
        self._seen_alive: Dict[str, bool] = {a.turret_id: False for a in self.anchors}
        self._alive_streak: Dict[str, int] = {a.turret_id: 0 for a in self.anchors}
        self._missing_streak: Dict[str, int] = {a.turret_id: 0 for a in self.anchors}
        self._standing_fracs: Dict[str, List[float]] = {a.turret_id: [] for a in self.anchors}
        self._missing_clear_fracs: Dict[str, List[float]] = {a.turret_id: [] for a in self.anchors}
        self.events: List[VodEvent] = []

    def seed_side_alive(self, owner_side: str) -> None:
        """Mark still-unknown turrets on `owner_side` as standing when HUD proves 0 turrets have fallen (T-0151)."""
        for a in self.anchors:
            if a.owner_side == owner_side and self.state[a.turret_id] == "unknown":
                self._seen_alive[a.turret_id] = True
                self.state[a.turret_id] = "standing"
                self.alive[a.turret_id] = True

    def standing_count(self, owner_side: str) -> int:
        return sum(1 for a in self.anchors if a.owner_side == owner_side and self.state[a.turret_id] == "standing")

    def unknown_count(self, owner_side: str) -> int:
        return sum(1 for a in self.anchors if a.owner_side == owner_side and self.state[a.turret_id] == "unknown")

    def destroyed_count(self, owner_side: str) -> int:
        return sum(
            1
            for a in self.anchors
            if a.owner_side == owner_side and self.state[a.turret_id] in ("destroyed", "destroyed_prior")
        )

    def update(
        self,
        minimap_bgr: np.ndarray,
        *,
        scene: str,
        is_valid: bool,
        vod_time_s: float,
        game_clock_s: Optional[float],
        hero_positions: Sequence[Tuple[float, float]] = (),
    ) -> List[VodEvent]:
        """Inspect all 18 turret anchors; require multi-frame alive confirmation and clear-terrain confirmation on loss."""
        if not is_valid or scene not in GAMEPLAY_SCENES or minimap_bgr is None or minimap_bgr.size == 0:
            return []

        emitted: List[VodEvent] = []
        for anchor in self.anchors:
            tid = anchor.turret_id
            if self.state[tid] in ("destroyed", "destroyed_prior"):
                continue
            # If a hero minimap icon is sitting on or near the turret, hold state rather than falsely toggling it.
            if any(math.hypot(hx - anchor.x, hy - anchor.y) <= 0.085 for hx, hy in hero_positions):
                continue

            is_up, frac = detect_turret_standing(minimap_bgr, anchor, game_clock_s=game_clock_s)
            if is_up:
                self._alive_streak[tid] += 1
                self._missing_streak[tid] = 0
                self._missing_clear_fracs[tid].clear()
                self._standing_fracs[tid].append(frac)
                if len(self._standing_fracs[tid]) > 20:
                    self._standing_fracs[tid].pop(0)
                if self._alive_streak[tid] >= self.alive_confirm_frames:
                    self._seen_alive[tid] = True
                    self.state[tid] = "standing"
                    self.alive[tid] = True
                continue

            self._alive_streak[tid] = 0
            if self.state[tid] in ("destroyed", "destroyed_prior"):
                continue

            # T-0142: When the turret color disappears, verify clear unobstructed lane terrain is visible
            # (not a hero icon, ping, or spell animation covering a still-standing turret!).
            clear_frac = _patch_clear_terrain_frac(minimap_bgr, anchor)
            if clear_frac < self.min_clear_terrain_frac:
                continue

            self._missing_streak[tid] += 1
            self._missing_clear_fracs[tid].append(clear_frac)
            if not self._seen_alive[tid]:
                # Never confirmed alive in this window -> after `destroy_confirm_frames`, classify as
                # already destroyed prior to this clip (accurate standing_count, ZERO fabricated events!).
                if self._missing_streak[tid] >= self.destroy_confirm_frames:
                    self.state[tid] = "destroyed_prior"
                    self.alive[tid] = False
                continue

            if self._missing_streak[tid] >= self.destroy_confirm_frames:
                self.state[tid] = "destroyed"
                self.alive[tid] = False
                # Real reading-derived confidence (no fixed 1.0 or 0.75 floor, ADR-0007 / T-0142).
                standing_base = float(np.median(self._standing_fracs[tid])) if self._standing_fracs[tid] else 0.12
                drop_ratio = max(0.0, min(1.0, 1.0 - (frac / max(standing_base, 1e-6))))
                clear_mean = float(np.mean(self._missing_clear_fracs[tid][-self.destroy_confirm_frames :]))
                standing_strength = 0.5 + 0.5 * min(1.0, standing_base)
                conf = round(max(0.0, min(0.99, clear_mean * drop_ratio * standing_strength)), 4)
                ev = VodEvent(
                    event_type="TURRET_DESTROYED",
                    game_clock_s=game_clock_s,
                    vod_time_s=vod_time_s,
                    side=anchor.taker_side,
                    confidence=conf,
                    dedup_key=f"turret_destroyed:{tid}",
                    payload={
                        "turret_id": tid,
                        "owner_side": anchor.owner_side,
                        "taker_side": anchor.taker_side,
                        "lane": anchor.lane,
                        "tier": anchor.tier,
                        "side_role": "taker",
                    },
                )
                self.events.append(ev)
                emitted.append(ev)
        return emitted


class _HeroKalman2D:
    """Lightweight constant-velocity 2D Kalman filter in normalized `[0, 1]` minimap coordinates."""

    def __init__(self, *, process_var: float = 0.002, meas_var: float = 0.0005) -> None:
        self.x: Optional[np.ndarray] = None  # [px, py, vx, vy]
        self.P: np.ndarray = np.eye(4, dtype=np.float64) * 0.05
        self.q = process_var
        self.r = meas_var
        self.last_t: Optional[float] = None

    def predict(self, t_s: float) -> Optional[Tuple[float, float]]:
        if self.x is None:
            return None
        dt = max(0.0, min(5.0, t_s - (self.last_t if self.last_t is not None else t_s)))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.85, 0.0],
                [0.0, 0.0, 0.0, 0.85],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.x[0] = float(np.clip(self.x[0], 0.0, 1.0))
        self.x[1] = float(np.clip(self.x[1], 0.0, 1.0))
        self.P = F @ self.P @ F.T + np.eye(4, dtype=np.float64) * (self.q * max(0.25, dt))
        return (float(self.x[0]), float(self.x[1]))

    def update(self, meas_x: float, meas_y: float, t_s: float) -> Tuple[float, float]:
        if self.x is None:
            self.x = np.array([meas_x, meas_y, 0.0, 0.0], dtype=np.float64)
            self.P = np.eye(4, dtype=np.float64) * 0.01
            self.last_t = t_s
            return (meas_x, meas_y)
        self.predict(t_s)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        z = np.array([meas_x, meas_y], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * self.r
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[0] = float(np.clip(self.x[0], 0.0, 1.0))
        self.x[1] = float(np.clip(self.x[1], 0.0, 1.0))
        self.P = (np.eye(4, dtype=np.float64) - K @ H) @ self.P
        self.last_t = t_s
        return (float(self.x[0]), float(self.x[1]))


DEFAULT_HUD_PORTRAIT_ROIS = {
    "blue_portraits": (0.0073, 0.3333, 0.0271, 0.3815),
    "red_portraits": (0.9656, 0.3333, 0.0271, 0.3815),
}


def get_hud_portrait_boxes(
    profile: LayoutProfile,
    frame_w: int,
    frame_h: int,
) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Return 5 per-player circular HUD portrait pixel boxes per side."""
    from draftvision.detectors.spells import extract_slot_boxes
    from draftvision.profiles import ROI

    hud_cards = profile.groups.get("hud_cards") or {}
    out: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for key, fallback in DEFAULT_HUD_PORTRAIT_ROIS.items():
        roi = hud_cards.get(key) or ROI(*fallback)
        out[key] = extract_slot_boxes(roi, frame_w, frame_h, n_slots=5)
    return out


def inspect_hud_portraits(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
) -> Tuple[Set[Tuple[str, int]], Dict[Tuple[str, int], np.ndarray]]:
    """Detect dead HUD slots and extract clean alive skin-exact portrait crops from live side strips.

    Returns `(dead_hud_slots, alive_portraits)`. Guards against blank/synthetic frames or globally
    dimmed transitions so missing HUD strips never mark all players dead or overwrite base templates.
    """
    h, w = frame_bgr.shape[:2]
    boxes = get_hud_portrait_boxes(profile, w, h)
    dead_slots: Set[Tuple[str, int]] = set()
    alive_portraits: Dict[Tuple[str, int], np.ndarray] = {}
    non_blank_cards = 0

    for side in ("blue", "red"):
        for slot, (x1, y1, x2, y2) in enumerate(boxes[f"{side}_portraits"]):
            port = frame_bgr[y1:y2, x1:x2]
            if port.size == 0 or port.shape[0] < 16 or port.shape[1] < 16:
                continue
            gray = cv2.cvtColor(port, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 8.0 and float(gray.mean()) < 15.0:
                continue
            non_blank_cards += 1

            hsv = cv2.cvtColor(port, cv2.COLOR_BGR2HSV)
            ch, cw = port.shape[:2]
            c_hsv = hsv[int(ch * 0.2) : int(ch * 0.8), int(cw * 0.2) : int(cw * 0.8)]
            v_mean = float(c_hsv[:, :, 2].mean())
            red_timer = float(
                (((c_hsv[:, :, 0] <= 10) | (c_hsv[:, :, 0] >= 165)) & (c_hsv[:, :, 1] >= 120) & (c_hsv[:, :, 2] >= 80)).mean()
            )

            hp_y1 = min(h, y2 + 4)
            hp_y2 = min(h, y2 + 14)
            hp_green = 0.0
            if hp_y2 > hp_y1:
                hp_hsv = cv2.cvtColor(frame_bgr[hp_y1:hp_y2, x1:x2], cv2.COLOR_BGR2HSV)
                hp_green = float(
                    ((hp_hsv[:, :, 0] >= 35) & (hp_hsv[:, :, 0] <= 85) & (hp_hsv[:, :, 1] >= 100) & (hp_hsv[:, :, 2] >= 90)).mean()
                )

            is_dead = (hp_green < 0.03) and (v_mean < 92.0) and (red_timer > 0.04 or v_mean < 65.0)
            if is_dead:
                dead_slots.add((side, slot))
            elif hp_green >= 0.05 and v_mean >= 45.0 and float(gray.std()) >= 12.0:
                # Keep full 52x52 circular portrait (pad=0 matches 34px minimap icon scale exactly;
                # inner radius=0.36*icon_size mask trims out outer ring and level badge).
                alive_portraits[(side, slot)] = port.copy()

    # Global fade guard: if all 10 cards appear dead simultaneously or no live HUD cards exist, suppress death flags.
    if non_blank_cards < 4 or len(dead_slots) >= 8:
        return (set(), {})
    return (dead_slots, alive_portraits)


class MinimapHeroTracker:
    """Draft-constrained 5v5 circular hero minimap tracker with Kalman + Hungarian assignment."""

    def __init__(
        self,
        profile: LayoutProfile,
        heroes_dir: Path | str,
        *,
        blue_heroes: Sequence[Optional[str]] = (),
        red_heroes: Sequence[Optional[str]] = (),
        icon_size: int = 34,
        min_match_score: float = 0.72,
        min_ring_frac: float = 0.05,
        unringed_override_score: float = 0.84,
        turret_destroy_frames: int = 4,
        use_hud_portraits: bool = True,
        auto_detect_hud_deaths: bool = True,
    ) -> None:
        self.profile = profile
        self.heroes_dir = Path(heroes_dir)
        self.icon_size = icon_size
        self.min_match_score = min_match_score
        self.min_ring_frac = min_ring_frac
        self.unringed_override_score = unringed_override_score
        self.use_hud_portraits = use_hud_portraits
        self.auto_detect_hud_deaths = auto_detect_hud_deaths

        self.roster: Dict[Tuple[str, int], Optional[str]] = {}
        for slot in range(5):
            self.roster[("blue", slot)] = blue_heroes[slot] if slot < len(blue_heroes) else None
            self.roster[("red", slot)] = red_heroes[slot] if slot < len(red_heroes) else None

        yy, xx = np.ogrid[:icon_size, :icon_size]
        center = (icon_size - 1) / 2.0
        circ = (((xx - center) ** 2 + (yy - center) ** 2) <= (icon_size * 0.42) ** 2).astype(np.uint8) * 255
        self._mask3 = cv2.merge([circ, circ, circ])
        hud_circ = (((xx - center) ** 2 + (yy - center) ** 2) <= (icon_size * 0.36) ** 2).astype(np.uint8) * 255
        self._hud_mask3 = cv2.merge([hud_circ, hud_circ, hud_circ])

        self._templates: Dict[Tuple[str, int], np.ndarray] = {}
        self._hud_templates: Dict[Tuple[str, int], np.ndarray] = {}
        self._hud_template_samples: Dict[Tuple[str, int], List[np.ndarray]] = {}
        for key, hero in self.roster.items():
            if not hero:
                continue
            path = self.heroes_dir / f"{safe_slug(hero)}.png"
            if not path.exists():
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is not None:
                self._templates[key] = cv2.resize(img, (icon_size, icon_size), interpolation=cv2.INTER_AREA)

        self._kalman: Dict[Tuple[str, int], _HeroKalman2D] = {
            (side, slot): _HeroKalman2D() for side in ("blue", "red") for slot in range(5)
        }
        self._last_seen: Dict[Tuple[str, int], Tuple[float, float, float]] = {}
        self._visible_counts: Counter = Counter()
        self._pit_history: List[Tuple[float, str, Tuple[float, float]]] = []
        self.turrets = TurretWatcher(destroy_confirm_frames=turret_destroy_frames)

    def objective_pit_history(self) -> List[Tuple[float, str, Tuple[float, float]]]:
        """Observed `(game_clock_s, kind, (x, y))` of turtle/lord icons read from the minimap."""
        return list(self._pit_history)

    def unseen_heroes(self) -> List[str]:
        """Roster heroes with zero visible minimap sightings in this run (T-0128)."""
        out = []
        for (side, slot), hero in sorted(self.roster.items()):
            if hero and self._visible_counts[(side, slot)] == 0:
                out.append(hero)
        return out

    def _observe_objective_pits(self, mm: np.ndarray, game_clock_s: float) -> None:
        """Record which river pit shows a turtle or lord icon this frame (T-0128)."""
        hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mh, mw = mm.shape[:2]
        r = max(6, int(0.09 * min(mh, mw)))
        bands = {
            "lord": (s >= 80) & (v >= 120) & (h >= 116) & (h <= 160),
            "turtle": (s >= 120) & (v >= 150) & (h >= 15) & (h <= 35),
        }
        thresholds = {"lord": 40, "turtle": 20}
        for kind, mask in bands.items():
            best = None
            for px, py in ((0.35, 0.33), (0.65, 0.67)):
                cx, cy = int(px * mw), int(py * mh)
                win = mask[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
                count = int(win.sum())
                if count < thresholds[kind]:
                    continue
                ys, xs = np.nonzero(win)
                fx = (max(0, cx - r) + xs.mean()) / mw
                fy = (max(0, cy - r) + ys.mean()) / mh
                if best is None or count > best[0]:
                    best = (count, (round(float(fx), 4), round(float(fy), 4)))
            if best is not None:
                last = self._pit_history[-1] if self._pit_history else None
                if last is not None and last[1] == kind and abs(last[0] - game_clock_s) < 1.0:
                    continue
                self._pit_history.append((game_clock_s, kind, best[1]))

    def _register_hud_portraits(
        self,
        alive_portraits: Dict[Tuple[str, int], np.ndarray],
        *,
        slot_map=None,
    ) -> None:
        """Build skin-exact in-match minimap templates from the alive HUD side-strip portraits.

        Templates come from the HUD cards of the same game (T-0128): broadcast portraits are the
        truth for this match, so a single catalog agreement per named side suffices to confirm the
        roster is not swapped; sides without roster names adopt portraits unconditionally and
        report slots without hero names.
        """
        use_map = slot_map is not None and slot_map.resolved_count() > 0

        allowed_sides: Set[str] = set()
        for side in ("blue", "red"):
            side_ports = [
                cv2.resize(crop, (self.icon_size, self.icon_size), interpolation=cv2.INTER_AREA)
                for (s_name, _), crop in alive_portraits.items()
                if s_name == side
            ]
            if len(side_ports) < 2:
                continue
            explicit_tmpls = [self._templates[(side, s)] for s in range(5) if (side, s) in self._templates]
            if not explicit_tmpls:
                allowed_sides.add(side)
                continue
            agreed = 0
            for tmpl in explicit_tmpls:
                best_pair = max(
                    (
                        float(cv2.matchTemplate(port, tmpl, cv2.TM_CCOEFF_NORMED, mask=self._hud_mask3)[0, 0]),
                        1.0 - float(cv2.matchTemplate(port, tmpl, cv2.TM_SQDIFF_NORMED, mask=self._hud_mask3)[0, 0]),
                    )
                    for port in side_ports
                )
                if (
                    np.isfinite(best_pair[0])
                    and np.isfinite(best_pair[1])
                    and best_pair[0] >= 0.42
                    and best_pair[1] >= 0.50
                ):
                    agreed += 1
            if agreed >= 1:
                allowed_sides.add(side)

        for (side, hud_slot), crop in alive_portraits.items():
            if side not in allowed_sides:
                continue
            if use_map:
                c_slot = slot_map.canonical_slot(side, hud_slot)
                if c_slot is None:
                    continue
                key = (side, c_slot)
            else:
                key = (side, hud_slot)
            samples = self._hud_template_samples.setdefault(key, [])
            if len(samples) >= 3:
                continue
            resized = cv2.resize(crop, (self.icon_size, self.icon_size), interpolation=cv2.INTER_AREA)
            samples.append(resized)
            if len(samples) == 1:
                self._hud_templates[key] = resized
            else:
                self._hud_templates[key] = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)

    def _extract_minimap(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.profile.get("spatial", "minimap").to_pixels(w, h)
        return frame_bgr[y1:y2, x1:x2]

    def _ring_fraction(self, ring_mask: np.ndarray, cx: int, cy: int) -> float:
        h, w = ring_mask.shape[:2]
        r_in = max(4, int(round(self.icon_size * 0.44)))
        r_out = max(r_in + 3, int(round(self.icon_size * 0.65)))
        y0, y1 = max(0, cy - r_out), min(h, cy + r_out + 1)
        x0, x1 = max(0, cx - r_out), min(w, cx + r_out + 1)
        gy, gx = np.ogrid[y0:y1, x0:x1]
        rr2 = (gx - cx) ** 2 + (gy - cy) ** 2
        ann = (rr2 >= r_in * r_in) & (rr2 <= r_out * r_out)
        if not ann.any():
            return 0.0
        return float(ring_mask[y0:y1, x0:x1][ann].mean())

    def _detect_side_candidates(
        self,
        minimap_bgr: np.ndarray,
        side: str,
        ring_mask: np.ndarray,
        opp_ring_mask: np.ndarray,
        own_hi_ring_mask: np.ndarray,
        alive_slots: List[int],
        t_s: float,
    ) -> Dict[int, Tuple[float, float, float]]:
        """Detect top candidate peaks per hero and assign 1-to-1 via Hungarian matching."""
        h, w = minimap_bgr.shape[:2]
        if h < self.icon_size or w < self.icon_size or not alive_slots:
            return {}

        # Extract up to 2 well-separated peaks per hero template to build a global candidate pool.
        raw_peaks: List[Tuple[int, int, float]] = []
        response_maps: Dict[int, np.ndarray] = {}
        for slot in alive_slots:
            base_tmpl = self._templates.get((side, slot))
            hud_tmpl = self._hud_templates.get((side, slot))
            if base_tmpl is None and hud_tmpl is None:
                continue
            res: Optional[np.ndarray] = None
            if hud_tmpl is not None:
                res_hud = cv2.matchTemplate(minimap_bgr, hud_tmpl, cv2.TM_CCOEFF_NORMED, mask=self._hud_mask3)
                res_hud = np.nan_to_num(res_hud, nan=-1.0, posinf=-1.0, neginf=-1.0)
                res = res_hud
            if base_tmpl is not None:
                res_base = cv2.matchTemplate(minimap_bgr, base_tmpl, cv2.TM_CCOEFF_NORMED, mask=self._mask3)
                res_base = np.nan_to_num(res_base, nan=-1.0, posinf=-1.0, neginf=-1.0)
                res = res_base if res is None else np.maximum(res, res_base)
            assert res is not None
            response_maps[slot] = res
            work = res.copy()
            for _ in range(2):
                _, max_v, _, max_loc = cv2.minMaxLoc(work)
                if max_v < self.min_match_score * 0.85:
                    break
                cx = max_loc[0] + self.icon_size // 2
                cy = max_loc[1] + self.icon_size // 2
                raw_peaks.append((cx, cy, float(max_v)))
                # Suppress neighborhood around peak
                py1 = max(0, max_loc[1] - self.icon_size // 2)
                py2 = min(work.shape[0], max_loc[1] + self.icon_size // 2 + 1)
                px1 = max(0, max_loc[0] - self.icon_size // 2)
                px2 = min(work.shape[1], max_loc[0] + self.icon_size // 2 + 1)
                work[py1:py2, px1:px2] = -1.0

        # Merge duplicate candidate positions within 10px.
        candidates: List[Tuple[int, int]] = []
        for cx, cy, _ in sorted(raw_peaks, key=lambda p: -p[2]):
            if all(math.hypot(cx - ox, cy - oy) > 10.0 for ox, oy in candidates):
                candidates.append((cx, cy))

        active_slots = [s for s in alive_slots if s in response_maps]
        if not active_slots or not candidates:
            return {}

        # Build Hungarian cost matrix: rows = heroes, cols = spatial candidates.
        n_rows, n_cols = len(active_slots), len(candidates)
        cost = np.full((n_rows, n_cols), 10.0, dtype=np.float64)
        raw_scores = np.zeros((n_rows, n_cols), dtype=np.float64)
        valid_cell = np.zeros((n_rows, n_cols), dtype=bool)
        half = self.icon_size // 2

        for r_i, slot in enumerate(active_slots):
            res = response_maps[slot]
            hud_tmpl = self._hud_templates.get((side, slot))
            base_tmpl = self._templates.get((side, slot))
            pred = self._kalman[(side, slot)].predict(t_s)
            for c_i, (cx, cy) in enumerate(candidates):
                lx = max(0, min(res.shape[1] - 1, cx - half))
                ly = max(0, min(res.shape[0] - 1, cy - half))
                sc = float(res[ly, lx])
                if sc < self.min_match_score:
                    continue
                ring = self._ring_fraction(ring_mask, cx, cy)
                opp_ring = self._ring_fraction(opp_ring_mask, cx, cy)
                # T-0127: Never match an icon wearing the opposite team's ring (blocks swapped-side matches).
                if opp_ring >= 0.06 and ring < opp_ring * 1.25:
                    continue
                if ring < self.min_ring_frac and not (sc >= self.unringed_override_score and opp_ring < 0.05):
                    continue
                # T-0127: Color/brightness SQDIFF + contrast gate eliminates murky terrain phantoms.
                patch = minimap_bgr[ly : ly + self.icon_size, lx : lx + self.icon_size]
                if patch.shape[:2] != (self.icon_size, self.icon_size):
                    continue
                sq_best = 0.0
                if hud_tmpl is not None:
                    sq = float(cv2.matchTemplate(patch, hud_tmpl, cv2.TM_SQDIFF_NORMED, mask=self._hud_mask3)[0, 0])
                    if np.isfinite(sq):
                        sq_best = max(sq_best, 1.0 - sq)
                if base_tmpl is not None:
                    sq = float(cv2.matchTemplate(patch, base_tmpl, cv2.TM_SQDIFF_NORMED, mask=self._mask3)[0, 0])
                    if np.isfinite(sq):
                        sq_best = max(sq_best, 1.0 - sq)
                p_std = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std())
                own_hi = self._ring_fraction(own_hi_ring_mask, cx, cy)
                color_ok = (sq_best >= 0.70) or (p_std >= 38.0 and sq_best >= 0.58 and own_hi >= 0.05)
                if not color_ok:
                    continue
                valid_cell[r_i, c_i] = True
                raw_scores[r_i, c_i] = sc
                nx, ny = cx / float(w), cy / float(h)
                dist_pen = 0.0
                if pred is not None:
                    dist_pen = 0.25 * math.hypot(nx - pred[0], ny - pred[1])
                cost[r_i, c_i] = (1.0 - sc) + dist_pen

        row_ind, col_ind = linear_sum_assignment(cost)
        assigned: Dict[int, Tuple[float, float, float]] = {}
        for r_i, c_i in zip(row_ind, col_ind, strict=True):
            if not valid_cell[r_i, c_i]:
                continue
            slot = active_slots[r_i]
            cx, cy = candidates[c_i]
            nx, ny = cx / float(w), cy / float(h)
            sx, sy = self._kalman[(side, slot)].update(nx, ny, t_s)
            assigned[slot] = (round(sx, 4), round(sy, 4), round(min(1.0, raw_scores[r_i, c_i]), 4))
        return assigned

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        scene: str,
        is_valid: bool,
        vod_time_s: float,
        game_clock_s: Optional[float],
        dead_slots: Optional[Set[Tuple[str, int]]] = None,
        hud_dead_slots: Optional[Set[Tuple[str, int]]] = None,
        slot_map=None,
    ) -> Tuple[List[MinimapTrackPoint], List[VodEvent]]:
        """Track all 10 heroes and watch all 18 turrets on one broadcast frame."""
        frame_key = vod_time_to_frame_key(vod_time_s)
        dead_set: Set[Tuple[str, int]] = set(dead_slots or ())

        if not is_valid or scene not in GAMEPLAY_SCENES or game_clock_s is None:
            pts = [
                MinimapTrackPoint(
                    frame_idx=frame_key,
                    vod_time_s=vod_time_s,
                    game_clock_s=None,
                    side=side,
                    slot=slot,
                    hero=self.roster[(side, slot)],
                    x=None,
                    y=None,
                    visibility="occluded",
                    last_seen_clock_s=None,
                    confidence=None,
                    zone=None,
                )
                for side in ("blue", "red")
                for slot in range(5)
            ]
            return (pts, [])

        auto_hud_dead: Set[Tuple[str, int]] = set()
        if self.use_hud_portraits or self.auto_detect_hud_deaths:
            det_dead, alive_ports = inspect_hud_portraits(frame_bgr, self.profile)
            if self.use_hud_portraits and alive_ports:
                self._register_hud_portraits(alive_ports, slot_map=slot_map)
            if self.auto_detect_hud_deaths:
                auto_hud_dead = det_dead

        combined_hud_dead = set(hud_dead_slots or ()) | auto_hud_dead
        use_map = slot_map is not None and slot_map.resolved_count() > 0
        for side, hud_slot in combined_hud_dead:
            if use_map:
                c_slot = slot_map.canonical_slot(side, hud_slot)
                if c_slot is not None:
                    dead_set.add((side, c_slot))
            else:
                dead_set.add((side, hud_slot))

        mm = self._extract_minimap(frame_bgr)
        self._observe_objective_pits(mm, game_clock_s)
        hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
        blue_ring = (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 120)
        red_ring = ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 160)) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 120)
        blue_hi = (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 112) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 165)
        red_hi = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 165)) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 165)

        tracks: List[MinimapTrackPoint] = []
        visible_coords: List[Tuple[float, float]] = []

        for side, rmask, oppmask, himask in (
            ("blue", blue_ring, red_ring, blue_hi),
            ("red", red_ring, blue_ring, red_hi),
        ):
            alive_slots = [s for s in range(5) if (side, s) not in dead_set]
            assigned = self._detect_side_candidates(mm, side, rmask, oppmask, himask, alive_slots, game_clock_s)
            for slot in range(5):
                key = (side, slot)
                hero = self.roster[key]
                if key in dead_set:
                    tracks.append(
                        MinimapTrackPoint(
                            frame_idx=frame_key,
                            vod_time_s=vod_time_s,
                            game_clock_s=game_clock_s,
                            side=side,
                            slot=slot,
                            hero=hero,
                            x=None,
                            y=None,
                            visibility="dead",
                            last_seen_clock_s=self._last_seen[key][2] if key in self._last_seen else None,
                            confidence=None,
                            zone=None,
                        )
                    )
                    continue

                if slot in assigned:
                    x, y, conf = assigned[slot]
                    self._last_seen[key] = (x, y, game_clock_s)
                    visible_coords.append((x, y))
                    tracks.append(
                        MinimapTrackPoint(
                            frame_idx=frame_key,
                            vod_time_s=vod_time_s,
                            game_clock_s=game_clock_s,
                            side=side,
                            slot=slot,
                            hero=hero,
                            x=x,
                            y=y,
                            visibility="visible",
                            last_seen_clock_s=game_clock_s,
                            confidence=conf,
                            zone=classify_map_zone(x, y),
                        )
                    )
                elif key in self._last_seen:
                    lx, ly, lt = self._last_seen[key]
                    tracks.append(
                        MinimapTrackPoint(
                            frame_idx=frame_key,
                            vod_time_s=vod_time_s,
                            game_clock_s=game_clock_s,
                            side=side,
                            slot=slot,
                            hero=hero,
                            x=lx,
                            y=ly,
                            visibility="fog_last_seen",
                            last_seen_clock_s=lt,
                            confidence=None,
                            zone=classify_map_zone(lx, ly),
                        )
                    )
                else:
                    tracks.append(
                        MinimapTrackPoint(
                            frame_idx=frame_key,
                            vod_time_s=vod_time_s,
                            game_clock_s=game_clock_s,
                            side=side,
                            slot=slot,
                            hero=hero,
                            x=None,
                            y=None,
                            visibility="unknown",
                            last_seen_clock_s=None,
                            confidence=None,
                            zone=None,
                        )
                    )

        turret_events = self.turrets.update(
            mm,
            scene=scene,
            is_valid=is_valid,
            vod_time_s=vod_time_s,
            game_clock_s=game_clock_s,
            hero_positions=visible_coords,
        )
        for pt in tracks:
            if pt.visibility == "visible":
                self._visible_counts[(pt.side, pt.slot)] += 1
        return (tracks, turret_events)


def compute_spatial_analytics(
    tracks: Sequence[MinimapTrackPoint],
    *,
    objective_events: Sequence[VodEvent] = (),
    pit_observations: Sequence[Tuple[float, str, Tuple[float, float]]] = (),
    grid_size: int = 16,
    setup_window_s: float = 20.0,
) -> Dict[str, object]:
    """Compute per-hero lane/jungle/roam dwell shares, `grid_size x grid_size` heatmaps, and objective setups.

    Setup counts use the pit the objective icon was seen at (T-0128). When no icon was
    observed for that objective, or no hero was visible in the setup window, the counts
    are NULL rather than 0 (ADR-0007).
    """
    per_player: Dict[str, Dict[str, object]] = {}
    visible_by_key: Dict[Tuple[str, int], List[MinimapTrackPoint]] = {}
    for pt in tracks:
        if pt.visibility != "visible" or pt.x is None or pt.y is None:
            continue
        visible_by_key.setdefault((pt.side, pt.slot), []).append(pt)

    for (side, slot), pts in sorted(visible_by_key.items()):
        grid = np.zeros((grid_size, grid_size), dtype=int)
        zone_counts: Dict[str, int] = {}
        for pt in pts:
            if pt.x is None or pt.y is None:
                continue
            gx = min(grid_size - 1, max(0, int(pt.x * grid_size)))
            gy = min(grid_size - 1, max(0, int(pt.y * grid_size)))
            grid[gy, gx] += 1
            z = pt.zone or classify_map_zone(pt.x, pt.y)
            zone_counts[z] = zone_counts.get(z, 0) + 1
        total = len(pts)
        lane_n = sum(zone_counts.get(z, 0) for z in ("top_lane", "mid_lane", "bot_lane"))
        jungle_n = sum(zone_counts.get(z, 0) for z in ("blue_jungle", "red_jungle"))
        roam_n = sum(zone_counts.get(z, 0) for z in ("river", "turtle_pit", "lord_pit"))
        per_player[f"{side}_{slot}"] = {
            "side": side,
            "slot": slot,
            "hero": pts[-1].hero,
            "visible_samples": total,
            "lane_share": round(lane_n / total, 4),
            "jungle_share": round(jungle_n / total, 4),
            "roam_share": round(roam_n / total, 4),
            "zone_counts": zone_counts,
            "heatmap": grid.tolist(),
        }

    objective_setups: List[Dict[str, object]] = []
    observations = sorted(pit_observations, key=lambda o: o[0])
    for ev in objective_events:
        if ev.event_type not in ("TURTLE_TAKEN", "LORD_TAKEN") or ev.game_clock_s is None:
            continue
        kind = "turtle" if ev.event_type == "TURTLE_TAKEN" else "lord"
        pit: Optional[Tuple[float, float]] = None
        for obs_clock, obs_kind, obs_pit in observations:
            if obs_kind == kind and obs_clock <= ev.game_clock_s:
                pit = obs_pit
        t_hi = ev.game_clock_s
        t_lo = max(0.0, t_hi - setup_window_s)
        window_pts = [
            pt
            for pt in tracks
            if pt.visibility == "visible"
            and pt.game_clock_s is not None
            and t_lo <= pt.game_clock_s <= t_hi
        ]
        blue_present: Optional[Set[int]] = None
        red_present: Optional[Set[int]] = None
        if pit is not None and window_pts:
            b_set: Set[int] = set()
            r_set: Set[int] = set()
            for pt in window_pts:
                if pt.x is None or pt.y is None:
                    continue
                if math.hypot(pt.x - pit[0], pt.y - pit[1]) <= 0.18:
                    if pt.side == "blue":
                        b_set.add(pt.slot)
                    else:
                        r_set.add(pt.slot)
            blue_present = b_set
            red_present = r_set
        objective_setups.append(
            {
                "event_type": ev.event_type,
                "taker_side": ev.side,
                "game_clock_s": ev.game_clock_s,
                "pit": list(pit) if pit is not None else None,
                "blue_setup_heroes": len(blue_present) if blue_present is not None else None,
                "red_setup_heroes": len(red_present) if red_present is not None else None,
            }
        )

    return {
        "players": per_player,
        "objective_setups": objective_setups,
    }


def save_minimap_tracks_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    tracks: Iterable[MinimapTrackPoint],
) -> int:
    """Persist `MinimapTrackPoint` rows idempotently into `vod_minimap_tracks`."""
    rows = [
        (
            match_id,
            pt.frame_idx,
            pt.game_clock_s,
            pt.side,
            pt.slot,
            pt.hero,
            pt.x,
            pt.y,
            pt.visibility,
            pt.last_seen_clock_s,
            pt.confidence,
        )
        for pt in tracks
    ]
    if not rows:
        return 0
    vis_rank_new = (
        "CASE excluded.visibility "
        "WHEN 'visible' THEN 4 WHEN 'dead' THEN 3 WHEN 'fog_last_seen' THEN 2 WHEN 'unknown' THEN 1 ELSE 0 END"
    )
    vis_rank_old = (
        "CASE vod_minimap_tracks.visibility "
        "WHEN 'visible' THEN 4 WHEN 'dead' THEN 3 WHEN 'fog_last_seen' THEN 2 WHEN 'unknown' THEN 1 ELSE 0 END"
    )
    should_replace = (
        f"({vis_rank_new} > {vis_rank_old}) "
        f"OR ({vis_rank_new} = {vis_rank_old} AND COALESCE(excluded.confidence, -1.0) >= COALESCE(vod_minimap_tracks.confidence, -1.0))"
    )
    conn.executemany(
        f"""
        INSERT INTO vod_minimap_tracks (
            match_id, frame_idx, game_clock_s, side, slot, hero,
            x, y, visibility, last_seen_clock_s, confidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id, frame_idx, side, slot) DO UPDATE SET
            game_clock_s=COALESCE(excluded.game_clock_s, vod_minimap_tracks.game_clock_s),
            hero=COALESCE(excluded.hero, vod_minimap_tracks.hero),
            x=CASE WHEN {should_replace} THEN excluded.x ELSE vod_minimap_tracks.x END,
            y=CASE WHEN {should_replace} THEN excluded.y ELSE vod_minimap_tracks.y END,
            visibility=CASE WHEN {should_replace} THEN excluded.visibility ELSE vod_minimap_tracks.visibility END,
            last_seen_clock_s=CASE
                WHEN {should_replace} THEN COALESCE(excluded.last_seen_clock_s, vod_minimap_tracks.last_seen_clock_s)
                ELSE vod_minimap_tracks.last_seen_clock_s
            END,
            confidence=CASE WHEN {should_replace} THEN excluded.confidence ELSE vod_minimap_tracks.confidence END
        """,
        rows,
    )
    conn.commit()
    return len(rows)
