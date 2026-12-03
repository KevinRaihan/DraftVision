"""Explicit broadcast Scene State Machine with replay cutaway and monotonic clock guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from draftvision.profiles import LayoutProfile


@dataclass(frozen=True)
class SceneObservation:
    frame_idx: int
    vod_time_s: float
    clock_s: Optional[float] = None
    clock_confidence: float = 0.0
    has_minimap: bool = False
    has_replay_badge: bool = False
    has_draft_ui: bool = False
    has_postgame_ui: bool = False
    has_scoreboard: bool = False
    has_pause_ui: bool = False


@dataclass(frozen=True)
class SceneDecision:
    frame_idx: int
    vod_time_s: float
    scene: str
    is_valid: bool
    game_clock_s: Optional[float]
    clock_confidence: float
    high_water_clock_s: Optional[float]
    reason: str
    game_index: int = 0
    pause_started_vod_s: Optional[float] = None


class SceneStateMachine:
    """
    Deterministic broadcast scene classifier guarding live telemetry against replays and cutaways.

    Live HUD telemetry is only marked `is_valid=True` in `IN_GAME` and `SCOREBOARD` when:
    1. A monotonic clock anchor is established by `anchor_confirm_frames` mutually agreeing frames.
    2. Forward clock progression is bounded by elapsed VOD time (no single-frame poison spikes).
    3. `clock_s >= high_water_clock_s` strictly (any frame below high-water is never valid).
    4. Game boundaries (`DRAFT`, `POST_GAME`, or sustained early-game clock reset) reset the guard.
    """

    def __init__(
        self,
        *,
        backward_jump_s: float = 5.0,
        max_forward_rate: float = 1.35,
        forward_slack_s: float = 5.0,
        pause_hold_s: float = 6.0,
        min_clock_confidence: float = 0.5,
        anchor_confirm_frames: int = 3,
        recovery_confirm_frames: int = 4,
        boundary_confirm_frames: int = 3,
        new_game_confirm_frames: int = 10,
        new_game_min_span_s: float = 10.0,
    ) -> None:
        self.backward_jump_s = backward_jump_s
        self.max_forward_rate = max_forward_rate
        self.forward_slack_s = forward_slack_s
        self.pause_hold_s = pause_hold_s
        self.min_clock_confidence = min_clock_confidence
        self.anchor_confirm_frames = max(1, anchor_confirm_frames)
        self.recovery_confirm_frames = max(2, recovery_confirm_frames)
        self.boundary_confirm_frames = max(1, boundary_confirm_frames)
        self.new_game_confirm_frames = max(4, new_game_confirm_frames)
        self.new_game_min_span_s = max(2.0, new_game_min_span_s)

        self.high_water_clock_s: Optional[float] = None
        self.last_valid_vod_time_s: Optional[float] = None
        self.last_clock_change_vod_s: Optional[float] = None
        self.last_seen_clock_s: Optional[float] = None
        self.replay_active: bool = False
        self.last_scene: str = "UNKNOWN"
        self.game_index: int = 0

        self._anchor_candidates: List[Tuple[float, float]] = []
        self._recovery_candidates: List[Tuple[float, float]] = []
        self._below_hw_candidates: List[Tuple[float, float]] = []
        self._pre_jump_anchor: Optional[Tuple[float, float]] = None
        self._draft_streak: int = 0
        self._postgame_streak: int = 0
        self._confirmed_live_count: int = 0
        self._game_had_live_frames: bool = False

    def reset_game(self, *, increment_game_index: bool = True) -> None:
        """Reset monotonic clock guards at a game boundary (DRAFT / POST_GAME / game 2 start)."""
        if increment_game_index and self._game_had_live_frames:
            self.game_index += 1
        self.high_water_clock_s = None
        self.last_valid_vod_time_s = None
        self.last_clock_change_vod_s = None
        self.last_seen_clock_s = None
        self.replay_active = False
        self._anchor_candidates.clear()
        self._recovery_candidates.clear()
        self._below_hw_candidates.clear()
        self._pre_jump_anchor = None
        self._draft_streak = 0
        self._postgame_streak = 0
        self._confirmed_live_count = 0
        self._game_had_live_frames = False

    def _pair_consistent(self, prev: Tuple[float, float], curr: Tuple[float, float]) -> bool:
        v0, c0 = prev
        v1, c1 = curr
        dt_vod = max(0.0, v1 - v0)
        dc = c1 - c0
        return 0.0 <= dc <= dt_vod * self.max_forward_rate + self.forward_slack_s

    def _push_candidate(self, buf: List[Tuple[float, float]], vod_s: float, clk_s: float) -> None:
        if buf and self._pair_consistent(buf[-1], (vod_s, clk_s)):
            buf.append((vod_s, clk_s))
        else:
            buf[:] = [(vod_s, clk_s)]

    def step(self, obs: SceneObservation) -> SceneDecision:
        clock = obs.clock_s if obs.clock_confidence >= self.min_clock_confidence else None
        conf = obs.clock_confidence if clock is not None else 0.0

        if obs.has_postgame_ui and not obs.has_minimap:
            self._postgame_streak += 1
            self._draft_streak = 0
            if self._postgame_streak >= self.boundary_confirm_frames:
                self.reset_game(increment_game_index=True)
            self.last_scene = "POST_GAME"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "POST_GAME",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "postgame_ui",
                game_index=self.game_index,
            )

        if obs.has_draft_ui and not obs.has_minimap:
            self._draft_streak += 1
            self._postgame_streak = 0
            if self._draft_streak >= self.boundary_confirm_frames:
                self.reset_game(increment_game_index=True)
            self.last_scene = "DRAFT"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "DRAFT",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "draft_ui",
                game_index=self.game_index,
            )

        self._draft_streak = 0
        self._postgame_streak = 0

        if obs.has_replay_badge:
            self.replay_active = True
            self._recovery_candidates.clear()
            self._below_hw_candidates.clear()
            self.last_scene = "REPLAY"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "REPLAY",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "replay_badge",
                game_index=self.game_index,
            )

        if obs.has_pause_ui:
            self.last_scene = "PAUSE"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "PAUSE",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "pause_ui",
                game_index=self.game_index,
                pause_started_vod_s=self.last_clock_change_vod_s or obs.vod_time_s,
            )

        if not obs.has_minimap or clock is None:
            self.last_scene = "INTERMISSION"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "INTERMISSION",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "no_live_hud",
                game_index=self.game_index,
            )

        # Unanchored state: require `anchor_confirm_frames` agreeing frames before locking high-water.
        if self.high_water_clock_s is None:
            self._push_candidate(self._anchor_candidates, obs.vod_time_s, clock)
            if len(self._anchor_candidates) < self.anchor_confirm_frames:
                self.last_scene = "UNKNOWN"
                return SceneDecision(
                    obs.frame_idx,
                    obs.vod_time_s,
                    "UNKNOWN",
                    False,
                    None,
                    0.0,
                    None,
                    f"anchoring_clock:{len(self._anchor_candidates)}/{self.anchor_confirm_frames}",
                    game_index=self.game_index,
                )
            self.high_water_clock_s = clock
            self.last_valid_vod_time_s = obs.vod_time_s
            self.last_seen_clock_s = clock
            self.last_clock_change_vod_s = obs.vod_time_s
            self._confirmed_live_count = len(self._anchor_candidates)
            self._anchor_candidates.clear()
            self._game_had_live_frames = True
            scene = "SCOREBOARD" if obs.has_scoreboard else "IN_GAME"
            self.last_scene = scene
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                scene,
                True,
                clock,
                conf,
                self.high_water_clock_s,
                "anchor_confirmed",
                game_index=self.game_index,
            )

        # Anchored monotonic guard: forward jump strictly bounded by elapsed VOD time.
        dt_vod = (
            max(0.0, obs.vod_time_s - self.last_valid_vod_time_s)
            if self.last_valid_vod_time_s is not None
            else 0.0
        )
        allowed_forward = dt_vod * self.max_forward_rate + self.forward_slack_s

        if clock > self.high_water_clock_s + allowed_forward:
            self._push_candidate(self._recovery_candidates, obs.vod_time_s, clock)
            self._below_hw_candidates.clear()
            # Recover if edited VOD genuinely cut forward and `recovery_confirm_frames` agree with advancing clock.
            if (
                len(self._recovery_candidates) >= self.recovery_confirm_frames
                and (self._recovery_candidates[-1][1] - self._recovery_candidates[0][1]) >= 1.0
            ):
                if self.last_valid_vod_time_s is not None:
                    self._pre_jump_anchor = (self.last_valid_vod_time_s, self.high_water_clock_s)
                self.high_water_clock_s = clock
                self.last_valid_vod_time_s = obs.vod_time_s
                self.last_seen_clock_s = clock
                self.last_clock_change_vod_s = obs.vod_time_s
                self.replay_active = False
                self._recovery_candidates.clear()
                scene = "SCOREBOARD" if obs.has_scoreboard else "IN_GAME"
                self.last_scene = scene
                return SceneDecision(
                    obs.frame_idx,
                    obs.vod_time_s,
                    scene,
                    True,
                    clock,
                    conf,
                    self.high_water_clock_s,
                    "forward_cut_confirmed",
                    game_index=self.game_index,
                )
            self.last_scene = "UNKNOWN"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "UNKNOWN",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                f"clock_spike_rejected:{clock:.1f}>{self.high_water_clock_s:.1f}+{allowed_forward:.1f}",
                game_index=self.game_index,
            )

        # Any clock strictly below high_water_clock_s is NEVER valid until bad-anchor undo or Game 2 reset.
        if clock < self.high_water_clock_s:
            self._push_candidate(self._below_hw_candidates, obs.vod_time_s, clock)
            self._recovery_candidates.clear()
            below_span = (
                self._below_hw_candidates[-1][1] - self._below_hw_candidates[0][1]
                if len(self._below_hw_candidates) >= 2
                else 0.0
            )

            # 1. Undo a poisoned forward-jump anchor when the true pre-jump live clock keeps advancing!
            if self._pre_jump_anchor is not None and len(self._below_hw_candidates) >= self.recovery_confirm_frames and below_span >= 1.0:
                pre_vod, pre_hw = self._pre_jump_anchor
                dt_pre = max(0.0, obs.vod_time_s - pre_vod)
                if pre_hw <= clock <= pre_hw + dt_pre * self.max_forward_rate + self.forward_slack_s:
                    self.high_water_clock_s = clock
                    self.last_valid_vod_time_s = obs.vod_time_s
                    self.last_seen_clock_s = clock
                    self.last_clock_change_vod_s = obs.vod_time_s
                    self.replay_active = False
                    self._pre_jump_anchor = None
                    self._below_hw_candidates.clear()
                    scene = "SCOREBOARD" if obs.has_scoreboard else "IN_GAME"
                    self.last_scene = scene
                    return SceneDecision(
                        obs.frame_idx,
                        obs.vod_time_s,
                        scene,
                        True,
                        clock,
                        conf,
                        self.high_water_clock_s,
                        "bad_anchor_undone",
                        game_index=self.game_index,
                    )

            # 2. Undo any poisoned anchor (e.g. repeated OCR misread) when a mid-game clock keeps advancing steadily.
            if (
                clock > 90.0
                and len(self._below_hw_candidates) >= self.new_game_confirm_frames
                and below_span >= self.new_game_min_span_s
            ):
                self.high_water_clock_s = clock
                self.last_valid_vod_time_s = obs.vod_time_s
                self.last_seen_clock_s = clock
                self.last_clock_change_vod_s = obs.vod_time_s
                self.replay_active = False
                self._pre_jump_anchor = None
                self._below_hw_candidates.clear()
                scene = "SCOREBOARD" if obs.has_scoreboard else "IN_GAME"
                self.last_scene = scene
                return SceneDecision(
                    obs.frame_idx,
                    obs.vod_time_s,
                    scene,
                    True,
                    clock,
                    conf,
                    self.high_water_clock_s,
                    "bad_anchor_undone",
                    game_index=self.game_index,
                )

            # 3. Detect unflagged Game 2 start ONLY after a long steady early-game clock (never a 2s early replay).
            is_new_game_clock = (
                self.high_water_clock_s >= 300.0
                and clock <= 90.0
                and len(self._below_hw_candidates) >= self.new_game_confirm_frames
                and below_span >= self.new_game_min_span_s
            )
            if is_new_game_clock:
                self.reset_game(increment_game_index=True)
                self.high_water_clock_s = clock
                self.last_valid_vod_time_s = obs.vod_time_s
                self.last_seen_clock_s = clock
                self.last_clock_change_vod_s = obs.vod_time_s
                self._game_had_live_frames = True
                scene = "SCOREBOARD" if obs.has_scoreboard else "IN_GAME"
                self.last_scene = scene
                return SceneDecision(
                    obs.frame_idx,
                    obs.vod_time_s,
                    scene,
                    True,
                    clock,
                    conf,
                    self.high_water_clock_s,
                    "new_game_clock_reset",
                    game_index=self.game_index,
                )

            if clock < self.high_water_clock_s - self.backward_jump_s:
                self.replay_active = True
                self.last_scene = "REPLAY"
                return SceneDecision(
                    obs.frame_idx,
                    obs.vod_time_s,
                    "REPLAY",
                    False,
                    None,
                    0.0,
                    self.high_water_clock_s,
                    f"clock_backward_jump:{clock:.1f}<{self.high_water_clock_s:.1f}",
                    game_index=self.game_index,
                )

            out_scene = "REPLAY" if self.replay_active else "UNKNOWN"
            self.last_scene = out_scene
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                out_scene,
                False,
                None,
                0.0,
                self.high_water_clock_s,
                f"clock_below_high_water:{clock:.1f}<{self.high_water_clock_s:.1f}",
                game_index=self.game_index,
            )

        # clock >= high_water_clock_s and within forward VOD time bound.
        self._recovery_candidates.clear()
        self._below_hw_candidates.clear()
        if self._pre_jump_anchor is not None and (obs.vod_time_s - self._pre_jump_anchor[0]) > 60.0:
            self._pre_jump_anchor = None
        if self.replay_active:
            self.replay_active = False

        if self.last_seen_clock_s is None or abs(clock - self.last_seen_clock_s) >= 0.5:
            self.last_seen_clock_s = clock
            self.last_clock_change_vod_s = obs.vod_time_s
        elif (
            self.last_clock_change_vod_s is not None
            and (obs.vod_time_s - self.last_clock_change_vod_s) >= self.pause_hold_s
        ):
            self.last_scene = "PAUSE"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "PAUSE",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "clock_frozen",
                game_index=self.game_index,
                pause_started_vod_s=self.last_clock_change_vod_s,
            )

        if clock > self.high_water_clock_s:
            self.high_water_clock_s = clock
        self.last_valid_vod_time_s = obs.vod_time_s
        self._confirmed_live_count += 1
        self._game_had_live_frames = True

        scene = "SCOREBOARD" if obs.has_scoreboard else "IN_GAME"
        self.last_scene = scene
        return SceneDecision(
            obs.frame_idx,
            obs.vod_time_s,
            scene,
            True,
            clock,
            conf,
            self.high_water_clock_s,
            "live_clock_and_minimap",
            game_index=self.game_index,
        )


def detect_minimap_present(frame_bgr: np.ndarray, profile: LayoutProfile) -> bool:
    """Detect whether the Land of Dawn minimap occupies the top-left minimap ROI."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = profile.get("spatial", "minimap").to_pixels(w, h)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    terrain_mask = (
        (hsv[:, :, 0] >= 55)
        & (hsv[:, :, 0] <= 115)
        & (hsv[:, :, 1] >= 25)
        & (hsv[:, :, 1] <= 220)
        & (hsv[:, :, 2] >= 25)
        & (hsv[:, :, 2] <= 185)
    )
    terrain_frac = float(terrain_mask.mean())
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    edge_frac = float((edges > 0).mean())
    return terrain_frac >= 0.22 and edge_frac >= 0.04


def detect_draft_banner_heuristic(frame_bgr: np.ndarray, profile: LayoutProfile) -> bool:
    """Fast heuristic for bottom-docked/full-screen draft pick panels when no minimap/live HUD is present."""
    if "draft" not in profile.groups:
        return False
    if detect_minimap_present(frame_bgr, profile):
        return False
    h, w = frame_bgr.shape[:2]
    # Live gameplay side strips show bright neon-green ult pips; draft screens never do.
    hud_cards = profile.groups.get("hud_cards") or {}
    if "blue_ult_pips" in hud_cards and "red_ult_pips" in hud_cards:
        from draftvision.detectors.spells import detect_ult_ready, extract_slot_boxes

        green_pips = 0
        for key in ("blue_ult_pips", "red_ult_pips"):
            for x1, y1, x2, y2 in extract_slot_boxes(hud_cards[key], w, h, n_slots=5):
                is_ready, _ = detect_ult_ready(frame_bgr[y1:y2, x1:x2])
                if is_ready:
                    green_pips += 1
        if green_pips >= 2:
            return False

    bp = profile.get("draft", "blue_picks").to_pixels(w, h)
    rp = profile.get("draft", "red_picks").to_pixels(w, h)
    left = frame_bgr[bp[1]:bp[3], bp[0]:bp[2]]
    right = frame_bgr[rp[1]:rp[3], rp[0]:rp[2]]
    if left.size == 0 or right.size == 0:
        return False
    left_footer = left[int(left.shape[0] * 0.80):, :]
    right_footer = right[int(right.shape[0] * 0.80):, :]
    dark_footer = (
        float((cv2.cvtColor(left_footer, cv2.COLOR_BGR2GRAY) < 85).mean()) > 0.65
        and float((cv2.cvtColor(right_footer, cv2.COLOR_BGR2GRAY) < 85).mean()) > 0.65
    )

    def _card_edge_score(panel: np.ndarray) -> float:
        gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        pw = panel.shape[1]
        scores = []
        for k in range(1, 5):
            cx = int(round(pw * k / 5.0))
            band = sobel_x[:, max(0, cx - 4):min(pw, cx + 5)]
            scores.append(float(band.mean()))
        return float(np.mean(scores)) / max(1.0, float(sobel_x.mean()))

    return dark_footer and _card_edge_score(left) > 1.15 and _card_edge_score(right) > 1.15


def detect_replay_badge_text(
    crop_bgr: np.ndarray,
    text_reader: Optional[Callable[[np.ndarray], Tuple[Optional[str], float]]] = None,
) -> bool:
    """Detect explicit REPLAY/HIGHLIGHT broadcast banner text in the replay_badge ROI."""
    if text_reader is None or crop_bgr is None or crop_bgr.size == 0:
        return False
    txt, conf = text_reader(crop_bgr)
    if not txt or conf < 0.55:
        return False
    upper = txt.upper()
    return "REPLAY" in upper or "HIGHLIGHT" in upper


def detect_scoreboard_overlay(frame_bgr: np.ndarray, profile: LayoutProfile) -> bool:
    """Detect an open dark bottom/center broadcast scoreboard drawer during live gameplay."""
    hud_cards = profile.groups.get("hud_cards") or {}
    if "scoreboard_panel" not in hud_cards:
        return False
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = hud_cards["scoreboard_panel"].to_pixels(w, h)
    panel = frame_bgr[y1:y2, x1:x2]
    if panel.size == 0:
        return False
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    # Scoreboard drawers are dark semi-opaque panels with strong horizontal row dividers.
    dark_frac = float((gray < 75).mean())
    if dark_frac < 0.62:
        return False
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    row_energy = sobel_y.mean(axis=1)
    strong_rows = int((row_energy > max(12.0, float(row_energy.mean()) * 1.8)).sum())
    return strong_rows >= 4


def detect_postgame_ui(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    text_reader: Optional[Callable[[np.ndarray], Tuple[Optional[str], float]]] = None,
) -> bool:
    """Detect post-game stats screen when no minimap is present."""
    if text_reader is None or "postgame" not in profile.groups:
        return False
    h, w = frame_bgr.shape[:2]
    # Header banner above stats table typically reads VICTORY / DEFEAT / DATA / POST GAME.
    header = frame_bgr[int(h * 0.04) : int(h * 0.16), int(w * 0.30) : int(w * 0.70)]
    if header.size == 0:
        return False
    txt, conf = text_reader(header)
    if not txt or conf < 0.60:
        return False
    upper = txt.upper()
    return any(tok in upper for tok in ("VICTORY", "DEFEAT", "POST GAME", "POST-GAME", "MATCH RESULT"))


def observe_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    clock_reader: Callable[[np.ndarray], Tuple[Optional[float], float]],
    *,
    frame_idx: int,
    vod_time_s: float,
    replay_reader: Optional[Callable[[np.ndarray], bool]] = None,
    text_reader: Optional[Callable[[np.ndarray], Tuple[Optional[str], float]]] = None,
) -> SceneObservation:
    """Build a SceneObservation from a raw 1080p frame using profile ROIs."""
    h, w = frame_bgr.shape[:2]
    has_minimap = detect_minimap_present(frame_bgr, profile)

    clock_s: Optional[float] = None
    clock_conf = 0.0
    if has_minimap:
        cx1, cy1, cx2, cy2 = profile.get("top_bar", "game_clock").to_pixels(w, h)
        clock_crop = frame_bgr[cy1:cy2, cx1:cx2]
        clock_s, clock_conf = clock_reader(clock_crop)

    has_replay = False
    if "replay_badge" in profile.groups.get("spatial", {}):
        rx1, ry1, rx2, ry2 = profile.get("spatial", "replay_badge").to_pixels(w, h)
        replay_crop = frame_bgr[ry1:ry2, rx1:rx2]
        if replay_reader is not None:
            has_replay = bool(replay_reader(replay_crop))
        elif text_reader is not None:
            has_replay = detect_replay_badge_text(replay_crop, text_reader)

    has_scoreboard = detect_scoreboard_overlay(frame_bgr, profile) if has_minimap else False
    has_draft = False if has_minimap else detect_draft_banner_heuristic(frame_bgr, profile)
    has_postgame = False if (has_minimap or has_draft) else detect_postgame_ui(frame_bgr, profile, text_reader)

    return SceneObservation(
        frame_idx=frame_idx,
        vod_time_s=vod_time_s,
        clock_s=clock_s,
        clock_confidence=clock_conf,
        has_minimap=has_minimap,
        has_replay_badge=has_replay,
        has_draft_ui=has_draft,
        has_postgame_ui=has_postgame,
        has_scoreboard=has_scoreboard,
    )
