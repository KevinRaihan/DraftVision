"""Explicit broadcast Scene State Machine with replay cutaway and monotonic clock guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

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
    has_lineup_ui: bool = False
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
        self._hw_confirm_count: int = 0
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
        self._hw_confirm_count = 0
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

        if obs.has_postgame_ui and (not obs.has_minimap or clock is None):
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

        if obs.has_lineup_ui and not obs.has_minimap:
            self._draft_streak += 1
            self._postgame_streak = 0
            if self._draft_streak >= self.boundary_confirm_frames:
                self.reset_game(increment_game_index=True)
            self.last_scene = "LOADING"
            return SceneDecision(
                obs.frame_idx,
                obs.vod_time_s,
                "LOADING",
                False,
                None,
                0.0,
                self.high_water_clock_s,
                "lineup_ui",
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
            self._hw_confirm_count = len(self._anchor_candidates)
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
                self._hw_confirm_count = len(self._recovery_candidates)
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
                    self._hw_confirm_count = self._confirmed_live_count + len(self._below_hw_candidates)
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

            # 2. Undo a WEAK/poisoned initial or single-frame-jumped anchor (never undo a long confirmed live game
            #    because of a 15-20s mid-game replay with no badge, T-0134 S2!).
            if (
                clock > 90.0
                and self._hw_confirm_count <= 6
                and len(self._below_hw_candidates) >= self.new_game_confirm_frames
                and below_span >= self.new_game_min_span_s
            ):
                self.high_water_clock_s = clock
                self.last_valid_vod_time_s = obs.vod_time_s
                self.last_seen_clock_s = clock
                self.last_clock_change_vod_s = obs.vod_time_s
                self.replay_active = False
                self._pre_jump_anchor = None
                self._hw_confirm_count = len(self._below_hw_candidates)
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

            # 3. Detect unflagged Game 2 start ONLY after a real inter-game VOD break (>=30s) or very long (>=45s)
            #    uninterrupted early-game run (never a 15-20s mid-game replay right after live play, T-0134 S2).
            #    Also handles large VOD gaps (>=120s) where Game 1 stopped <5:00 or Game 2 starts >1:30 (T-0134 W2b/W2c).
            dt_first_below_vod = (
                max(0.0, self._below_hw_candidates[0][0] - self.last_valid_vod_time_s)
                if self.last_valid_vod_time_s is not None
                else 0.0
            )
            sustained_below = (
                len(self._below_hw_candidates) >= self.new_game_confirm_frames
                and below_span >= self.new_game_min_span_s
            )
            classic_new_game = (
                sustained_below
                and self.high_water_clock_s >= 300.0
                and clock <= 90.0
                and (dt_first_below_vod >= 30.0 or below_span >= 45.0)
            )
            large_gap_new_game = (
                sustained_below
                and dt_first_below_vod >= 120.0
                and clock < self.high_water_clock_s - 30.0
            )
            # A clip of an earlier game shown just before the start anchors the clock with a few frames. The game's own
            # opening then only has to be seen for longer than the clip was (T-0322).
            after_a_clip = (
                self._hw_confirm_count <= 6
                and self.high_water_clock_s >= 300.0
                and clock <= 90.0
                and len(self._below_hw_candidates) > self._hw_confirm_count
                and below_span >= self.new_game_min_span_s
            )
            is_new_game_clock = classic_new_game or large_gap_new_game or after_a_clip
            if is_new_game_clock:
                n_below = len(self._below_hw_candidates)
                self.reset_game(increment_game_index=True)
                self.high_water_clock_s = clock
                self.last_valid_vod_time_s = obs.vod_time_s
                self.last_seen_clock_s = clock
                self.last_clock_change_vod_s = obs.vod_time_s
                self._confirmed_live_count = n_below
                self._hw_confirm_count = n_below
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

        prev_hw = self.high_water_clock_s
        if clock > self.high_water_clock_s:
            self.high_water_clock_s = clock
        if prev_hw is not None and (clock - prev_hw) > 10.0:
            self._hw_confirm_count = 1
        else:
            self._hw_confirm_count += 1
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
    """Detect whether the Land of Dawn minimap occupies the top-left minimap ROI (T-0253).

    Checks green-teal terrain (H in [55..103], excluding pure blue studio walls H>104),
    detail edge density, red enemy structures in the top-right quadrant, and blue allied
    structures in the bottom-left quadrant.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = profile.get("spatial", "minimap").to_pixels(w, h)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    ch, cw = crop.shape[:2]
    if ch < 8 or cw < 8:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    terrain_mask = (
        (hsv[:, :, 0] >= 55)
        & (hsv[:, :, 0] <= 103)
        & (hsv[:, :, 1] >= 25)
        & (hsv[:, :, 1] <= 220)
        & (hsv[:, :, 2] >= 25)
        & (hsv[:, :, 2] <= 185)
    )
    terrain_frac = float(terrain_mask.mean())
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    edge_frac = float((edges > 0).mean())
    if terrain_frac < 0.22 or edge_frac < 0.04:
        return False

    tr = hsv[: max(1, int(ch * 0.45)), int(cw * 0.55) :]
    tr_red = float((((tr[:, :, 0] <= 12) | (tr[:, :, 0] >= 165)) & (tr[:, :, 1] >= 90) & (tr[:, :, 2] >= 80)).mean())
    bl = hsv[int(ch * 0.55) :, : max(1, int(cw * 0.45))]
    bl_blue = float(((bl[:, :, 0] >= 90) & (bl[:, :, 0] <= 125) & (bl[:, :, 1] >= 90) & (bl[:, :, 2] >= 100)).mean())
    return tr_red >= 0.015 and bl_blue >= 0.02


def _vertical_five_card_edge_score(panel: np.ndarray) -> float:
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    pw = panel.shape[1]
    scores = []
    for k in range(1, 5):
        cx = int(round(pw * k / 5.0))
        band = sobel_x[:, max(0, cx - 4) : min(pw, cx + 5)]
        scores.append(float(band.mean()))
    return float(np.mean(scores)) / max(1.0, float(sobel_x.mean()))


_MARK_TOLERANCE = 26
_FLAT_PANEL_STD = 12.0


def shows_draft_marks(frame_bgr: np.ndarray, marks: Sequence[Tuple[float, float, int, int, int]]) -> bool:
    """True when every fixed-colour patch of this broadcast's draft screen has its colour (T-0342).

    Name strips and centre panels are light, blue or red on most broadcasts, so the dark-footer test can't see them.
    """
    if not marks:
        return False
    h, w = frame_bgr.shape[:2]
    side = max(4, round(w / 96))
    for x, y, r, g, b in marks:
        px, py = round(x * w), round(y * h)
        patch = frame_bgr[py : py + side, px : px + side]
        if patch.size == 0:
            return False
        colour = np.median(patch.reshape(-1, 3), axis=0)
        if float(np.abs(colour - np.array([b, g, r])).max()) > _MARK_TOLERANCE:
            return False
    return True


def detect_draft_banner_heuristic(frame_bgr: np.ndarray, profile: LayoutProfile) -> bool:
    """Fast heuristic for bottom-docked/full-screen draft pick panels when no minimap/live HUD is present."""
    if "draft" not in profile.groups:
        return False
    if detect_minimap_present(frame_bgr, profile):
        return False
    h, w = frame_bgr.shape[:2]
    if profile.draft_marks:
        # An all-black or all-white screen can match the marks of a broadcast whose own are black or white.
        for key in ("blue_picks", "red_picks"):
            x1, y1, x2, y2 = profile.get("draft", key).to_pixels(w, h)
            if float(frame_bgr[y1:y2, x1:x2].std()) < _FLAT_PANEL_STD:
                return False
        return shows_draft_marks(frame_bgr, profile.draft_marks)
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
    lf_dark = float((cv2.cvtColor(left_footer, cv2.COLOR_BGR2GRAY) < 85).mean())
    rf_dark = float((cv2.cvtColor(right_footer, cv2.COLOR_BGR2GRAY) < 85).mean())
    dark_footer = (lf_dark > 0.65 and rf_dark > 0.65) or (min(lf_dark, rf_dark) > 0.58 and max(lf_dark, rf_dark) > 0.80)
    if not dark_footer:
        return False

    le = _vertical_five_card_edge_score(left)
    re = _vertical_five_card_edge_score(right)
    if le > 1.15 and re > 1.15:
        return True

    draft_group = profile.groups.get("draft") or {}
    if "blue_bans" in draft_group and "red_bans" in draft_group:
        bb = draft_group["blue_bans"].to_pixels(w, h)
        rb = draft_group["red_bans"].to_pixels(w, h)
        ban_b = frame_bgr[bb[1]:bb[3], bb[0]:bb[2]]
        ban_r = frame_bgr[rb[1]:rb[3], rb[0]:rb[2]]
        if ban_b.size > 0 and ban_r.size > 0:
            hsv_bb = cv2.cvtColor(ban_b, cv2.COLOR_BGR2HSV)
            hsv_rb = cv2.cvtColor(ban_r, cv2.COLOR_BGR2HSV)
            ban_low_sat = (
                float((hsv_bb[:, :, 1] < 45).mean()) + float((hsv_rb[:, :, 1] < 45).mean())
            ) * 0.5
            # Bottom-dock draft screens with all 5 busy hero splashes locked on one side can dip
            # below 1.15 edge ratio on that side while the opposite 5-card dock (>=1.30) and
            # grayscale ban strips (>=0.78) confirm the draft screen is still active (T-0177).
            if (
                profile.draft_layout == "bottom_dock"
                and ban_low_sat >= 0.78
                and max(le, re) >= 1.30
                and min(le, re) >= 0.75
            ):
                return True
            # Bottom-dock vertical-hero draft layouts (e.g. MPL ID S16 GF): dark IGN footer +
            # desaturated grayscale ban portraits above both pick rows + bright center draft panel.
            if profile.draft_card_style == "vertical_hero" and rp[0] > bp[2]:
                mid = frame_bgr[bp[1] : int(bp[1] + (bp[3] - bp[1]) * 0.65), bp[2]:rp[0]]
                if mid.size > 0:
                    mid_mean = float(cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY).mean())
                    if ban_low_sat >= 0.78 and mid_mean >= 135.0:
                        return True
    return False


def detect_lineup_ui(frame_bgr: np.ndarray, profile: LayoutProfile) -> bool:
    """Detect 10-card pre-game line-up / loading screen (e.g. M6 m6_345s) when no minimap is present."""
    lineup = profile.groups.get("lineup") or {}
    if "blue_cards" not in lineup or "red_cards" not in lineup:
        return False
    if detect_minimap_present(frame_bgr, profile):
        return False
    h, w = frame_bgr.shape[:2]
    bc = lineup["blue_cards"].to_pixels(w, h)
    rc = lineup["red_cards"].to_pixels(w, h)
    left = frame_bgr[bc[1]:bc[3], bc[0]:bc[2]]
    right = frame_bgr[rc[1]:rc[3], rc[0]:rc[2]]
    if left.size == 0 or right.size == 0:
        return False
    # Line-up cards have strong vertical dividers between all 5 cards on both sides,
    # a dark top banner above the cards, and a non-black hero/player strip inside.
    top_band = frame_bgr[0 : max(1, bc[1] - 10), :]
    top_dark = float((cv2.cvtColor(top_band, cv2.COLOR_BGR2GRAY) < 80).mean()) > 0.65
    left_var = float(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).std())
    right_var = float(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY).std())
    return (
        top_dark
        and left_var > 35.0
        and right_var > 35.0
        and _vertical_five_card_edge_score(left) > 1.15
        and _vertical_five_card_edge_score(right) > 1.15
    )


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
    """Detect post-game stats screen when no minimap is present (checks center, left, and right headers)."""
    if text_reader is None or "postgame" not in profile.groups:
        return False
    h, w = frame_bgr.shape[:2]
    pg = profile.groups["postgame"]
    # Scan center (standard tables + GAME TIME / GAME DURATION banner) plus left/right VICTORY / DEFEAT badges.
    boxes: List[Tuple[int, int, int, int]] = [
        (int(w * 0.30), int(h * 0.04), int(w * 0.70), int(h * 0.16)),
        (int(w * 0.445), int(h * 0.032), int(w * 0.555), int(h * 0.065)),
        (int(w * 0.43), int(h * 0.13), int(w * 0.57), int(h * 0.19)),
        (int(w * 0.15), int(h * 0.07), int(w * 0.30), int(h * 0.125)),
        (int(w * 0.70), int(h * 0.07), int(w * 0.88), int(h * 0.125)),
    ]
    if "header" in pg:
        hx1, hy1, hx2, hy2 = pg["header"].to_pixels(w, h)
        mid = (hx1 + hx2) // 2
        boxes.append((hx1, hy1, mid, hy2))
        boxes.append((mid, hy1, hx2, hy2))

    tokens = (
        "VICTORY",
        "DEFEAT",
        "POST GAME",
        "POST-GAME",
        "MATCH RESULT",
        "GAME TIME",
        "GAMETIME",
        "GAME DURATION",
        "GAMEDURATION",
    )
    for x1, y1, x2, y2 in boxes:
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        txt, conf = text_reader(crop)
        if not txt or conf < 0.55:
            continue
        upper = txt.upper()
        if any(tok in upper for tok in tokens):
            return True
    return False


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
    has_postgame = False if (has_minimap and clock_s is not None) else detect_postgame_ui(frame_bgr, profile, text_reader)
    has_draft = False if (has_minimap or has_postgame) else detect_draft_banner_heuristic(frame_bgr, profile)
    has_lineup = False if (has_minimap or has_postgame or has_draft) else detect_lineup_ui(frame_bgr, profile)

    return SceneObservation(
        frame_idx=frame_idx,
        vod_time_s=vod_time_s,
        clock_s=clock_s,
        clock_confidence=clock_conf,
        has_minimap=has_minimap,
        has_replay_badge=has_replay,
        has_draft_ui=has_draft,
        has_lineup_ui=has_lineup,
        has_postgame_ui=has_postgame,
        has_scoreboard=has_scoreboard,
    )
