"""Temporal HUD smoother with game-boundary splitting, 3-read counter confirmation, and gold guards."""

from __future__ import annotations

from dataclasses import replace
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

from draftvision.ocr.hud import HUDFrameReading

_MONOTONIC_FIELDS = (
    ("blue_kills", "red_kills", "kills_confidence"),
    ("blue_turrets", "red_turrets", "turrets_confidence"),
    ("blue_turtles", "red_turtles", "turtles_confidence"),
    ("blue_lords", "red_lords", "lords_confidence"),
)


def _split_game_segments(
    frames: Sequence[HUDFrameReading],
    *,
    boundary_confirm_frames: int = 3,
    new_game_confirm_frames: int = 10,
    new_game_min_span_s: float = 10.0,
) -> List[List[int]]:
    """Partition frame indices into per-game segments on sustained DRAFT/POST_GAME, VOD-gap clock resets, or steady early-game resets."""
    segments: List[List[int]] = [[]]
    prev_game_idx: Optional[int] = None
    max_clock_in_seg: Optional[float] = None
    last_valid_vod_in_seg: Optional[float] = None
    max_counters_in_seg: Dict[str, int] = {}
    boundary_streak = 0
    n = len(frames)

    def _counters_reset(f: HUDFrameReading) -> bool:
        for col in ("blue_kills", "red_kills", "blue_turrets", "red_turrets", "blue_turtles", "red_turtles"):
            val = getattr(f, col)
            prev_max = max_counters_in_seg.get(col)
            if val is not None and prev_max is not None and val < prev_max:
                return True
        return False

    for idx, f in enumerate(frames):
        boundary = False
        if f.scene in ("DRAFT", "POST_GAME"):
            boundary_streak += 1
            if boundary_streak >= boundary_confirm_frames and max_clock_in_seg is not None:
                boundary = True
                boundary_streak = 0
        else:
            boundary_streak = 0

        if not boundary and prev_game_idx is not None and f.game_index != prev_game_idx:
            boundary = True
        elif (
            not boundary
            and f.is_valid
            and f.game_clock_s is not None
            and max_clock_in_seg is not None
            and f.game_clock_s < max_clock_in_seg - 30.0
        ):
            vod_gap = (
                (f.vod_time_s - last_valid_vod_in_seg)
                if last_valid_vod_in_seg is not None
                else 0.0
            )
            # Case A: Classic early-game reset after a >=30s VOD break (or very long >=45s low-clock run).
            classic_early = max_clock_in_seg >= 300.0 and f.game_clock_s <= 90.0
            # Case B (T-0134 W2b/W2c): Large VOD gap (>=120s) + backward clock (even if Game 1 <5:00 or Game 2 >1:30).
            large_gap_reset = vod_gap >= 120.0 and (f.game_clock_s <= 90.0 or _counters_reset(f))

            if classic_early or large_gap_reset or vod_gap >= 120.0:
                run_clocks = [f.game_clock_s]
                max_run_clock = 180.0 if (classic_early and not large_gap_reset) else (f.game_clock_s + 180.0)
                for j in range(idx + 1, min(n, idx + max(new_game_confirm_frames * 6, 100))):
                    fj = frames[j]
                    if not fj.is_valid or fj.game_clock_s is None:
                        continue
                    if fj.game_clock_s >= run_clocks[-1] and fj.game_clock_s <= max_run_clock:
                        run_clocks.append(fj.game_clock_s)
                        span = run_clocks[-1] - run_clocks[0]
                        if len(run_clocks) >= new_game_confirm_frames and span >= new_game_min_span_s:
                            if large_gap_reset:
                                boundary = True
                                break
                            if vod_gap >= 120.0 and span >= 25.0:
                                boundary = True
                                break
                            if classic_early and (vod_gap >= 30.0 or span >= 45.0):
                                boundary = True
                                break
                    else:
                        break

        if boundary and segments[-1]:
            segments.append([])
            max_clock_in_seg = None
            last_valid_vod_in_seg = None
            max_counters_in_seg.clear()
        segments[-1].append(idx)
        prev_game_idx = f.game_index
        if f.is_valid and f.game_clock_s is not None:
            max_clock_in_seg = (
                f.game_clock_s if max_clock_in_seg is None else max(max_clock_in_seg, f.game_clock_s)
            )
            last_valid_vod_in_seg = f.vod_time_s
            for col in ("blue_kills", "red_kills", "blue_turrets", "red_turrets", "blue_turtles", "red_turtles"):
                val = getattr(f, col)
                if val is not None:
                    prev_max = max_counters_in_seg.get(col)
                    max_counters_in_seg[col] = val if prev_max is None else max(prev_max, val)
    return [seg for seg in segments if seg]


def _median_with_conf(
    values: Sequence[Optional[int]],
    confs: Sequence[Optional[float]],
    idx: int,
    radius: int,
) -> Tuple[Optional[int], Optional[float]]:
    if values[idx] is None:
        return (None, None)
    lo = max(0, idx - radius)
    hi = min(len(values), idx + radius + 1)
    pairs = [(values[j], confs[j]) for j in range(lo, hi) if values[j] is not None]
    if len(pairs) < 3:
        return (values[idx], confs[idx])
    med = int(round(median(v for v, _ in pairs)))
    # Derive confidence from frames supporting the smoothed value (never a discarded outlier).
    supporting = [c for v, c in pairs if v == med and c is not None]
    if not supporting:
        supporting = [c for _, c in pairs if c is not None]
    return (med, round(min(supporting), 4) if supporting else None)


def _confirm_monotonic_column(
    values: List[Optional[int]],
    *,
    min_agree: int = 3,
) -> List[Optional[int]]:
    """Enforce monotonic non-decreasing counters where every baseline/increase needs `min_agree` reads.

    A 1-frame or 2-frame spike at any position (including edges or adjacent to NULL) is nulled
    without advancing `high_water`, so subsequent real increments are never hidden.
    """
    n = len(values)
    out: List[Optional[int]] = list(values)
    high_water: Optional[int] = None

    for i in range(n):
        v = out[i]
        if v is None:
            continue
        if high_water is not None and v < high_water:
            out[i] = None
            continue
        if high_water is not None and v == high_water:
            continue

        # Candidate initial baseline or increase (high_water is None or v > high_water).
        # Inspect up to `min_agree + 1` non-null readings (tolerating alternating None gaps like 5,None,5,None,5)
        # within a bounded horizon so intermittent unread frames never lose real kills.
        support = 0
        non_null_seen = 0
        last_sup_idx = i
        max_horizon = min(n, i + max(min_agree + 1, min_agree * 3))
        for j in range(i, max_horizon):
            vj = values[j]
            if vj is None:
                continue
            non_null_seen += 1
            if vj >= v:
                support += 1
                last_sup_idx = j
            if support >= min_agree or non_null_seen >= min_agree + 1:
                break
        if support >= min_agree:
            # T-0134 (E3/P8): Reject transient burst misreads (e.g. 5 -> 8,8,8 -> 5,5,5) that revert immediately below `v`.
            if high_water is not None and v > high_water and min_agree >= 2:
                reverts = 0
                stays = 0
                post_seen = 0
                post_horizon = min(n, last_sup_idx + 1 + max(min_agree + 1, min_agree * 3))
                for k in range(last_sup_idx + 1, post_horizon):
                    vk = values[k]
                    if vk is None:
                        continue
                    post_seen += 1
                    if vk < v:
                        reverts += 1
                    else:
                        stays += 1
                    if post_seen >= min_agree + 1:
                        break
                if reverts >= 2 and reverts > stays:
                    out[i] = None
                    continue
            high_water = v
        else:
            out[i] = None
    return out


def smooth_hud_series(
    frames: Sequence[HUDFrameReading],
    *,
    window: int = 3,
    max_gold_jump_per_s: float = 5000.0,
    min_agree: int = 3,
) -> List[HUDFrameReading]:
    """
    Smooth valid HUD telemetry curves per game while keeping non-live frames NULL (ADR-0007).

    Applies:
    1. Game-boundary segmentation so Game 2 never inherits Game 1 counters.
    2. Centered `window`-frame median filter with supporting-frame confidence propagation.
    3. `min_agree`-read confirmation for monotonic counter baselines/increases (spikes at edges
       or beside unread frames are nulled and never lock up `high_water`).
    4. Gold jump rejection (`|delta_gold| / dt > max_gold_jump_per_s` sets gold to `None`).
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}")
    radius = window // 2
    out = list(frames)

    for seg_idx, seg in enumerate(_split_game_segments(frames)):
        for orig_idx in seg:
            if out[orig_idx].game_index != seg_idx:
                out[orig_idx] = replace(out[orig_idx], game_index=seg_idx)
        valid_indices = [idx for idx in seg if frames[idx].is_valid]
        if not valid_indices:
            continue
        valid_frames = [out[idx] for idx in valid_indices]
        n = len(valid_frames)

        smoothed_cols: Dict[str, List[Optional[int]]] = {}
        smoothed_confs: Dict[str, List[Optional[float]]] = {}

        for b_col, r_col, c_col in (*_MONOTONIC_FIELDS, ("blue_gold", "red_gold", "gold_confidence")):
            raw_c = [getattr(f, c_col) for f in valid_frames]
            for col in (b_col, r_col):
                raw_v = [getattr(f, col) for f in valid_frames]
                med_pairs = [_median_with_conf(raw_v, raw_c, i, radius) for i in range(n)]
                smoothed_cols[col] = [p[0] for p in med_pairs]
                smoothed_confs[col] = [p[1] for p in med_pairs]

        # Confirm monotonic counters with 3-frame agreement (auto-scales down only for tiny <3-frame snippets).
        eff_agree = min(min_agree, n) if min_agree > 1 else 1
        for b_col, r_col, _ in _MONOTONIC_FIELDS:
            for col in (b_col, r_col):
                confirmed = _confirm_monotonic_column(smoothed_cols[col], min_agree=eff_agree)
                smoothed_cols[col] = confirmed
                smoothed_confs[col] = [
                    smoothed_confs[col][i] if confirmed[i] is not None else None for i in range(n)
                ]

        # Reject implausible gold jumps (> max_gold_jump_per_s).
        for col in ("blue_gold", "red_gold"):
            vals = smoothed_cols[col]
            confs = smoothed_confs[col]
            last_gold: Optional[int] = None
            last_clock: Optional[float] = None
            for i in range(n):
                v = vals[i]
                clk = valid_frames[i].game_clock_s
                if v is None:
                    confs[i] = None
                    continue
                if last_gold is not None and last_clock is not None and clk is not None:
                    dt = max(0.5, clk - last_clock)
                    if abs(v - last_gold) / dt > max_gold_jump_per_s:
                        vals[i] = None
                        confs[i] = None
                        continue
                last_gold = v
                last_clock = clk

        for k, orig_idx in enumerate(valid_indices):
            f = valid_frames[k]
            updates = {}
            for b_col, r_col, c_col in (*_MONOTONIC_FIELDS, ("blue_gold", "red_gold", "gold_confidence")):
                bv = smoothed_cols[b_col][k]
                rv = smoothed_cols[r_col][k]
                bc = smoothed_confs[b_col][k]
                rc = smoothed_confs[r_col][k]
                updates[b_col] = bv
                updates[r_col] = rv
                pair_confs = [c for v, c in ((bv, bc), (rv, rc)) if v is not None and c is not None]
                updates[c_col] = round(min(pair_confs), 4) if pair_confs else None
            out[orig_idx] = replace(f, **updates)

    return out
