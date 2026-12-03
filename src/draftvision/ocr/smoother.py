"""Temporal HUD smoother: 3-frame median filter, monotonic counter guards, and gold-jump rejection."""

from __future__ import annotations

from dataclasses import replace
from statistics import median
from typing import List, Optional, Sequence

from draftvision.ocr.hud import HUDFrameReading

_MONOTONIC_FIELDS = (
    ("blue_kills", "red_kills", "kills_confidence"),
    ("blue_turrets", "red_turrets", "turrets_confidence"),
    ("blue_turtles", "red_turtles", "turtles_confidence"),
    ("blue_lords", "red_lords", "lords_confidence"),
)


def _median_int(values: Sequence[Optional[int]], idx: int, radius: int) -> Optional[int]:
    if values[idx] is None:
        return None
    lo = max(0, idx - radius)
    hi = min(len(values), idx + radius + 1)
    window = [v for v in values[lo:hi] if v is not None]
    if len(window) < 3:
        return values[idx]
    return int(round(median(window)))


def smooth_hud_series(
    frames: Sequence[HUDFrameReading],
    *,
    window: int = 3,
    max_gold_jump_per_s: float = 5000.0,
) -> List[HUDFrameReading]:
    """
    Smooth valid HUD telemetry curves while keeping non-live frames NULL (ADR-0007).

    Applies:
    1. Centered `window`-frame median filter across consecutive valid frames.
    2. Monotonic non-decreasing guard on kills, turrets, turtles, and lords
       (regressing readings become `None`, never negative deltas).
    3. Gold jump rejection (`|delta_gold| / dt > max_gold_jump_per_s` sets gold to `None`).
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}")
    radius = window // 2

    valid_indices = [i for i, f in enumerate(frames) if f.is_valid]
    if not valid_indices:
        return list(frames)

    valid_frames = [frames[i] for i in valid_indices]
    n = len(valid_frames)

    # Step 1: 3-frame median smoothing on each numeric curve over valid frames.
    smoothed_cols = {}
    for col in (
        "blue_kills", "red_kills",
        "blue_gold", "red_gold",
        "blue_turrets", "red_turrets",
        "blue_turtles", "red_turtles",
        "blue_lords", "red_lords",
    ):
        raw = [getattr(f, col) for f in valid_frames]
        smoothed_cols[col] = [_median_int(raw, i, radius) for i in range(n)]

    # Step 2: Enforce monotonic non-decreasing cumulative counters.
    for col in (
        "blue_kills", "red_kills",
        "blue_turrets", "red_turrets",
        "blue_turtles", "red_turtles",
        "blue_lords", "red_lords",
    ):
        vals = smoothed_cols[col]
        high_water: Optional[int] = None
        for i in range(n):
            v = vals[i]
            if v is None:
                continue
            if high_water is not None and v < high_water:
                vals[i] = None
            else:
                high_water = v

    # Step 3: Reject implausible gold jumps (> 5,000 gold/s).
    for col in ("blue_gold", "red_gold"):
        vals = smoothed_cols[col]
        last_gold: Optional[int] = None
        last_clock: Optional[float] = None
        for i in range(n):
            v = vals[i]
            clk = valid_frames[i].game_clock_s
            if v is None:
                continue
            if last_gold is not None and last_clock is not None and clk is not None:
                dt = max(0.5, clk - last_clock)
                if abs(v - last_gold) / dt > max_gold_jump_per_s:
                    vals[i] = None
                    continue
            last_gold = v
            last_clock = clk

    # Reassemble valid frames with ADR-0007 confidence pairing preserved.
    out = list(frames)
    for k, orig_idx in enumerate(valid_indices):
        f = valid_frames[k]
        updates = {}
        for b_col, r_col, c_col in (*_MONOTONIC_FIELDS, ("blue_gold", "red_gold", "gold_confidence")):
            bv = smoothed_cols[b_col][k]
            rv = smoothed_cols[r_col][k]
            updates[b_col] = bv
            updates[r_col] = rv
            updates[c_col] = getattr(f, c_col) if (bv is not None or rv is not None) else None
        out[orig_idx] = replace(f, **updates)

    return out
