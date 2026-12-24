"""Temporal HUD smoother with game-boundary splitting, 3-read counter confirmation, and gold guards."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def footage_after_game_s(
    frames: Sequence[HUDFrameReading],
    *,
    published_length_s: Optional[float] = None,
) -> Optional[float]:
    """Return the video second from which the clocks shown are not this game's any more, or None (T-0335).

    Broadcasts fill the time after a game with cut footage of this and other games, top bar included. Play that is
    really this game never shows more clock than video, so a stretch that mostly skips its clock was cut together.
    With the game's published length known, a stretch after a break is also foreign when none of its frames can be
    the rest of the game: each is earlier than where play stopped, or past the published end.
    """
    live: List[Tuple[float, float]] = []
    after_break: List[bool] = []
    off_air = False
    for f in frames:
        if not f.is_valid:
            off_air = True
        elif f.game_clock_s is not None:
            live.append((f.vod_time_s, f.game_clock_s))
            after_break.append(off_air)
            off_air = False
    n = len(live)
    # Video seconds minus clock. It grows while a game is paused or its picture stalls, and never falls below where
    # it started, because play never shows more clock than video. Reads are whole seconds, so both can be off by one.
    offsets = [v - c for v, c in live]
    offsets = [median(offsets[max(0, i - 1) : i + 2]) for i in range(n)]
    lowest = list(accumulate(offsets, min))

    def may_go_on(k: int, i: int) -> bool:
        """Whether frame k can be the rest of the game that was last seen in frame i - 1."""
        (v, c), (v_stop, c_stop) = live[k], live[i - 1]
        return c >= c_stop and v - c >= lowest[i - 1] - 1.0 and (
            published_length_s is None or c <= published_length_s or c - c_stop >= v - v_stop - 1.0
        )

    def plays_to_the_end(i: int) -> bool:
        """Whether play from frame i on is later than what came before and runs on, uncut, to the published end."""
        if published_length_s is None or live[i][1] < live[i - 1][1]:
            return False
        last = i
        while last + 1 < n and live[last + 1][1] <= live[i][1] + live[last + 1][0] - live[i][0] + 1.0:
            last += 1
        return abs(live[last][1] - published_length_s) <= 10.0

    def shown_and_skipped(first: int, end: int) -> Tuple[float, float]:
        """Clock seconds that the frames from `first` up to `end` show, and those cut out between them."""
        shown = skipped = 0.0
        low = offsets[first]
        for k in range(first + 1, end):
            (v0, c0), (v1, c1) = live[k - 1], live[k]
            shown += min(max(0.0, c1 - c0), v1 - v0)
            if offsets[k] < low - 1.0:
                skipped += low - offsets[k]
                low = offsets[k]
            elif offsets[k] > offsets[k - 1]:
                low = offsets[k]  # the clock stood still or went back
        return shown, skipped

    breaks = [i for i in range(1, n) if after_break[i]] + [n]
    for i, end in zip(breaks, breaks[1:], strict=False):
        shown, skipped = shown_and_skipped(i, n)
        if shown_and_skipped(0, i)[0] < shown or plays_to_the_end(i):
            continue  # the stream can lose a minute of a game
        if published_length_s is not None and not any(may_go_on(k, i) for k in range(i, n)):
            return live[i][0]
        if skipped <= shown:
            continue
        # The last play of the game can lie between two breaks, with the cut footage only after the second. Without
        # the published length, that takes a stretch showing more clock than went by unseen before it.
        unseen = live[i][1] - live[i - 1][1]
        if not all(may_go_on(k, i) for k in range(i, end)) or (
            published_length_s is None and unseen > shown_and_skipped(i, end)[0]
        ):
            return live[i][0]
    return None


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
    pairs: List[Tuple[int, Optional[float]]] = [
        (val, confs[j]) for j in range(lo, hi) if (val := values[j]) is not None
    ]
    if len(pairs) < 3:
        return (values[idx], confs[idx])
    med = int(round(median(v for v, _ in pairs)))
    # Derive confidence from frames supporting the smoothed value (never a discarded outlier).
    supporting = [c for v, c in pairs if v == med and c is not None]
    if not supporting:
        supporting = [c for _, c in pairs if c is not None]
    return (med, round(min(supporting), 4) if supporting else None)


def _max_plausible_step(col_kind: Optional[str], dt_s: float) -> Optional[int]:
    """Maximum physically possible monotonic counter increase over `dt_s` seconds of MLBB gameplay (T-0163)."""
    dt = max(0.0, dt_s)
    if col_kind == "lords":
        # Lords spawn one at a time on a ~3-minute respawn timer.
        return 1 + int(dt // 150.0)
    if col_kind == "turtles":
        # Turtles spawn one at a time on a 2-minute timer (max 3 total).
        return 1 + int(dt // 90.0)
    if col_kind == "turrets":
        # Simultaneous double-lane push can drop 2 turrets together; more needs time.
        return min(9, 2 + int(dt // 30.0))
    if col_kind == "kills":
        # A 5-player teamfight wipe can add up to 5 kills in a few seconds.
        return 5 + int(dt // 10.0)
    return None


def _max_plausible_value(col_kind: Optional[str]) -> Optional[int]:
    if col_kind == "turtles":
        return 3
    if col_kind == "turrets":
        return 9
    return None


def _confirm_monotonic_column(
    values: List[Optional[int]],
    *,
    min_agree: int = 3,
    confs: Optional[Sequence[Optional[float]]] = None,
    clocks: Optional[Sequence[Optional[float]]] = None,
    col_kind: Optional[str] = None,
    low_conf_threshold: float = 0.70,
    low_conf_min_reads: int = 15,
    low_conf_min_span_s: float = 15.0,
) -> List[Optional[int]]:
    """Enforce monotonic non-decreasing counters with jump, confidence, and withdrawal guards (T-0134, T-0163).

    - Rejects physically impossible single-step jumps (e.g. 0->8 Lords in 1 s) and out-of-range values.
    - Requires `min_agree` reads for baselines/rises; low-confidence rises (`< low_conf_threshold`)
      require either a later high-confidence confirmation or sustained persistence (`>= 15` reads & `>= 15 s`).
    - Withdraws any rise contradicted by a later sustained lower reading in the same game segment.
    """
    n = len(values)
    out: List[Optional[int]] = list(values)
    high_water: Optional[int] = None
    high_water_clock: Optional[float] = None
    max_val = _max_plausible_value(col_kind)

    for i in range(n):
        v = out[i]
        if v is None:
            continue
        if max_val is not None and v > max_val:
            out[i] = None
            continue
        if high_water is not None and v < high_water:
            out[i] = None
            continue
        if high_water is not None and v == high_water:
            if clocks is not None and clocks[i] is not None:
                high_water_clock = clocks[i]
            continue

        # T-0163: Reject physically impossible jumps from the last confirmed counter value.
        if high_water is not None and v > high_water:
            dt_s = 0.0
            clk_i = clocks[i] if clocks is not None else None
            if clk_i is not None and high_water_clock is not None:
                dt_s = max(0.0, float(clk_i) - float(high_water_clock))
            max_step = _max_plausible_step(col_kind, dt_s)
            if max_step is not None and (v - high_water) > max_step:
                out[i] = None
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
            if high_water is not None and v > high_water and min_agree >= 2:
                # 1. Immediate short-burst revert guard (T-0134 E3/P8: e.g. 5 -> 8,8,8 -> 5,5).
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

                # 2. Measure the full contiguous plateau of `>= v` starting at `i` (skipping None).
                plateau_non_null = 0
                plateau_end = i
                plateau_first_clk: Optional[float] = clocks[i] if clocks is not None else None
                plateau_last_clk: Optional[float] = plateau_first_clk
                plateau_has_high_conf = False
                plateau_has_any_conf = False
                for k in range(i, n):
                    vk = values[k]
                    if vk is None:
                        continue
                    if vk < v:
                        break
                    plateau_non_null += 1
                    plateau_end = k
                    if clocks is not None and clocks[k] is not None:
                        if plateau_first_clk is None:
                            plateau_first_clk = clocks[k]
                        plateau_last_clk = clocks[k]
                    if confs is not None:
                        ck = confs[k]
                        if ck is not None:
                            plateau_has_any_conf = True
                            if float(ck) >= low_conf_threshold:
                                plateau_has_high_conf = True

                # 3. Later lower-reading withdrawal (T-0163): monotonic counters never fall.
                # If a sustained run of `< v` readings follows this plateau, withdraw the rise.
                lower_run = 0
                remaining_ge = 0
                seen_lower_break = False
                lower_first_clk: Optional[float] = None
                lower_last_clk: Optional[float] = None
                for k in range(plateau_end + 1, n):
                    vk = values[k]
                    if vk is None:
                        continue
                    if vk < v and not seen_lower_break:
                        lower_run += 1
                        if clocks is not None and clocks[k] is not None:
                            lower_first_clk = clocks[k] if lower_first_clk is None else lower_first_clk
                            lower_last_clk = clocks[k]
                    elif vk >= v:
                        seen_lower_break = True
                        remaining_ge += 1
                stood_long = (
                    plateau_first_clk is not None
                    and plateau_last_clk is not None
                    and plateau_last_clk - plateau_first_clk > 60.0
                    and lower_run < plateau_non_null
                )
                # The end of a game is sampled densely, so there many reads can be a few seconds: those don't undo
                # a count that stood for over a minute (T-0322).
                brief = (
                    lower_first_clk is not None
                    and lower_last_clk is not None
                    and lower_last_clk - lower_first_clk < low_conf_min_span_s
                )
                # Some broadcasts drop a digit now and then (11 shows as 1), and the count comes back for longer.
                came_back = remaining_ge > lower_run
                excused = stood_long and (brief or came_back)
                if lower_run >= min_agree and not excused and (
                    remaining_ge == 0 or lower_run >= plateau_non_null or lower_run >= 5
                ):
                    out[i] = None
                    continue

                # 4. Low-confidence rise guard (T-0163): a rise supported ONLY by low-confidence reads
                # (`< 0.70`) needs either a later high-confidence read `>= v` or long sustained persistence.
                if confs is not None and plateau_has_any_conf and not plateau_has_high_conf:
                    later_high_conf = any(
                        (vk := values[k]) is not None
                        and vk >= v
                        and (ck := confs[k]) is not None
                        and float(ck) >= low_conf_threshold
                        for k in range(plateau_end + 1, n)
                    )
                    if not later_high_conf:
                        span_s = (
                            (float(plateau_last_clk) - float(plateau_first_clk))
                            if (plateau_first_clk is not None and plateau_last_clk is not None)
                            else float(plateau_non_null - 1)
                        )
                        if plateau_non_null < low_conf_min_reads or span_s < low_conf_min_span_s:
                            out[i] = None
                            continue

            high_water = v
            if clocks is not None and clocks[i] is not None:
                high_water_clock = clocks[i]
        else:
            # Sparse end-of-game tail confirmation (T-0177): at low sampling rates (<= 0.33 fps,
            # >= 3 s between frames), final base-push kills/objectives in the last 1-2 live frames
            # before the nexus falls cannot accumulate `min_agree=3` frames. Accept them only when:
            #   - the segment has an established history (`n >= 10` and `high_water is not None`),
            #   - every remaining non-null reading to the end of the segment is `>= v` (zero reverts),
            #   - every remaining reading is high confidence (`>= 0.75`),
            #   - game-clock separation is `>= 3.0 s` (never triggers on 1-2 fps short-clip glitches),
            #   - the counter step is tightly bounded.
            tail_confirmed = False
            if high_water is not None and v > high_water and n >= 10 and clocks is not None:
                tail_indices = [k for k in range(i, n) if values[k] is not None]
                if (
                    1 <= len(tail_indices) < min_agree
                    and all((vk := values[k]) is not None and vk >= v for k in tail_indices)
                ):
                    delta = v - high_water
                    tail_confs_ok = (
                        confs is not None
                        and all((ck := confs[k]) is not None and float(ck) >= 0.75 for k in tail_indices)
                    )
                    if len(tail_indices) >= 2:
                        c0 = clocks[tail_indices[0]]
                        c1 = clocks[tail_indices[-1]]
                        tail_span = (float(c1) - float(c0)) if (c0 is not None and c1 is not None) else 0.0
                        max_tail_step = {"kills": 5, "turrets": 2, "turtles": 1, "lords": 1}.get(col_kind or "", 2)
                        if (
                            tail_span >= 3.0
                            and delta <= max_tail_step
                            and (confs is None or tail_confs_ok)
                        ):
                            tail_confirmed = True
                    elif len(tail_indices) == 1 and tail_confs_ok:
                        ci = clocks[i]
                        dt_hw = (
                            (float(ci) - float(high_water_clock))
                            if (ci is not None and high_water_clock is not None)
                            else 0.0
                        )
                        max_single_step = {"kills": 3, "turrets": 1, "turtles": 1, "lords": 1}.get(col_kind or "", 1)
                        if dt_hw >= 3.0 and delta <= max_single_step:
                            tail_confirmed = True
            if tail_confirmed:
                high_water = v
                if clocks is not None and clocks[i] is not None:
                    high_water_clock = clocks[i]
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
        seg_clocks = [f.game_clock_s for f in valid_frames]
        col_kinds = {
            "blue_kills": "kills",
            "red_kills": "kills",
            "blue_turrets": "turrets",
            "red_turrets": "turrets",
            "blue_turtles": "turtles",
            "red_turtles": "turtles",
            "blue_lords": "lords",
            "red_lords": "lords",
        }
        for b_col, r_col, _ in _MONOTONIC_FIELDS:
            for col in (b_col, r_col):
                confirmed = _confirm_monotonic_column(
                    smoothed_cols[col],
                    min_agree=eff_agree,
                    confs=smoothed_confs[col],
                    clocks=seg_clocks,
                    col_kind=col_kinds.get(col),
                )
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
            updates: Dict[str, Any] = {}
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
