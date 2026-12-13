"""Unified discrete event extractor for core kills, objectives, teamfights, gold swings, and pauses.

Domain contract:
- `TURRET_DESTROYED.side` is the **taker** (the team whose top-bar turrets-destroyed count increased,
  e.g. `blue_turrets` increment -> `side="blue"`, meaning Blue destroyed a Red turret).
- Kills observed across a non-valid cutaway/gap are tagged with `[clock_min_s, clock_max_s]` and
  `uncertain_window=True`, and are excluded from `TEAMFIGHT_WINDOW` clustering.
- `TEAMFIGHT_WINDOW.payload["net_gold_swing"]` is `None` when all clustered kills share a single
  timestamp or either gold reading is missing (never a fabricated `0`).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from draftvision.ocr.hud import (
    HUDFrameReading,
    load_hud_frames_from_db,
    update_smoothed_hud_frames_in_db,
)
from draftvision.ocr.smoother import _split_game_segments, smooth_hud_series

DERIVED_HUD_EVENT_TYPES = (
    "FIRST_BLOOD",
    "KILL",
    "TURRET_DESTROYED",
    "TURTLE_TAKEN",
    "LORD_TAKEN",
    "TEAMFIGHT_WINDOW",
    "GOLD_SWING",
    "PAUSE",
    "RESUME",
)


@dataclass(frozen=True)
class VodEvent:
    event_type: str
    game_clock_s: Optional[float]
    vod_time_s: float
    side: Optional[str] = None
    actor_slot: Optional[int] = None
    actor_hero: Optional[str] = None
    target_hero: Optional[str] = None
    confidence: Optional[float] = None
    dedup_key: Optional[str] = None
    payload: Optional[Dict] = None

    def as_dict(self) -> Dict:
        return asdict(self)


def _key_prefix(game_idx: int) -> str:
    return "" if game_idx == 0 else f"g{game_idx}:"


def extract_core_events(
    frames: Sequence[HUDFrameReading],
    *,
    teamfight_window_s: float = 15.0,
    gold_swing_window_s: float = 60.0,
    gold_swing_threshold: int = 2500,
    cutaway_gap_s: float = 5.0,
) -> List[VodEvent]:
    """Derive canonical match events per game segment with deterministic rerun-convergent dedup keys."""
    events: List[VodEvent] = []
    segments = _split_game_segments(frames)

    for seg_idx, seg_indices in enumerate(segments):
        prefix = _key_prefix(seg_idx)
        in_pause = False
        first_blood_seen = False
        prev_counters: Dict[str, Optional[int]] = {
            "blue_kills": None,
            "red_kills": None,
            "blue_turrets": None,
            "red_turrets": None,
            "blue_turtles": None,
            "red_turtles": None,
            "blue_lords": None,
            "red_lords": None,
        }
        counter_last_clock: Dict[str, Optional[float]] = {k: None for k in prev_counters}
        counter_had_cutaway: Dict[str, bool] = {k: False for k in prev_counters}
        kill_records: List[Dict] = []
        gold_points: List[Dict] = []

        for idx in seg_indices:
            f = frames[idx]
            if f.scene == "PAUSE":
                if not in_pause:
                    in_pause = True
                    p_vod = f.pause_started_vod_s if f.pause_started_vod_s is not None else f.vod_time_s
                    bucket = int(round(p_vod // 10.0 * 10.0))
                    events.append(
                        VodEvent(
                            event_type="PAUSE",
                            game_clock_s=None,
                            vod_time_s=p_vod,
                            dedup_key=f"{prefix}pause:{bucket}",
                        )
                    )
                for c_key in counter_had_cutaway:
                    counter_had_cutaway[c_key] = True
                continue
            if in_pause and f.scene in ("IN_GAME", "SCOREBOARD") and f.is_valid:
                in_pause = False
                bucket = int(round(f.vod_time_s // 10.0 * 10.0))
                events.append(
                    VodEvent(
                        event_type="RESUME",
                        game_clock_s=f.game_clock_s,
                        vod_time_s=f.vod_time_s,
                        dedup_key=f"{prefix}resume:{bucket}",
                    )
                )

            if not f.is_valid:
                for c_key in counter_had_cutaway:
                    counter_had_cutaway[c_key] = True
                continue

            gold_diff = (
                (f.blue_gold - f.red_gold)
                if (f.blue_gold is not None and f.red_gold is not None)
                else None
            )
            if f.game_clock_s is not None and gold_diff is not None:
                gold_points.append(
                    {
                        "clock_s": f.game_clock_s,
                        "vod_time_s": f.vod_time_s,
                        "gold_diff": gold_diff,
                        "confidence": f.gold_confidence,
                    }
                )

            # Check simultaneous 0-0 -> >0, >0 BEFORE per-side kill loop so Blue is NEVER falsely credited (T-0122).
            b_prev_k = prev_counters["blue_kills"]
            r_prev_k = prev_counters["red_kills"]
            if (
                not first_blood_seen
                and b_prev_k == 0
                and r_prev_k == 0
                and f.blue_kills is not None
                and f.red_kills is not None
                and f.blue_kills > 0
                and f.red_kills > 0
            ):
                first_blood_seen = True
                b_cut = (
                    counter_last_clock["blue_kills"] is not None
                    and f.game_clock_s is not None
                    and counter_had_cutaway["blue_kills"]
                    and (f.game_clock_s - counter_last_clock["blue_kills"]) > cutaway_gap_s
                )
                r_cut = (
                    counter_last_clock["red_kills"] is not None
                    and f.game_clock_s is not None
                    and counter_had_cutaway["red_kills"]
                    and (f.game_clock_s - counter_last_clock["red_kills"]) > cutaway_gap_s
                )
                both_cut = b_cut or r_cut
                fb_payload: Dict = {
                    "ambiguous_simultaneous": True,
                    "blue_kills_after": f.blue_kills,
                    "red_kills_after": f.red_kills,
                }
                if both_cut:
                    clks = [c for c in (counter_last_clock["blue_kills"], counter_last_clock["red_kills"]) if c is not None]
                    fb_payload["clock_min_s"] = min(clks) if clks else None
                    fb_payload["clock_max_s"] = f.game_clock_s
                    fb_payload["uncertain_window"] = True
                events.append(
                    VodEvent(
                        event_type="FIRST_BLOOD",
                        game_clock_s=None if both_cut else f.game_clock_s,
                        vod_time_s=f.vod_time_s,
                        side=None,
                        confidence=f.kills_confidence,
                        dedup_key=f"{prefix}first_blood",
                        payload=fb_payload,
                    )
                )

            for side, col in (("blue", "blue_kills"), ("red", "red_kills")):
                val = getattr(f, col)
                if val is None:
                    continue
                prev = prev_counters[col]
                other_col = "red_kills" if side == "blue" else "blue_kills"
                other_prev = prev_counters[other_col]
                col_last_clk = counter_last_clock[col]
                col_cutaway = (
                    col_last_clk is not None
                    and f.game_clock_s is not None
                    and counter_had_cutaway[col]
                    and (f.game_clock_s - col_last_clk) > cutaway_gap_s
                )
                if prev is not None and val > prev:
                    delta = val - prev
                    # FIRST_BLOOD requires BOTH sides explicitly observed at 0 (never treat unread NULL as 0).
                    if not first_blood_seen and prev == 0 and other_prev == 0:
                        first_blood_seen = True
                        fb_payload = {"kills_after": val}
                        if col_cutaway:
                            fb_payload["clock_min_s"] = col_last_clk
                            fb_payload["clock_max_s"] = f.game_clock_s
                            fb_payload["uncertain_window"] = True
                        events.append(
                            VodEvent(
                                event_type="FIRST_BLOOD",
                                game_clock_s=None if col_cutaway else f.game_clock_s,
                                vod_time_s=f.vod_time_s,
                                side=side,
                                confidence=f.kills_confidence,
                                dedup_key=f"{prefix}first_blood",
                                payload=fb_payload,
                            )
                        )
                    for k_num in range(prev + 1, val + 1):
                        k_payload: Dict = {"team_kills": k_num, "batch_delta": delta}
                        if col_cutaway:
                            k_payload["clock_min_s"] = col_last_clk
                            k_payload["clock_max_s"] = f.game_clock_s
                            k_payload["uncertain_window"] = True
                        events.append(
                            VodEvent(
                                event_type="KILL",
                                game_clock_s=None if col_cutaway else f.game_clock_s,
                                vod_time_s=f.vod_time_s,
                                side=side,
                                confidence=f.kills_confidence,
                                dedup_key=f"{prefix}kill:{side}:{k_num}",
                                payload=k_payload,
                            )
                        )
                        if f.game_clock_s is not None and not col_cutaway:
                            kill_records.append(
                                {
                                    "clock_s": f.game_clock_s,
                                    "vod_time_s": f.vod_time_s,
                                    "side": side,
                                    "gold_diff": gold_diff,
                                    "confidence": f.kills_confidence,
                                }
                            )
                elif prev is None and val > 0:
                    first_blood_seen = True
                prev_counters[col] = val
                if f.game_clock_s is not None:
                    counter_last_clock[col] = f.game_clock_s
                counter_had_cutaway[col] = False

            objective_specs = (
                ("blue_turrets", "blue", "TURRET_DESTROYED", f.turrets_confidence),
                ("red_turrets", "red", "TURRET_DESTROYED", f.turrets_confidence),
                ("blue_turtles", "blue", "TURTLE_TAKEN", f.turtles_confidence),
                ("red_turtles", "red", "TURTLE_TAKEN", f.turtles_confidence),
                ("blue_lords", "blue", "LORD_TAKEN", f.lords_confidence),
                ("red_lords", "red", "LORD_TAKEN", f.lords_confidence),
            )
            for col, side, ev_type, conf in objective_specs:
                val = getattr(f, col)
                if val is None:
                    continue
                prev = prev_counters[col]
                col_last_clk = counter_last_clock[col]
                col_cutaway = (
                    col_last_clk is not None
                    and f.game_clock_s is not None
                    and counter_had_cutaway[col]
                    and (f.game_clock_s - col_last_clk) > cutaway_gap_s
                )
                if prev is not None and val > prev:
                    for count_num in range(prev + 1, val + 1):
                        obj_payload: Dict = {"count": count_num, "gold_diff": gold_diff}
                        if ev_type == "TURRET_DESTROYED":
                            obj_payload["side_role"] = "taker"
                        if col_cutaway:
                            obj_payload["clock_min_s"] = col_last_clk
                            obj_payload["clock_max_s"] = f.game_clock_s
                            obj_payload["uncertain_window"] = True
                        events.append(
                            VodEvent(
                                event_type=ev_type,
                                game_clock_s=None if col_cutaway else f.game_clock_s,
                                vod_time_s=f.vod_time_s,
                                side=side,
                                confidence=conf,
                                dedup_key=f"{prefix}{ev_type.lower()}:{side}:{count_num}",
                                payload=obj_payload,
                            )
                        )
                prev_counters[col] = val
                if f.game_clock_s is not None:
                    counter_last_clock[col] = f.game_clock_s
                counter_had_cutaway[col] = False

        # Cluster >= 2 non-cutaway kills within `teamfight_window_s` into TEAMFIGHT_WINDOW events.
        if kill_records:
            clusters: List[List[Dict]] = [[kill_records[0]]]
            for rec in kill_records[1:]:
                if rec["clock_s"] - clusters[-1][-1]["clock_s"] <= teamfight_window_s:
                    clusters[-1].append(rec)
                else:
                    clusters.append([rec])
            for cluster in clusters:
                if len(cluster) < 2:
                    continue
                b_k = sum(1 for r in cluster if r["side"] == "blue")
                r_k = sum(1 for r in cluster if r["side"] == "red")
                start_clk = cluster[0]["clock_s"]
                end_clk = cluster[-1]["clock_s"]
                start_gd = cluster[0]["gold_diff"]
                end_gd = cluster[-1]["gold_diff"]
                net_swing = (
                    (end_gd - start_gd)
                    if (end_clk > start_clk and start_gd is not None and end_gd is not None)
                    else None
                )
                winner = "blue" if b_k > r_k else ("red" if r_k > b_k else None)
                confs = [r["confidence"] for r in cluster if r["confidence"] is not None]
                bucket = int(round((start_clk // teamfight_window_s) * teamfight_window_s))
                events.append(
                    VodEvent(
                        event_type="TEAMFIGHT_WINDOW",
                        game_clock_s=start_clk,
                        vod_time_s=cluster[0]["vod_time_s"],
                        side=winner,
                        confidence=round(min(confs), 4) if confs else None,
                        dedup_key=f"{prefix}teamfight:{bucket}",
                        payload={
                            "start_clock_s": start_clk,
                            "end_clock_s": end_clk,
                            "blue_kills": b_k,
                            "red_kills": r_k,
                            "casualty_diff": b_k - r_k,
                            "net_gold_swing": net_swing,
                        },
                    )
                )

        # Peak net-worth gold swings with non-maximum suppression and rerun-stable bucket keys.
        swing_candidates: List[Dict] = []
        left = 0
        for right, pt in enumerate(gold_points):
            while left < right and (pt["clock_s"] - gold_points[left]["clock_s"]) > gold_swing_window_s:
                left += 1
            if left < right and (pt["clock_s"] - gold_points[left]["clock_s"]) >= gold_swing_window_s * 0.5:
                delta = pt["gold_diff"] - gold_points[left]["gold_diff"]
                if abs(delta) >= gold_swing_threshold:
                    swing_candidates.append(
                        {
                            "clock_s": pt["clock_s"],
                            "vod_time_s": pt["vod_time_s"],
                            "start_clock_s": gold_points[left]["clock_s"],
                            "delta": delta,
                            "confidence": pt["confidence"],
                        }
                    )

        kept_swings: List[Dict] = []
        for cand in sorted(swing_candidates, key=lambda c: -abs(c["delta"])):
            if any(abs(cand["clock_s"] - k["clock_s"]) < gold_swing_window_s for k in kept_swings):
                continue
            kept_swings.append(cand)

        bucket_s = max(15.0, gold_swing_window_s / 2.0)
        for sw in sorted(kept_swings, key=lambda c: c["clock_s"]):
            side = "blue" if sw["delta"] > 0 else "red"
            bucket = int(round((sw["clock_s"] // bucket_s) * bucket_s))
            events.append(
                VodEvent(
                    event_type="GOLD_SWING",
                    game_clock_s=sw["clock_s"],
                    vod_time_s=sw["vod_time_s"],
                    side=side,
                    confidence=sw["confidence"],
                    dedup_key=f"{prefix}gold_swing:{side}:{bucket}",
                    payload={
                        "start_clock_s": sw["start_clock_s"],
                        "end_clock_s": sw["clock_s"],
                        "delta_gold_diff": sw["delta"],
                    },
                )
            )

    events.sort(key=lambda e: (e.vod_time_s, e.game_clock_s if e.game_clock_s is not None else -1.0, e.event_type))
    return events


def save_events_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    events: Sequence[VodEvent],
    *,
    commit: bool = True,
) -> int:
    """Persist discrete events idempotently into `vod_events`, converging on higher-confidence reruns."""
    changed = 0
    for ev in events:
        payload_str = json.dumps(ev.payload) if ev.payload is not None else None
        cur = conn.execute(
            """
            INSERT INTO vod_events (
                match_id, event_type, game_clock_s, vod_time_s,
                side, actor_slot, actor_hero, target_hero,
                confidence, dedup_key, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, dedup_key) DO UPDATE SET
                game_clock_s = COALESCE(excluded.game_clock_s, vod_events.game_clock_s),
                vod_time_s = excluded.vod_time_s,
                side = COALESCE(excluded.side, vod_events.side),
                confidence = CASE
                    WHEN excluded.confidence IS NOT NULL AND (vod_events.confidence IS NULL OR excluded.confidence > vod_events.confidence)
                    THEN excluded.confidence
                    ELSE vod_events.confidence
                END,
                payload_json = COALESCE(excluded.payload_json, vod_events.payload_json)
            WHERE (
                (excluded.confidence IS NOT NULL AND (vod_events.confidence IS NULL OR excluded.confidence > vod_events.confidence))
                OR (vod_events.game_clock_s IS NULL AND excluded.game_clock_s IS NOT NULL)
            )
            """,
            (
                match_id,
                ev.event_type,
                ev.game_clock_s,
                ev.vod_time_s,
                ev.side,
                ev.actor_slot,
                ev.actor_hero,
                ev.target_hero,
                ev.confidence,
                ev.dedup_key,
                payload_str,
            ),
        )
        changed += cur.rowcount
    if commit:
        conn.commit()
    return changed


def rebuild_derived_events(
    conn: sqlite3.Connection,
    match_id: str,
    *,
    smooth: bool = True,
    window: int = 3,
    min_agree: int = 3,
    teamfight_window_s: float = 15.0,
    gold_swing_window_s: float = 60.0,
    gold_swing_threshold: int = 2500,
    cutaway_gap_s: float = 5.0,
) -> List[VodEvent]:
    """Delete and rebuild all HUD-derived events from ALL stored `vod_hud_frames` in ONE transaction (T-0122).

    Ensures windowed runs, overlapping reruns, and corrected OCR passes converge to the exact
    same derived event set as a single whole-match pass (while preserving DRAFT_PICK/DRAFT_BAN/minimap events).
    """
    all_frames = load_hud_frames_from_db(conn, match_id, use_raw=True)
    processed = smooth_hud_series(all_frames, window=window, min_agree=min_agree) if smooth else all_frames
    events = extract_core_events(
        processed,
        teamfight_window_s=teamfight_window_s,
        gold_swing_window_s=gold_swing_window_s,
        gold_swing_threshold=gold_swing_threshold,
        cutaway_gap_s=cutaway_gap_s,
    )
    placeholders = ", ".join("?" for _ in DERIVED_HUD_EVENT_TYPES)
    with conn:
        # Preserve any minimap turret_id/owner_side/lane/tier metadata already attached to HUD TURRET_DESTROYED rows
        # so overlapping part reruns never lose turret enrichment from an earlier part (T-0142).
        prev_turret_meta: Dict[str, Dict] = {}
        for dkey, pjson in conn.execute(
            "SELECT dedup_key, payload_json FROM vod_events WHERE match_id = ? AND event_type = 'TURRET_DESTROYED'",
            (match_id,),
        ):
            if pjson:
                parsed = json.loads(pjson)
                meta = {k: parsed[k] for k in ("turret_id", "owner_side", "lane", "tier") if k in parsed}
                if meta:
                    prev_turret_meta[str(dkey)] = meta

        # T-0134 (W4): Persist smoothed counters & run-independent game_index back to vod_hud_frames
        # while keeping raw_counters_json untouched for future windowed reruns.
        if smooth:
            update_smoothed_hud_frames_in_db(conn, match_id, processed, commit=False)
        # T-0134 (S1): Delete ONLY HUD-derived rows; preserve minimap TURRET_DESTROYED rows
        # (whose keys use `turret_destroyed:blue_<lane>_<tier>` rather than `turret_destroyed:blue:<count>`).
        conn.execute(
            f"""
            DELETE FROM vod_events
            WHERE match_id = ?
              AND event_type IN ({placeholders})
              AND NOT (
                  event_type = 'TURRET_DESTROYED'
                  AND (
                      dedup_key LIKE 'turret\\_destroyed:blue\\_%' ESCAPE '\\'
                      OR dedup_key LIKE 'turret\\_destroyed:red\\_%' ESCAPE '\\'
                      OR dedup_key LIKE 'g%:turret\\_destroyed:blue\\_%' ESCAPE '\\'
                      OR dedup_key LIKE 'g%:turret\\_destroyed:red\\_%' ESCAPE '\\'
                  )
              )
            """,
            (match_id, *DERIVED_HUD_EVENT_TYPES),
        )
        merged_events: List[VodEvent] = []
        for ev in events:
            if ev.event_type == "TURRET_DESTROYED" and ev.dedup_key in prev_turret_meta:
                merged_pay = dict(ev.payload or {})
                merged_pay.update(prev_turret_meta[ev.dedup_key])
                merged_events.append(
                    VodEvent(
                        event_type=ev.event_type,
                        game_clock_s=ev.game_clock_s,
                        vod_time_s=ev.vod_time_s,
                        side=ev.side,
                        actor_slot=ev.actor_slot,
                        actor_hero=ev.actor_hero,
                        target_hero=ev.target_hero,
                        confidence=ev.confidence,
                        dedup_key=ev.dedup_key,
                        payload=merged_pay,
                    )
                )
            else:
                merged_events.append(ev)
        save_events_to_db(conn, match_id, merged_events, commit=False)
    return merged_events


def reconcile_final_kills_from_postgame(
    conn: sqlite3.Connection,
    match_id: str,
    *,
    max_tail_delta: int = 5,
    commit: bool = True,
) -> List[VodEvent]:
    """Reconcile end-of-game HUD kill count and KILL events with verified results-screen kills (T-0252).

    Only applies when all 5 player kill counts on `side` and all 5 player death counts on the
    opponent side are non-null in `vod_player_postgame`, `0 <= opp_deaths - pg_kills <= 2`, and
    the final live HUD count lags `pg_kills` by a plausible final-fight delta (`1 <= delta <= max_tail_delta`).
    Never invents game clock timestamps (`game_clock_s=None`, `uncertain_window=True`).
    """
    pg_rows = conn.execute(
        "SELECT side, kills, deaths, confidence, field_confidences_json "
        "FROM vod_player_postgame WHERE match_id = ?",
        (match_id,),
    ).fetchall()
    if not pg_rows:
        return []

    kills_by_side: Dict[str, List[int]] = {"blue": [], "red": []}
    deaths_by_side: Dict[str, List[int]] = {"blue": [], "red": []}
    confs_by_side: Dict[str, List[float]] = {"blue": [], "red": []}
    for side, k_val, d_val, conf_val, fc_json in pg_rows:
        s_str = str(side)
        if s_str not in kills_by_side:
            continue
        if k_val is not None:
            kills_by_side[s_str].append(int(k_val))
        if d_val is not None:
            deaths_by_side[s_str].append(int(d_val))
        kda_c: Optional[float] = float(conf_val) if conf_val is not None else None
        if fc_json:
            try:
                fc = json.loads(fc_json)
                if isinstance(fc, dict) and fc.get("kda") is not None:
                    kda_c = float(fc["kda"])
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        if kda_c is not None:
            confs_by_side[s_str].append(kda_c)

    last_live = conn.execute(
        """
        SELECT frame_idx, vod_time_s, game_clock_s, game_index,
               blue_kills, red_kills, kills_confidence
        FROM vod_hud_frames
        WHERE match_id = ? AND is_valid = 1
        ORDER BY frame_idx DESC
        LIMIT 1
        """,
        (match_id,),
    ).fetchone()
    if last_live is None:
        return []

    last_fidx = int(last_live[0])
    last_vod_s = float(last_live[1])
    last_clk_s = float(last_live[2]) if last_live[2] is not None else None
    last_gidx = int(last_live[3] or 0)
    prefix = _key_prefix(last_gidx)

    added_events: List[VodEvent] = []
    hud_updates: Dict[str, int] = {}
    update_confs: List[float] = []
    if last_live[6] is not None:
        update_confs.append(float(last_live[6]))

    for side, col in (("blue", "blue_kills"), ("red", "red_kills")):
        opp = "red" if side == "blue" else "blue"
        if len(kills_by_side[side]) != 5 or len(deaths_by_side[opp]) != 5:
            continue
        pg_kills = sum(kills_by_side[side])
        opp_deaths = sum(deaths_by_side[opp])
        if not (0 <= (opp_deaths - pg_kills) <= 2):
            continue

        row_max = conn.execute(
            f"SELECT MAX({col}) FROM vod_hud_frames WHERE match_id = ? AND is_valid = 1 AND game_index = ?",
            (match_id, last_gidx),
        ).fetchone()
        hud_k = int(row_max[0]) if (row_max and row_max[0] is not None) else None
        if hud_k is None:
            continue
        delta = pg_kills - hud_k
        if not (1 <= delta <= max_tail_delta):
            continue

        pg_conf = round(min(confs_by_side[side]), 4) if confs_by_side[side] else None
        if pg_conf is not None:
            update_confs.append(pg_conf)
        hud_updates[col] = pg_kills
        for k_num in range(hud_k + 1, pg_kills + 1):
            payload: Dict = {
                "team_kills": k_num,
                "batch_delta": delta,
                "uncertain_window": True,
                "source": "postgame_reconcile",
            }
            if last_clk_s is not None:
                payload["clock_min_s"] = last_clk_s
            added_events.append(
                VodEvent(
                    event_type="KILL",
                    game_clock_s=None,
                    vod_time_s=last_vod_s,
                    side=side,
                    confidence=pg_conf,
                    dedup_key=f"{prefix}kill:{side}:{k_num}",
                    payload=payload,
                )
            )

    if not hud_updates:
        return []

    new_k_conf = round(min(update_confs), 4) if update_confs else None
    set_clauses = [f"{c} = ?" for c in hud_updates]
    params: List[object] = list(hud_updates.values())
    if new_k_conf is not None:
        set_clauses.append("kills_confidence = ?")
        params.append(new_k_conf)
    params.extend([match_id, last_fidx])
    conn.execute(
        f"UPDATE vod_hud_frames SET {', '.join(set_clauses)} WHERE match_id = ? AND frame_idx = ?",
        tuple(params),
    )
    if added_events:
        save_events_to_db(conn, match_id, added_events, commit=False)
    if commit:
        conn.commit()
    return added_events
