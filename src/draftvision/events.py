"""Unified discrete event extractor for core kills, objectives, teamfights, gold swings, and pauses."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from draftvision.ocr.hud import HUDFrameReading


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


def extract_core_events(
    frames: Sequence[HUDFrameReading],
    *,
    teamfight_window_s: float = 15.0,
    gold_swing_window_s: float = 60.0,
    gold_swing_threshold: int = 2500,
) -> List[VodEvent]:
    """
    Derive canonical match events from a temporally smoothed HUDFrameReading sequence.

    Emits `FIRST_BLOOD`, `KILL`, `TURRET_DESTROYED`, `TURTLE_TAKEN`, `LORD_TAKEN`,
    `TEAMFIGHT_WINDOW`, `GOLD_SWING`, `PAUSE`, and `RESUME`, each with a deterministic
    `dedup_key` for idempotent SQLite persistence.
    """
    events: List[VodEvent] = []

    prev_scene: Optional[str] = None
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
    kill_records: List[Dict] = []
    gold_points: List[Dict] = []

    for f in frames:
        if prev_scene != "PAUSE" and f.scene == "PAUSE":
            events.append(
                VodEvent(
                    event_type="PAUSE",
                    game_clock_s=f.game_clock_s,
                    vod_time_s=f.vod_time_s,
                    dedup_key=f"pause:{f.frame_idx}",
                )
            )
        elif prev_scene == "PAUSE" and f.scene in ("IN_GAME", "SCOREBOARD"):
            events.append(
                VodEvent(
                    event_type="RESUME",
                    game_clock_s=f.game_clock_s,
                    vod_time_s=f.vod_time_s,
                    dedup_key=f"resume:{f.frame_idx}",
                )
            )
        prev_scene = f.scene

        if not f.is_valid:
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

        # Kills & First Blood
        for side, col in (("blue", "blue_kills"), ("red", "red_kills")):
            val = getattr(f, col)
            if val is None:
                continue
            prev = prev_counters[col]
            if prev is not None and val > prev:
                delta = val - prev
                other_prev = prev_counters["red_kills" if side == "blue" else "blue_kills"]
                if not first_blood_seen and prev == 0 and (other_prev is None or other_prev == 0):
                    first_blood_seen = True
                    events.append(
                        VodEvent(
                            event_type="FIRST_BLOOD",
                            game_clock_s=f.game_clock_s,
                            vod_time_s=f.vod_time_s,
                            side=side,
                            confidence=f.kills_confidence,
                            dedup_key="first_blood",
                            payload={"kills_after": val},
                        )
                    )
                for k_num in range(prev + 1, val + 1):
                    events.append(
                        VodEvent(
                            event_type="KILL",
                            game_clock_s=f.game_clock_s,
                            vod_time_s=f.vod_time_s,
                            side=side,
                            confidence=f.kills_confidence,
                            dedup_key=f"kill:{side}:{k_num}",
                            payload={"team_kills": k_num, "batch_delta": delta},
                        )
                    )
                    if f.game_clock_s is not None:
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

        # Turrets, Turtles, Lords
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
            if prev is not None and val > prev:
                for count_num in range(prev + 1, val + 1):
                    events.append(
                        VodEvent(
                            event_type=ev_type,
                            game_clock_s=f.game_clock_s,
                            vod_time_s=f.vod_time_s,
                            side=side,
                            confidence=conf,
                            dedup_key=f"{ev_type.lower()}:{side}:{count_num}",
                            payload={"count": count_num, "gold_diff": gold_diff},
                        )
                    )
            prev_counters[col] = val

    # Cluster >= 2 kills within `teamfight_window_s` into TEAMFIGHT_WINDOW events.
    if kill_records:
        clusters: List[List[Dict]] = [[kill_records[0]]]
        for rec in kill_records[1:]:
            if rec["clock_s"] - clusters[-1][-1]["clock_s"] <= teamfight_window_s:
                clusters[-1].append(rec)
            else:
                clusters.append([rec])
        for c_idx, cluster in enumerate(clusters):
            if len(cluster) < 2:
                continue
            b_k = sum(1 for r in cluster if r["side"] == "blue")
            r_k = sum(1 for r in cluster if r["side"] == "red")
            start_gd = cluster[0]["gold_diff"]
            end_gd = cluster[-1]["gold_diff"]
            net_swing = (end_gd - start_gd) if (start_gd is not None and end_gd is not None) else None
            winner = "blue" if b_k > r_k else ("red" if r_k > b_k else None)
            confs = [r["confidence"] for r in cluster if r["confidence"] is not None]
            events.append(
                VodEvent(
                    event_type="TEAMFIGHT_WINDOW",
                    game_clock_s=cluster[0]["clock_s"],
                    vod_time_s=cluster[0]["vod_time_s"],
                    side=winner,
                    confidence=round(min(confs), 4) if confs else None,
                    dedup_key=f"teamfight:{int(round(cluster[0]['clock_s']))}:{c_idx}",
                    payload={
                        "start_clock_s": cluster[0]["clock_s"],
                        "end_clock_s": cluster[-1]["clock_s"],
                        "blue_kills": b_k,
                        "red_kills": r_k,
                        "casualty_diff": b_k - r_k,
                        "net_gold_swing": net_swing,
                    },
                )
            )

    # Peak 60s net-worth gold swings with non-maximum suppression.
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

    for sw in sorted(kept_swings, key=lambda c: c["clock_s"]):
        side = "blue" if sw["delta"] > 0 else "red"
        events.append(
            VodEvent(
                event_type="GOLD_SWING",
                game_clock_s=sw["clock_s"],
                vod_time_s=sw["vod_time_s"],
                side=side,
                confidence=sw["confidence"],
                dedup_key=f"gold_swing:{side}:{int(round(sw['clock_s']))}",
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
) -> int:
    """Persist discrete events idempotently into `vod_events` via `dedup_key`."""
    inserted = 0
    for ev in events:
        cur = conn.execute(
            """
            INSERT INTO vod_events (
                match_id, event_type, game_clock_s, vod_time_s,
                side, actor_slot, actor_hero, target_hero,
                confidence, dedup_key, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, dedup_key) DO NOTHING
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
                json.dumps(ev.payload) if ev.payload is not None else None,
            ),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted
