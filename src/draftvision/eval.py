"""Ground-truth evaluation harness for DraftVision match telemetry (T-0093)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class EventMetrics:
    event_type: str
    gt_count: int
    pred_count: int
    tp: int
    fp: int
    fn: int
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]
    mean_time_err_s: Optional[float]
    timed_tp: int = 0
    windowed_tp: int = 0


@dataclass(frozen=True)
class EvalReport:
    match_id: str
    draft_pick_accuracy: Optional[float]
    hud_kills_exact_rate: Optional[float]
    hud_turrets_exact_rate: Optional[float]
    hud_gold_within_3pct_rate: Optional[float]
    hud_gold_mae: Optional[float]
    hud_snapshots_read: Optional[int]
    hud_snapshots_total: Optional[int]
    event_metrics: Dict[str, EventMetrics]
    overall_precision: Optional[float]
    overall_recall: Optional[float]
    overall_f1: Optional[float]
    overall_timed_tp: int = 0
    overall_windowed_tp: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "match_id": self.match_id,
            "draft_pick_accuracy": self.draft_pick_accuracy,
            "hud_kills_exact_rate": self.hud_kills_exact_rate,
            "hud_turrets_exact_rate": self.hud_turrets_exact_rate,
            "hud_gold_within_3pct_rate": self.hud_gold_within_3pct_rate,
            "hud_gold_mae": self.hud_gold_mae,
            "hud_snapshots_read": self.hud_snapshots_read,
            "hud_snapshots_total": self.hud_snapshots_total,
            "event_metrics": {k: asdict(v) for k, v in self.event_metrics.items()},
            "overall_precision": self.overall_precision,
            "overall_recall": self.overall_recall,
            "overall_f1": self.overall_f1,
            "overall_timed_tp": self.overall_timed_tp,
            "overall_windowed_tp": self.overall_windowed_tp,
        }


def _prf(tp: int, fp: int, fn: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    if prec is not None and rec is not None and (prec + rec) > 0:
        f1 = round(2.0 * prec * rec / (prec + rec), 4)
    elif tp == 0 and (fp > 0 or fn > 0):
        f1 = 0.0
    else:
        f1 = None
    return (prec, rec, f1)


def _match_events_1to1_detailed(
    gt_items: Sequence[Dict],
    pred_items: Sequence[Dict],
    *,
    time_tolerance_s: float = 4.0,
    max_window_width_s: float = 60.0,
) -> Tuple[int, int, int, int, int, Optional[float]]:
    """Greedy closest-in-time 1-to-1 matcher separating timed and bounded-window matches (T-0145).

    Returns `(tp, timed_tp, windowed_tp, fp, fn, mean_err)`:
    - Timed matches count when `|pred_t - gt_t| <= time_tolerance_s`, contributing `|pred_t - gt_t|` to error.
    - Windowed matches (`game_clock_s is None` with `[clock_min_s, clock_max_s]`) count ONLY when
      `0 <= width <= max_window_width_s` and truth lies inside `[clock_min_s - 1, clock_max_s + 1]`,
      counted separately in `windowed_tp` with `width` as their time uncertainty (never 0.0).
    """
    used_pred: set[int] = set()
    errs: List[float] = []
    timed_tp = 0
    windowed_tp = 0

    for g in gt_items:
        g_t = g.get("game_clock_s")
        g_side = g.get("side")
        g_label = g.get("label")
        g_slot = g.get("slot")
        g_hero = g.get("hero")
        best_idx: Optional[int] = None
        best_err = float("inf")
        best_is_window = False
        for idx, p in enumerate(pred_items):
            if idx in used_pred:
                continue
            if g_side is not None and p.get("side") != g_side:
                continue
            if g_label is not None and (p.get("label") or "").lower() != str(g_label).lower():
                continue
            if g_slot is not None and p.get("slot") != g_slot:
                continue
            if g_hero is not None and (p.get("hero") or "").lower() != str(g_hero).lower():
                continue
            p_t = p.get("game_clock_s")
            if g_t is not None and p_t is not None:
                err = abs(float(p_t) - float(g_t))
                if err <= time_tolerance_s and (best_is_window or err < best_err):
                    best_err = err
                    best_idx = idx
                    best_is_window = False
            elif (
                g_t is not None
                and p_t is None
                and p.get("clock_min_s") is not None
                and p.get("clock_max_s") is not None
            ):
                lo = float(p["clock_min_s"])
                hi = float(p["clock_max_s"])
                width = hi - lo
                if 0.0 <= width <= max_window_width_s and (lo - 1.0) <= float(g_t) <= (hi + 1.0):
                    # Prefer exact timed matches over windowed matches; among windows prefer tightest width.
                    if best_idx is None or (best_is_window and width < best_err):
                        best_err = width
                        best_idx = idx
                        best_is_window = True
            elif g_t is None and p_t is None:
                best_err = 0.0
                best_idx = idx
                best_is_window = False
                break
        if best_idx is not None:
            used_pred.add(best_idx)
            errs.append(best_err)
            if best_is_window:
                windowed_tp += 1
            else:
                timed_tp += 1

    tp = timed_tp + windowed_tp
    fp = len(pred_items) - tp
    fn = len(gt_items) - tp
    mean_err = round(sum(errs) / len(errs), 3) if errs else None
    return (tp, timed_tp, windowed_tp, fp, fn, mean_err)


def _match_events_1to1(
    gt_items: Sequence[Dict],
    pred_items: Sequence[Dict],
    *,
    time_tolerance_s: float = 4.0,
    max_window_width_s: float = 60.0,
) -> Tuple[int, int, int, Optional[float]]:
    """Greedy closest-in-time 1-to-1 event matcher requiring matching side/label/slot/hero."""
    tp, _, _, fp, fn, mean_err = _match_events_1to1_detailed(
        gt_items,
        pred_items,
        time_tolerance_s=time_tolerance_s,
        max_window_width_s=max_window_width_s,
    )
    return (tp, fp, fn, mean_err)


def evaluate_match_against_gt(
    conn: sqlite3.Connection,
    match_id: str,
    gt: Dict,
    *,
    hud_clock_tolerance_s: float = 2.0,
    event_time_tolerance_s: float = 4.0,
    max_window_width_s: float = 60.0,
) -> EvalReport:
    """Evaluate persisted DraftVision tables for `match_id` against a ground-truth manifest."""
    # 1. Draft picks accuracy
    draft_acc: Optional[float] = None
    gt_draft = gt.get("draft") or {}
    gt_picks: List[Tuple[str, int, str]] = []
    for side in ("blue", "red"):
        for slot, hero in enumerate(gt_draft.get(f"{side}_picks") or ()):
            if hero:
                gt_picks.append((side, slot, str(hero).strip().lower()))
    if gt_picks:
        pred_players = {
            (r["side"], int(r["slot"])): (r["eff_hero"] or "").strip().lower()
            for r in conn.execute(
                "SELECT side, slot, COALESCE(hero, draft_hero) AS eff_hero FROM vod_players WHERE match_id = ?",
                (match_id,),
            )
        }
        hits = sum(1 for side, slot, h in gt_picks if pred_players.get((side, slot)) == h)
        draft_acc = round(hits / len(gt_picks), 4)

    # 2. HUD snapshot accuracy
    hud_rows = list(
        conn.execute(
            "SELECT * FROM vod_hud_frames WHERE match_id = ? AND is_valid = 1 AND game_clock_s IS NOT NULL ORDER BY game_clock_s",
            (match_id,),
        )
    )
    kills_checks: List[bool] = []
    turrets_checks: List[bool] = []
    gold_ok: List[bool] = []
    gold_errs: List[float] = []
    snapshots_read = 0
    snapshots_total = 0

    for snap in gt.get("hud_snapshots") or ():
        target_clk = float(snap["game_clock_s"])
        snapshots_total += 1
        row = None
        if hud_rows:
            nearest = min(hud_rows, key=lambda r: abs(float(r["game_clock_s"]) - target_clk))
            if abs(float(nearest["game_clock_s"]) - target_clk) <= hud_clock_tolerance_s:
                row = nearest
        if row is None:
            # A scoreboard moment the reader never captured counts as missed, not skipped (T-0129).
            for col in ("blue_kills", "red_kills"):
                if col in snap and snap[col] is not None:
                    kills_checks.append(False)
            for col in ("blue_turrets", "red_turrets"):
                if col in snap and snap[col] is not None:
                    turrets_checks.append(False)
            for col in ("blue_gold", "red_gold"):
                if col in snap and snap[col] is not None:
                    gold_ok.append(False)
            continue
        snapshots_read += 1
        for col in ("blue_kills", "red_kills"):
            if col in snap and snap[col] is not None:
                kills_checks.append(row[col] == int(snap[col]))
        for col in ("blue_turrets", "red_turrets"):
            if col in snap and snap[col] is not None:
                turrets_checks.append(row[col] == int(snap[col]))
        for col in ("blue_gold", "red_gold"):
            if col in snap and snap[col] is not None and row[col] is not None:
                gt_g = float(snap[col])
                err = abs(float(row[col]) - gt_g)
                gold_errs.append(err)
                gold_ok.append((err / max(1.0, gt_g)) <= 0.03)
            elif col in snap and snap[col] is not None:
                gold_ok.append(False)

    kills_rate = round(sum(kills_checks) / len(kills_checks), 4) if kills_checks else None
    turrets_rate = round(sum(turrets_checks) / len(turrets_checks), 4) if turrets_checks else None
    gold_rate = round(sum(gold_ok) / len(gold_ok), 4) if gold_ok else None
    gold_mae = round(sum(gold_errs) / len(gold_errs), 1) if gold_errs else None

    # 3. Discrete events across vod_events, vod_spell_events, and vod_item_purchases.
    # Draft rows live in vod_events but are scored by the draft section, not as events (T-0129).
    pred_by_type: Dict[str, List[Dict]] = {}
    for r in conn.execute(
        "SELECT event_type, side, game_clock_s, actor_hero, actor_slot, payload_json FROM vod_events "
        "WHERE match_id = ? AND event_type NOT IN ('DRAFT_PICK', 'DRAFT_BAN')",
        (match_id,),
    ):
        payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
        pred_by_type.setdefault(r["event_type"], []).append(
            {
                "side": r["side"],
                "game_clock_s": r["game_clock_s"],
                "label": r["actor_hero"],
                "slot": r["actor_slot"],
                "clock_min_s": payload.get("clock_min_s"),
                "clock_max_s": payload.get("clock_max_s"),
            }
        )
    for r in conn.execute(
        "SELECT event_type, side, game_clock_s, t_cast_s, spell_name, COALESCE(hud_slot, slot) AS eff_slot, hero "
        "FROM vod_spell_events WHERE match_id = ?",
        (match_id,),
    ):
        t_val = r["t_cast_s"] if r["t_cast_s"] is not None else r["game_clock_s"]
        pred_by_type.setdefault(r["event_type"], []).append(
            {
                "side": r["side"],
                "game_clock_s": t_val,
                "label": r["spell_name"],
                "slot": r["eff_slot"],
                "hero": r["hero"],
            }
        )
    for r in conn.execute(
        "SELECT action, side, game_clock_s, item_name, COALESCE(hud_slot, slot) AS eff_slot, hero "
        "FROM vod_item_purchases WHERE match_id = ?",
        (match_id,),
    ):
        ev_type = {
            "bought": "ITEM_BOUGHT",
            "upgraded": "ITEM_UPGRADED",
            "sold": "ITEM_SOLD",
            "unknown": "ITEM_SEEN",
        }[r["action"]]
        pred_by_type.setdefault(ev_type, []).append(
            {
                "side": r["side"],
                "game_clock_s": r["game_clock_s"],
                "label": r["item_name"],
                "slot": r["eff_slot"],
                "hero": r["hero"],
            }
        )

    gt_by_type: Dict[str, List[Dict]] = {}
    for item in gt.get("events") or ():
        gt_by_type.setdefault(str(item["event_type"]), []).append(item)

    # The truth file declares which event types it covers fully. Within coverage, a stored row
    # with no truth counterpart is an invention; outside coverage the evaluator stays silent.
    # A file without the declaration covers every type it or the database shows (T-0129).
    covered_arg = gt.get("covered_event_types")
    seen_types = set(gt_by_type.keys()) | set(pred_by_type.keys())
    covered = set(covered_arg) if covered_arg is not None else seen_types
    all_types = sorted((seen_types & covered) | set(gt_by_type.keys()) | covered)
    metrics: Dict[str, EventMetrics] = {}
    tot_tp = tot_timed = tot_windowed = tot_fp = tot_fn = 0
    for ev_type in all_types:
        g_list = gt_by_type.get(ev_type, [])
        p_list = pred_by_type.get(ev_type, [])
        tp, timed_tp, windowed_tp, fp, fn, mean_err = _match_events_1to1_detailed(
            g_list,
            p_list,
            time_tolerance_s=event_time_tolerance_s,
            max_window_width_s=max_window_width_s,
        )
        prec, rec, f1 = _prf(tp, fp, fn)
        metrics[ev_type] = EventMetrics(
            event_type=ev_type,
            gt_count=len(g_list),
            pred_count=len(p_list),
            tp=tp,
            fp=fp,
            fn=fn,
            precision=prec,
            recall=rec,
            f1=f1,
            mean_time_err_s=mean_err,
            timed_tp=timed_tp,
            windowed_tp=windowed_tp,
        )
        tot_tp += tp
        tot_timed += timed_tp
        tot_windowed += windowed_tp
        tot_fp += fp
        tot_fn += fn

    o_prec, o_rec, o_f1 = _prf(tot_tp, tot_fp, tot_fn)
    return EvalReport(
        match_id=match_id,
        draft_pick_accuracy=draft_acc,
        hud_kills_exact_rate=kills_rate,
        hud_turrets_exact_rate=turrets_rate,
        hud_gold_within_3pct_rate=gold_rate,
        hud_gold_mae=gold_mae,
        hud_snapshots_read=snapshots_read,
        hud_snapshots_total=snapshots_total,
        event_metrics=metrics,
        overall_precision=o_prec,
        overall_recall=o_rec,
        overall_f1=o_f1,
        overall_timed_tp=tot_timed,
        overall_windowed_tp=tot_windowed,
    )


def evaluate_match_from_file(
    conn: sqlite3.Connection,
    match_id: str,
    gt_path: Path | str,
    *,
    event_time_tolerance_s: float = 4.0,
    max_window_width_s: float = 60.0,
) -> EvalReport:
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    return evaluate_match_against_gt(
        conn,
        match_id,
        gt,
        event_time_tolerance_s=event_time_tolerance_s,
        max_window_width_s=max_window_width_s,
    )
