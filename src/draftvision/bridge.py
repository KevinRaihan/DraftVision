"""Isolated DraftPicks mlbb.db bridge joining VOD telemetry via canonical draft fingerprints (T-0093)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from draftvision.schema import DDL, TABLE_NAMES, draft_fingerprints


@dataclass(frozen=True)
class BridgeMatchResult:
    game_key: Optional[str]
    match_method: Optional[str]  # 'fp_full' | 'fp_picks' | 'fp_unordered' | None
    candidate_count: int
    tournament: Optional[str] = None
    date: Optional[str] = None


@dataclass(frozen=True)
class BridgeExportSummary:
    match_id: str
    draftpicks_game_key: Optional[str]
    match_method: Optional[str]
    rows_exported: Dict[str, int]
    refusal: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _safe_json_list(raw: Optional[str]) -> List[Optional[str]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return list(parsed) if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def find_draftpicks_game_key(
    dp_conn: sqlite3.Connection,
    *,
    fp_picks: Optional[str],
    fp_full: Optional[str] = None,
    fp_unordered: Optional[str] = None,
    tournament_hint: Optional[str] = None,
    team_hints: Sequence[Optional[str]] = (),
) -> BridgeMatchResult:
    """Resolve a DraftVision match onto a unique `game.game_key` in DraftPicks `mlbb.db`.

    Checks `fp_full` -> `fp_picks` -> `fp_unordered` (for `side_known=0` rows). Returns
    `game_key=None` on ambiguity (> 1 candidate) to enforce ADR-0007. A `side_known=1`
    game whose picks only match unordered means the VOD sides contradict DraftPicks:
    no key, method `swapped_sides`. Team hints veto candidates they contradict (T-0130).
    """
    if not any((fp_full, fp_picks, fp_unordered)):
        return BridgeMatchResult(None, None, 0)

    sql = (
        "SELECT game_key, tournament, date, team1, team2, side_known, blue_team_index, "
        "team1_picks, team2_picks, team1_bans, team2_bans FROM game"
    )
    params: List[object] = []
    if tournament_hint:
        sql += " WHERE lower(COALESCE(tournament, '')) LIKE ?"
        params.append(f"%{tournament_hint.strip().lower()}%")

    full_hits: List[Tuple[str, Optional[str], Optional[str], str, str]] = []
    picks_hits: List[Tuple[str, Optional[str], Optional[str], str, str]] = []
    unord_hits: List[Tuple[str, Optional[str], Optional[str], str, str]] = []
    swap_hits: List[Tuple[str, Optional[str], Optional[str], str, str]] = []

    for row in dp_conn.execute(sql, params):
        (
            game_key_raw,
            tournament_raw,
            date_raw,
            team1_raw,
            team2_raw,
            side_known_raw,
            b_idx,
            t1_p_raw,
            t2_p_raw,
            t1_b_raw,
            t2_b_raw,
        ) = row
        t1_p = _safe_json_list(t1_p_raw)
        t2_p = _safe_json_list(t2_p_raw)
        t1_b = _safe_json_list(t1_b_raw)
        t2_b = _safe_json_list(t2_b_raw)
        if len(t1_p) != 5 or len(t2_p) != 5:
            continue

        side_known = int(side_known_raw or 0)
        if side_known == 1 and b_idx == 2:
            bp, rp, bb, rb = t2_p, t1_p, t2_b, t1_b
        else:
            bp, rp, bb, rb = t1_p, t2_p, t1_b, t2_b

        fps = draft_fingerprints(bp, rp, bb, rb)
        rec = (str(game_key_raw), tournament_raw, date_raw, str(team1_raw or ""), str(team2_raw or ""))

        if side_known == 1 and fp_full and fps.fp_full == fp_full:
            full_hits.append(rec)
        if side_known == 1 and fp_picks and fps.fp_picks == fp_picks:
            picks_hits.append(rec)
        if fp_unordered and fps.fp_unordered == fp_unordered:
            if side_known == 0:
                unord_hits.append(rec)
            elif not (fp_picks and fps.fp_picks == fp_picks):
                swap_hits.append(rec)

    clean_teams = {t.strip().lower() for t in team_hints if t and t.strip()}

    def _vetoed(candidates: List[Tuple[str, Optional[str], Optional[str], str, str]]):
        if not clean_teams:
            return candidates
        kept = []
        for c in candidates:
            names = (c[3].lower(), c[4].lower())
            if all(any(th in nm or nm in th for nm in names if nm) for th in clean_teams):
                kept.append(c)
        return kept

    full_hits = _vetoed(full_hits)
    picks_hits = _vetoed(picks_hits)
    unord_hits = _vetoed(unord_hits)

    def _narrow(candidates: List[Tuple[str, Optional[str], Optional[str], str, str]], method: str) -> Optional[BridgeMatchResult]:
        if not candidates:
            return None
        if len(candidates) == 1:
            g = candidates[0]
            return BridgeMatchResult(g[0], method, 1, g[1], g[2])
        if clean_teams:
            filtered = [
                c for c in candidates
                if any(th in c[3].lower() or th in c[4].lower() for th in clean_teams)
            ]
            if len(filtered) == 1:
                g = filtered[0]
                return BridgeMatchResult(g[0], method, 1, g[1], g[2])
        return BridgeMatchResult(None, None, len(candidates))

    for hits, method in ((full_hits, "fp_full"), (picks_hits, "fp_picks"), (unord_hits, "fp_unordered")):
        res = _narrow(hits, method)
        if res is not None:
            return res
    if swap_hits:
        return BridgeMatchResult(None, "swapped_sides", len(swap_hits))
    return BridgeMatchResult(None, None, 0)


def export_to_draftpicks_db(
    src_conn: sqlite3.Connection,
    dst_db_path: Path | str,
    match_id: str,
    *,
    tournament_hint: Optional[str] = None,
) -> BridgeExportSummary:
    """Export one `match_id` from a DraftVision DB into isolated `vod_*` tables on DraftPicks `mlbb.db`.

    Never modifies DraftPicks's native `game`, `hero`, `hero_change`, `ingest_run`, or `patch` tables.
    """
    src_conn.row_factory = sqlite3.Row
    match_row = src_conn.execute("SELECT * FROM vod_matches WHERE match_id = ?", (match_id,)).fetchone()
    if match_row is None:
        raise ValueError(f"match_id {match_id!r} not found in source DraftVision database")

    dst_path = Path(dst_db_path)
    if not dst_path.exists():
        return BridgeExportSummary(
            match_id,
            None,
            None,
            {},
            refusal="destination database does not exist; refusing to create one",
        )
    dst_conn = sqlite3.connect(str(dst_path))
    dst_conn.row_factory = sqlite3.Row
    dst_conn.execute("PRAGMA foreign_keys = ON")

    try:
        has_game_table = (
            dst_conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='game'").fetchone()
            is not None
        )
        if not has_game_table:
            return BridgeExportSummary(
                match_id,
                None,
                None,
                {},
                refusal="destination has no game table; not a DraftPicks database",
            )
        # Ensure isolated vod_* tables exist without touching native DraftPicks tables or PRAGMA user_version.
        dst_conn.executescript(DDL)

        bridge_match = BridgeMatchResult(match_row["draftpicks_game_key"], "existing", 1) if match_row["draftpicks_game_key"] else BridgeMatchResult(None, None, 0)
        if bridge_match.game_key is None:
            bridge_match = find_draftpicks_game_key(
                dst_conn,
                fp_picks=match_row["fp_picks"],
                fp_full=match_row["fp_full"],
                fp_unordered=match_row["fp_unordered"],
                tournament_hint=tournament_hint,
                team_hints=(match_row["blue_team"], match_row["red_team"]),
            )

        rows_exported: Dict[str, int] = {}

        # Replace every stored row of this match so corrections and deletions carry over (T-0130).
        for table in TABLE_NAMES:
            if table != "vod_matches":
                dst_conn.execute(f"DELETE FROM {table} WHERE match_id = ?", (match_id,))

        # 1. vod_matches row with the joined draftpicks_game_key; a NULL key overwrites a stale one.
        m_dict = dict(match_row)
        m_dict["draftpicks_game_key"] = bridge_match.game_key
        cols = list(m_dict.keys())
        placeholders = ", ".join("?" for _ in cols)
        update_clause = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "match_id")
        dst_conn.execute(
            f"INSERT INTO vod_matches ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(match_id) DO UPDATE SET {update_clause}",
            tuple(m_dict[c] for c in cols),
        )
        rows_exported["vod_matches"] = 1

        # 2. Export all 7 child vod_* tables (skipping autoincrement PKs so the tables assign fresh ids).
        auto_pk = {
            "vod_events": "event_id",
            "vod_item_purchases": "purchase_id",
            "vod_spell_events": "spell_event_id",
        }

        for table in TABLE_NAMES:
            if table == "vod_matches":
                continue
            src_rows = list(src_conn.execute(f"SELECT * FROM {table} WHERE match_id = ?", (match_id,)))
            if not src_rows:
                rows_exported[table] = 0
                continue
            skip_col = auto_pk.get(table)
            t_cols = [c for c in src_rows[0].keys() if c != skip_col]
            ph = ", ".join("?" for _ in t_cols)
            count = 0
            for r in src_rows:
                cur = dst_conn.execute(
                    f"INSERT INTO {table} ({', '.join(t_cols)}) VALUES ({ph})",
                    tuple(r[c] for c in t_cols),
                )
                count += cur.rowcount
            rows_exported[table] = count

        dst_conn.commit()
    except BaseException:
        dst_conn.rollback()
        raise
    finally:
        dst_conn.close()

    return BridgeExportSummary(
        match_id=match_id,
        draftpicks_game_key=bridge_match.game_key,
        match_method=bridge_match.match_method,
        rows_exported=rows_exported,
    )
