#!/usr/bin/env python3
"""Compare two DraftVision season folders field by field across all existing tables (T-0305).

Usage:
    uv run python scripts/compare_seasons.py data/mpl_s16_season_v5 data/mpl_s16_season_v6
    uv run python scripts/compare_seasons.py --strict --json <season_a> <season_b>

Accepts either season root directories (containing `dbs/*.db`) or direct `dbs/` directories.
By default compares all existing (pre-postgame-sprint) columns present in both databases,
skipping run-provenance metadata (`source_url`, `created_at`, `git_commit`, `git_dirty`,
`schema_version`) and the 6 newly populated postgame columns (`hero_damage`, `damage_taken`,
`gpm`, `teamfight_participation`, `is_mvp`, `final_items_json`). Pass `--include-postgame-new`
to include those 6 columns as well.

Rows present in season A and absent in season B strictly after season B's last in-play HUD
frame (i.e. dropped by T-0300's post-end Replay Guard) are reported separately from field
and in-play row differences so every difference is visible and auditable.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

TABLES: Tuple[str, ...] = (
    "vod_matches",
    "vod_players",
    "vod_hud_frames",
    "vod_events",
    "vod_player_postgame",
    "vod_spell_events",
    "vod_item_purchases",
    "vod_minimap_tracks",
)

TABLE_PK_COLS: Dict[str, Tuple[str, ...]] = {
    "vod_matches": ("match_id",),
    "vod_players": ("match_id", "side", "slot"),
    "vod_hud_frames": ("match_id", "frame_idx"),
    "vod_events": ("match_id", "dedup_key"),
    "vod_player_postgame": ("match_id", "side", "slot"),
    "vod_spell_events": ("match_id", "dedup_key"),
    "vod_item_purchases": ("match_id", "side", "slot", "item_name", "vod_time_s"),
    "vod_minimap_tracks": ("match_id", "frame_idx", "side", "slot"),
}

AUTOINC_COLS: Dict[str, str] = {
    "vod_events": "event_id",
    "vod_spell_events": "spell_event_id",
    "vod_item_purchases": "purchase_id",
}

METADATA_SKIP_COLS: Dict[str, Set[str]] = {
    "vod_matches": {
        "source_url",
        "created_at",
        "git_commit",
        "git_dirty",
        "schema_version",
        "analyzed_at",
    },
}

POSTGAME_NEW_COLS: Dict[str, Set[str]] = {
    "vod_player_postgame": {
        "level",
        "hero_damage",
        "damage_taken",
        "gpm",
        "teamfight_participation",
        "is_mvp",
        "final_items_json",
    },
    "vod_matches": {
        "pg_scoreboard_state",
        "pg_damage_state",
        "pg_mvp_state",
        "pg_blue_towers",
        "pg_red_towers",
        "pg_blue_turtles",
        "pg_red_turtles",
        "pg_blue_lords",
        "pg_red_lords",
        "pg_blue_orange_buffs",
        "pg_red_orange_buffs",
        "pg_blue_purple_buffs",
        "pg_red_purple_buffs",
    },
}

REPLAY_GUARD_TABLES: Set[str] = {
    "vod_hud_frames",
    "vod_minimap_tracks",
    "vod_events",
    "vod_spell_events",
    "vod_item_purchases",
}


def resolve_dbs_dir(path: Path) -> Path:
    """Return `<path>/dbs` when it exists as a directory, otherwise `<path>`."""
    dbs_sub = path / "dbs"
    if dbs_sub.is_dir():
        return dbs_sub
    return path


def _table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    return [str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _load_keyed_rows(
    conn: sqlite3.Connection,
    table: str,
    cols: Sequence[str],
    pk_cols: Sequence[str],
) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    sel_cols = list(dict.fromkeys([*pk_cols, *cols]))
    col_sql = ", ".join(sel_cols)
    out: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in conn.execute(f"SELECT {col_sql} FROM {table}"):
        d = {c: row[i] for i, c in enumerate(sel_cols)}
        key = tuple(d[k] for k in pk_cols)
        out[key] = d
    return out


def _max_hud_boundary(conn: sqlite3.Connection) -> Tuple[Optional[int], Optional[float]]:
    row = conn.execute("SELECT MAX(frame_idx), MAX(vod_time_s) FROM vod_hud_frames").fetchone()
    if row is None or (row[0] is None and row[1] is None):
        return (None, None)
    return (
        int(row[0]) if row[0] is not None else None,
        float(row[1]) if row[1] is not None else None,
    )


def _is_replay_guard_drop(
    table: str,
    row_a: Dict[str, Any],
    max_b_frame: Optional[int],
    max_b_vod_s: Optional[float],
) -> bool:
    """Return True if a row present only in season A sits strictly after season B's final HUD frame."""
    if table not in REPLAY_GUARD_TABLES:
        return False
    if "frame_idx" in row_a and row_a["frame_idx"] is not None and max_b_frame is not None:
        return int(row_a["frame_idx"]) > max_b_frame
    if "vod_time_s" in row_a and row_a["vod_time_s"] is not None and max_b_vod_s is not None:
        return float(row_a["vod_time_s"]) > max_b_vod_s
    return False


def _sort_key(key: Tuple[Any, ...]) -> Tuple[Tuple[int, str], ...]:
    return tuple((0, "") if v is None else (1, str(v)) for v in key)


def compare_match_dbs(
    db_a: Path,
    db_b: Path,
    *,
    include_postgame_new: bool = False,
) -> Dict[str, Any]:
    """Compare one match's SQLite DBs field by field."""
    conn_a = sqlite3.connect(f"file:{db_a.resolve()}?mode=ro", uri=True)
    conn_b = sqlite3.connect(f"file:{db_b.resolve()}?mode=ro", uri=True)
    try:
        max_b_frame, max_b_vod_s = _max_hud_boundary(conn_b)
        field_diffs: List[Dict[str, Any]] = []
        row_diffs: List[Dict[str, Any]] = []
        replay_guard_drops: Dict[str, Dict[str, Any]] = {}

        for table in TABLES:
            cols_a = _table_columns(conn_a, table)
            cols_b = set(_table_columns(conn_b, table))
            if not cols_a or not cols_b:
                continue

            skip = set(METADATA_SKIP_COLS.get(table, set()))
            auto_pk = AUTOINC_COLS.get(table)
            if auto_pk:
                skip.add(auto_pk)
            if not include_postgame_new:
                skip |= POSTGAME_NEW_COLS.get(table, set())

            shared_cols = [c for c in cols_a if c in cols_b and c not in skip]
            pk_cols = tuple(c for c in TABLE_PK_COLS[table] if c in cols_a and c in cols_b)
            if not pk_cols:
                continue

            extra_time_cols = [c for c in ("frame_idx", "vod_time_s") if c in cols_a and c not in shared_cols]
            rows_a = _load_keyed_rows(conn_a, table, [*shared_cols, *extra_time_cols], pk_cols)
            rows_b = _load_keyed_rows(conn_b, table, shared_cols, pk_cols)

            keys_a = set(rows_a)
            keys_b = set(rows_b)

            for key in sorted(keys_a & keys_b, key=_sort_key):
                ra = rows_a[key]
                rb = rows_b[key]
                for col in shared_cols:
                    va = ra[col]
                    vb = rb[col]
                    if va != vb:
                        field_diffs.append(
                            {
                                "match": db_a.stem,
                                "table": table,
                                "pk": list(key),
                                "column": col,
                                "a": va,
                                "b": vb,
                            }
                        )

            dropped_times: List[float] = []
            dropped_count = 0
            for key in sorted(keys_a - keys_b, key=_sort_key):
                ra = rows_a[key]
                if _is_replay_guard_drop(table, ra, max_b_frame, max_b_vod_s):
                    dropped_count += 1
                    if ra.get("vod_time_s") is not None:
                        dropped_times.append(float(ra["vod_time_s"]))
                else:
                    row_diffs.append(
                        {
                            "match": db_a.stem,
                            "table": table,
                            "kind": "only_in_a",
                            "pk": list(key),
                        }
                    )

            if dropped_count > 0:
                entry: Dict[str, Any] = {"count": dropped_count}
                if dropped_times:
                    entry["min_vod_time_s"] = round(min(dropped_times), 1)
                    entry["max_vod_time_s"] = round(max(dropped_times), 1)
                if max_b_vod_s is not None:
                    entry["max_b_hud_vod_time_s"] = round(max_b_vod_s, 1)
                replay_guard_drops[table] = entry

            for key in sorted(keys_b - keys_a, key=_sort_key):
                row_diffs.append(
                    {
                        "match": db_a.stem,
                        "table": table,
                        "kind": "only_in_b",
                        "pk": list(key),
                    }
                )

        return {
            "match": db_a.stem,
            "field_diffs": field_diffs,
            "row_diffs": row_diffs,
            "replay_guard_drops": replay_guard_drops,
        }
    finally:
        conn_a.close()
        conn_b.close()


def compare_seasons(
    dir_a: Path,
    dir_b: Path,
    *,
    include_postgame_new: bool = False,
) -> Dict[str, Any]:
    """Compare all match DBs across two season directories."""
    dbs_a = {p.name: p for p in sorted(resolve_dbs_dir(dir_a).glob("*.db"))}
    dbs_b = {p.name: p for p in sorted(resolve_dbs_dir(dir_b).glob("*.db"))}

    shared = sorted(set(dbs_a) & set(dbs_b))
    only_in_a = sorted(set(dbs_a) - set(dbs_b))
    only_in_b = sorted(set(dbs_b) - set(dbs_a))

    all_field_diffs: List[Dict[str, Any]] = []
    all_row_diffs: List[Dict[str, Any]] = []
    replay_guard_by_match: Dict[str, Dict[str, Any]] = {}
    identical_matches = 0

    for name in shared:
        res = compare_match_dbs(
            dbs_a[name],
            dbs_b[name],
            include_postgame_new=include_postgame_new,
        )
        if res["field_diffs"]:
            all_field_diffs.extend(res["field_diffs"])
        if res["row_diffs"]:
            all_row_diffs.extend(res["row_diffs"])
        if res["replay_guard_drops"]:
            replay_guard_by_match[res["match"]] = res["replay_guard_drops"]
        if not res["field_diffs"] and not res["row_diffs"]:
            identical_matches += 1

    return {
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "shared_matches": len(shared),
        "identical_existing_matches": identical_matches,
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "field_diff_count": len(all_field_diffs),
        "row_diff_count": len(all_row_diffs),
        "replay_guard_drop_matches": len(replay_guard_by_match),
        "field_diffs": all_field_diffs,
        "row_diffs": all_row_diffs,
        "replay_guard_drops": replay_guard_by_match,
    }


def _print_report(report: Dict[str, Any]) -> None:
    print(f"Season comparison: {report['dir_a']} vs {report['dir_b']}")
    print(
        f"Shared matches: {report['shared_matches']} "
        f"(identical existing fields: {report['identical_existing_matches']}/{report['shared_matches']})"
    )
    if report["only_in_a"]:
        print(f"Only in A ({len(report['only_in_a'])}): {', '.join(report['only_in_a'])}")
    if report["only_in_b"]:
        print(f"Only in B ({len(report['only_in_b'])}): {', '.join(report['only_in_b'])}")
    print(
        f"Field diffs: {report['field_diff_count']} | "
        f"In-play row diffs: {report['row_diff_count']} | "
        f"Matches with replay-guard post-end drops: {report['replay_guard_drop_matches']}"
    )
    for d in report["field_diffs"]:
        print(f"  FIELD DIFF {d['match']} {d['table']} pk={d['pk']} col={d['column']}: A={d['a']!r} -> B={d['b']!r}")
    for r in report["row_diffs"]:
        print(f"  ROW DIFF   {r['match']} {r['table']} {r['kind']} pk={r['pk']}")
    if report["replay_guard_drops"]:
        total_by_tbl: Dict[str, int] = {}
        for drops in report["replay_guard_drops"].values():
            for tbl, info in drops.items():
                total_by_tbl[tbl] = total_by_tbl.get(tbl, 0) + int(info["count"])
        summary_parts = ", ".join(f"{tbl}={cnt}" for tbl, cnt in sorted(total_by_tbl.items()))
        print(f"Replay-guard post-end rows dropped in B (total across {report['replay_guard_drop_matches']} games): {summary_parts}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two DraftVision season folders field by field.")
    parser.add_argument("dir_a", type=Path, help="Baseline season folder (e.g. data/mpl_s16_season_v5)")
    parser.add_argument("dir_b", type=Path, help="Candidate season folder (e.g. data/mpl_s16_season_v6)")
    parser.add_argument("--include-postgame-new", action="store_true", help="Also compare new postgame sprint columns.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any field or in-play row diff exists.")
    args = parser.parse_args(argv)

    report = compare_seasons(
        args.dir_a,
        args.dir_b,
        include_postgame_new=args.include_postgame_new,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)

    if args.strict and (report["field_diff_count"] > 0 or report["row_diff_count"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
