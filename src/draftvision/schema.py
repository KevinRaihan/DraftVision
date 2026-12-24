"""8-table ADR-0007 SQLite schema and canonical draft fingerprint contract."""

from __future__ import annotations

import hashlib
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Set, Tuple

from draftvision.catalog.spells import CANONICAL_SPELL_NAMES

SCHEMA_VERSION = "0.10.0"
SCHEMA_USER_VERSION = 10


class SchemaVersionError(RuntimeError):
    """Raised when opening an incompatible older/newer DraftVision SQLite database."""

SCENES: Tuple[str, ...] = (
    "INTERMISSION",
    "DRAFT",
    "LOADING",
    "IN_GAME",
    "REPLAY",
    "SCOREBOARD",
    "PAUSE",
    "POST_GAME",
    "UNKNOWN",
)

EVENT_TYPES: Tuple[str, ...] = (
    "DRAFT_BAN",
    "DRAFT_PICK",
    "FIRST_BLOOD",
    "KILL",
    "MULTI_KILL",
    "TURTLE_SPAWN",
    "TURTLE_TAKEN",
    "LORD_SPAWN",
    "LORD_TAKEN",
    "TURRET_DESTROYED",
    "ITEM_BOUGHT",
    "ITEM_UPGRADED",
    "ITEM_SOLD",
    "ITEM_SEEN",
    "SPELL_USED",
    "SPELL_READY",
    "ULT_USED",
    "TEAMFIGHT_WINDOW",
    "GOLD_SWING",
    "PAUSE",
    "RESUME",
)

VISIBILITY_STATES: Tuple[str, ...] = (
    "visible",
    "fog_last_seen",
    "dead",
    "occluded",
    "unknown",
)

COOLDOWN_SOURCES: Tuple[str, ...] = (
    "observed_edge",
    "back_projected_base",
    "back_projected_pyt_range",
    "impossible_countdown",
    "ult_pip",
)

TABLE_NAMES: Tuple[str, ...] = (
    "vod_matches",
    "vod_players",
    "vod_hud_frames",
    "vod_events",
    "vod_item_purchases",
    "vod_spell_events",
    "vod_player_postgame",
    "vod_minimap_tracks",
)


def _sql_in(values: Iterable[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


_VOD_EVENTS_DDL = f"""
CREATE TABLE IF NOT EXISTS vod_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL CHECK (event_type IN ({_sql_in(EVENT_TYPES)})),
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    vod_time_s REAL NOT NULL CHECK (vod_time_s >= 0),
    side TEXT CHECK (side IN ('blue', 'red') OR side IS NULL),
    actor_slot INTEGER CHECK (actor_slot BETWEEN 0 AND 4 OR actor_slot IS NULL),
    actor_hero TEXT,
    target_hero TEXT,
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    dedup_key TEXT NOT NULL CHECK (length(trim(dedup_key)) > 0),
    payload_json TEXT,
    UNIQUE (match_id, dedup_key)
);
"""

_VOD_ITEM_PURCHASES_DDL = """
CREATE TABLE IF NOT EXISTS vod_item_purchases (
    purchase_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER CHECK (slot BETWEEN 0 AND 4 OR slot IS NULL),
    hud_slot INTEGER CHECK (hud_slot BETWEEN 0 AND 4 OR hud_slot IS NULL),
    hero TEXT,
    equip_id INTEGER NOT NULL,
    item_name TEXT NOT NULL,
    item_tier INTEGER CHECK (item_tier BETWEEN 1 AND 3 OR item_tier IS NULL),
    action TEXT NOT NULL CHECK (action IN ('bought', 'upgraded', 'sold', 'unknown')),
    source TEXT NOT NULL CHECK (source IN ('inventory_grid', 'toast', 'reconciled')),
    replaced_equip_ids_json TEXT,
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    vod_time_s REAL NOT NULL CHECK (vod_time_s >= 0),
    team_gold INTEGER CHECK (team_gold >= 0 OR team_gold IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    dedup_key TEXT NOT NULL CHECK (length(trim(dedup_key)) > 0),
    UNIQUE (match_id, dedup_key)
);
"""

POSTGAME_SCREEN_STATES: Tuple[str, ...] = ("read", "shown_unread", "not_shown")

_VOD_PLAYER_POSTGAME_DDL = """
CREATE TABLE IF NOT EXISTS vod_player_postgame (
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
    hero TEXT,
    kills INTEGER CHECK (kills >= 0 OR kills IS NULL),
    deaths INTEGER CHECK (deaths >= 0 OR deaths IS NULL),
    assists INTEGER CHECK (assists >= 0 OR assists IS NULL),
    gold INTEGER CHECK (gold >= 0 OR gold IS NULL),
    gpm REAL CHECK (gpm >= 0 OR gpm IS NULL),
    hero_damage INTEGER CHECK (hero_damage >= 0 OR hero_damage IS NULL),
    damage_taken INTEGER CHECK (damage_taken >= 0 OR damage_taken IS NULL),
    turret_damage INTEGER CHECK (turret_damage >= 0 OR turret_damage IS NULL),
    teamfight_participation INTEGER CHECK (teamfight_participation BETWEEN 0 AND 100 OR teamfight_participation IS NULL),
    mvp_score REAL CHECK (mvp_score >= 0 OR mvp_score IS NULL),
    is_mvp INTEGER CHECK (is_mvp IN (0, 1) OR is_mvp IS NULL),
    final_items_json TEXT,
    reconciled_with_hud INTEGER CHECK (reconciled_with_hud IN (0, 1) OR reconciled_with_hud IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    field_confidences_json TEXT,
    level INTEGER CHECK (level BETWEEN 1 AND 15 OR level IS NULL),
    PRIMARY KEY (match_id, side, slot)
);
"""

DDL = f"""
CREATE TABLE IF NOT EXISTS vod_matches (
    match_id TEXT PRIMARY KEY,
    source_url TEXT,
    source_path TEXT,
    source_start_s REAL CHECK (source_start_s >= 0 OR source_start_s IS NULL),
    tournament TEXT,
    stage TEXT,
    match_date TEXT,
    profile_name TEXT,
    blue_team TEXT,
    red_team TEXT,
    blue_team_name TEXT,
    red_team_name TEXT,
    blue_team_confidence REAL CHECK (blue_team_confidence BETWEEN 0.0 AND 1.0 OR blue_team_confidence IS NULL),
    red_team_confidence REAL CHECK (red_team_confidence BETWEEN 0.0 AND 1.0 OR red_team_confidence IS NULL),
    winner_side TEXT CHECK (winner_side IN ('blue', 'red') OR winner_side IS NULL),
    duration_s REAL CHECK (duration_s >= 0 OR duration_s IS NULL),
    fps REAL CHECK (fps > 0 OR fps IS NULL),
    width INTEGER CHECK (width > 0 OR width IS NULL),
    height INTEGER CHECK (height > 0 OR height IS NULL),
    fp_picks TEXT,
    fp_full TEXT,
    fp_unordered TEXT,
    draftpicks_game_key TEXT,
    side_inferred_from_vod INTEGER CHECK (side_inferred_from_vod IN (0, 1) OR side_inferred_from_vod IS NULL),
    git_commit TEXT,
    git_dirty INTEGER CHECK (git_dirty IN (0, 1) OR git_dirty IS NULL),
    pg_scoreboard_state TEXT CHECK (pg_scoreboard_state IN ({_sql_in(POSTGAME_SCREEN_STATES)}) OR pg_scoreboard_state IS NULL),
    pg_damage_state TEXT CHECK (pg_damage_state IN ({_sql_in(POSTGAME_SCREEN_STATES)}) OR pg_damage_state IS NULL),
    pg_mvp_state TEXT CHECK (pg_mvp_state IN ({_sql_in(POSTGAME_SCREEN_STATES)}) OR pg_mvp_state IS NULL),
    pg_blue_towers INTEGER CHECK (pg_blue_towers >= 0 OR pg_blue_towers IS NULL),
    pg_red_towers INTEGER CHECK (pg_red_towers >= 0 OR pg_red_towers IS NULL),
    pg_blue_turtles INTEGER CHECK (pg_blue_turtles >= 0 OR pg_blue_turtles IS NULL),
    pg_red_turtles INTEGER CHECK (pg_red_turtles >= 0 OR pg_red_turtles IS NULL),
    pg_blue_lords INTEGER CHECK (pg_blue_lords >= 0 OR pg_blue_lords IS NULL),
    pg_red_lords INTEGER CHECK (pg_red_lords >= 0 OR pg_red_lords IS NULL),
    pg_blue_orange_buffs INTEGER CHECK (pg_blue_orange_buffs >= 0 OR pg_blue_orange_buffs IS NULL),
    pg_red_orange_buffs INTEGER CHECK (pg_red_orange_buffs >= 0 OR pg_red_orange_buffs IS NULL),
    pg_blue_purple_buffs INTEGER CHECK (pg_blue_purple_buffs >= 0 OR pg_blue_purple_buffs IS NULL),
    pg_red_purple_buffs INTEGER CHECK (pg_red_purple_buffs >= 0 OR pg_red_purple_buffs IS NULL),
    schema_version TEXT NOT NULL DEFAULT '{SCHEMA_VERSION}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS vod_players (
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
    hud_slot INTEGER CHECK (hud_slot BETWEEN 0 AND 4 OR hud_slot IS NULL),
    ign TEXT,
    ign_source TEXT CHECK (ign_source IN ('draft', 'lineup', 'hud', 'postgame') OR ign_source IS NULL),
    draft_hero TEXT,
    draft_hero_confidence REAL CHECK (draft_hero_confidence BETWEEN 0.0 AND 1.0 OR draft_hero_confidence IS NULL),
    hero TEXT,
    role TEXT,
    battle_spell TEXT CHECK (battle_spell IN ({_sql_in(CANONICAL_SPELL_NAMES)}) OR battle_spell IS NULL),
    emblem_talent TEXT,
    hero_confidence REAL CHECK (hero_confidence BETWEEN 0.0 AND 1.0 OR hero_confidence IS NULL),
    ign_confidence REAL CHECK (ign_confidence BETWEEN 0.0 AND 1.0 OR ign_confidence IS NULL),
    spell_confidence REAL CHECK (spell_confidence BETWEEN 0.0 AND 1.0 OR spell_confidence IS NULL),
    PRIMARY KEY (match_id, side, slot),
    CHECK (draft_hero IS NULL OR draft_hero_confidence IS NOT NULL),
    CHECK (hero IS NULL OR hero_confidence IS NOT NULL),
    CHECK (ign IS NULL OR ign_confidence IS NOT NULL),
    CHECK (battle_spell IS NULL OR spell_confidence IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS vod_hud_frames (
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL CHECK (frame_idx >= 0),
    vod_time_s REAL NOT NULL CHECK (vod_time_s >= 0),
    scene TEXT NOT NULL CHECK (scene IN ({_sql_in(SCENES)})),
    is_valid INTEGER NOT NULL CHECK (is_valid IN (0, 1)),
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    clock_confidence REAL CHECK (clock_confidence BETWEEN 0.0 AND 1.0 OR clock_confidence IS NULL),
    blue_kills INTEGER CHECK (blue_kills >= 0 OR blue_kills IS NULL),
    red_kills INTEGER CHECK (red_kills >= 0 OR red_kills IS NULL),
    kills_confidence REAL CHECK (kills_confidence BETWEEN 0.0 AND 1.0 OR kills_confidence IS NULL),
    blue_gold INTEGER CHECK (blue_gold >= 0 OR blue_gold IS NULL),
    red_gold INTEGER CHECK (red_gold >= 0 OR red_gold IS NULL),
    gold_confidence REAL CHECK (gold_confidence BETWEEN 0.0 AND 1.0 OR gold_confidence IS NULL),
    blue_turrets INTEGER CHECK (blue_turrets BETWEEN 0 AND 9 OR blue_turrets IS NULL),
    red_turrets INTEGER CHECK (red_turrets BETWEEN 0 AND 9 OR red_turrets IS NULL),
    turrets_confidence REAL CHECK (turrets_confidence BETWEEN 0.0 AND 1.0 OR turrets_confidence IS NULL),
    blue_turtles INTEGER CHECK (blue_turtles >= 0 OR blue_turtles IS NULL),
    red_turtles INTEGER CHECK (red_turtles >= 0 OR red_turtles IS NULL),
    turtles_confidence REAL CHECK (turtles_confidence BETWEEN 0.0 AND 1.0 OR turtles_confidence IS NULL),
    blue_lords INTEGER CHECK (blue_lords >= 0 OR blue_lords IS NULL),
    red_lords INTEGER CHECK (red_lords >= 0 OR red_lords IS NULL),
    lords_confidence REAL CHECK (lords_confidence BETWEEN 0.0 AND 1.0 OR lords_confidence IS NULL),
    game_index INTEGER NOT NULL DEFAULT 0 CHECK (game_index >= 0),
    raw_counters_json TEXT,
    PRIMARY KEY (match_id, frame_idx),
    CHECK (is_valid = 0 OR scene IN ('IN_GAME', 'SCOREBOARD')),
    CHECK (is_valid = 1 OR (
        game_clock_s IS NULL AND blue_kills IS NULL AND red_kills IS NULL
        AND blue_gold IS NULL AND red_gold IS NULL
        AND blue_turrets IS NULL AND red_turrets IS NULL
        AND blue_turtles IS NULL AND red_turtles IS NULL
        AND blue_lords IS NULL AND red_lords IS NULL
    )),
    CHECK (game_clock_s IS NULL OR clock_confidence IS NOT NULL),
    CHECK ((blue_kills IS NULL AND red_kills IS NULL) OR kills_confidence IS NOT NULL),
    CHECK ((blue_gold IS NULL AND red_gold IS NULL) OR gold_confidence IS NOT NULL),
    CHECK ((blue_turrets IS NULL AND red_turrets IS NULL) OR turrets_confidence IS NOT NULL),
    CHECK ((blue_turtles IS NULL AND red_turtles IS NULL) OR turtles_confidence IS NOT NULL),
    CHECK ((blue_lords IS NULL AND red_lords IS NULL) OR lords_confidence IS NOT NULL)
);

{_VOD_EVENTS_DDL}
{_VOD_ITEM_PURCHASES_DDL}

CREATE TABLE IF NOT EXISTS vod_spell_events (
    spell_event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER CHECK (slot BETWEEN 0 AND 4 OR slot IS NULL),
    hud_slot INTEGER CHECK (hud_slot BETWEEN 0 AND 4 OR hud_slot IS NULL),
    hero TEXT,
    spell_name TEXT,
    event_type TEXT NOT NULL CHECK (event_type IN ('SPELL_USED', 'SPELL_READY', 'ULT_USED')),
    vod_time_s REAL NOT NULL CHECK (vod_time_s >= 0),
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    t_cast_s REAL CHECK (t_cast_s >= 0 OR t_cast_s IS NULL),
    t_cast_min_s REAL CHECK (t_cast_min_s >= 0 OR t_cast_min_s IS NULL),
    t_cast_max_s REAL CHECK (t_cast_max_s >= 0 OR t_cast_max_s IS NULL),
    observed_cd_s REAL CHECK (observed_cd_s >= 0 OR observed_cd_s IS NULL),
    estimated_ready_s REAL CHECK (estimated_ready_s >= 0 OR estimated_ready_s IS NULL),
    cooldown_source TEXT CHECK (cooldown_source IN ({_sql_in(COOLDOWN_SOURCES)}) OR cooldown_source IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    game_index INTEGER NOT NULL DEFAULT 0 CHECK (game_index >= 0),
    dedup_key TEXT NOT NULL CHECK (length(trim(dedup_key)) > 0),
    UNIQUE (match_id, dedup_key),
    CHECK (
        (event_type = 'ULT_USED' AND spell_name IS NULL)
        OR (
            event_type IN ('SPELL_USED', 'SPELL_READY')
            AND spell_name IS NOT NULL
            AND spell_name IN ({_sql_in(CANONICAL_SPELL_NAMES)})
        )
    ),
    CHECK (
        t_cast_s IS NULL
        OR (cooldown_source IS NOT NULL AND cooldown_source IN ('observed_edge', 'ult_pip'))
    ),
    CHECK (t_cast_s IS NULL OR confidence IS NOT NULL),
    CHECK (t_cast_s IS NULL OR t_cast_min_s IS NULL OR t_cast_s >= t_cast_min_s),
    CHECK (t_cast_s IS NULL OR t_cast_max_s IS NULL OR t_cast_s <= t_cast_max_s),
    CHECK (t_cast_min_s IS NULL OR t_cast_max_s IS NULL OR t_cast_min_s <= t_cast_max_s),
    CHECK (t_cast_max_s IS NULL OR game_clock_s IS NULL OR t_cast_max_s <= game_clock_s + 1.0)
);

{_VOD_PLAYER_POSTGAME_DDL}

CREATE TABLE IF NOT EXISTS vod_minimap_tracks (
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL CHECK (frame_idx >= 0),
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
    hero TEXT,
    x REAL CHECK (x BETWEEN 0.0 AND 1.0 OR x IS NULL),
    y REAL CHECK (y BETWEEN 0.0 AND 1.0 OR y IS NULL),
    visibility TEXT NOT NULL CHECK (visibility IN ({_sql_in(VISIBILITY_STATES)})),
    last_seen_clock_s REAL CHECK (last_seen_clock_s >= 0 OR last_seen_clock_s IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    PRIMARY KEY (match_id, frame_idx, side, slot),
    CHECK (visibility != 'visible' OR (x IS NOT NULL AND y IS NOT NULL AND confidence IS NOT NULL)),
    CHECK (visibility != 'fog_last_seen' OR last_seen_clock_s IS NOT NULL),
    CHECK (visibility NOT IN ('dead', 'occluded', 'unknown') OR (x IS NULL AND y IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_vod_matches_fp_picks ON vod_matches(fp_picks);
CREATE INDEX IF NOT EXISTS idx_vod_matches_fp_unordered ON vod_matches(fp_unordered);
CREATE INDEX IF NOT EXISTS idx_vod_matches_game_key ON vod_matches(draftpicks_game_key);
CREATE INDEX IF NOT EXISTS idx_vod_events_match_type ON vod_events(match_id, event_type, game_clock_s);
CREATE INDEX IF NOT EXISTS idx_vod_items_match_hero ON vod_item_purchases(match_id, hero, game_clock_s);
CREATE INDEX IF NOT EXISTS idx_vod_spells_match_hero ON vod_spell_events(match_id, hero, game_clock_s);
CREATE INDEX IF NOT EXISTS idx_vod_minimap_match_clock ON vod_minimap_tracks(match_id, game_clock_s);
"""


_MIGRATE_V7_SPECS: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    (
        "vod_events",
        "'ITEM_SEEN'",
        _VOD_EVENTS_DDL,
        (
            "CREATE INDEX IF NOT EXISTS idx_vod_events_match_type "
            "ON vod_events(match_id, event_type, game_clock_s)",
        ),
    ),
    (
        "vod_item_purchases",
        "'unknown'",
        _VOD_ITEM_PURCHASES_DDL,
        (
            "CREATE INDEX IF NOT EXISTS idx_vod_items_match_hero "
            "ON vod_item_purchases(match_id, hero, game_clock_s)",
        ),
    ),
)


def _rebuild_table_preserving_rows(
    conn: sqlite3.Connection,
    table_name: str,
    create_ddl: str,
    index_ddls: Sequence[str],
) -> None:
    tmp_name = f"_{table_name}_v7_old"
    cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table_name})")]
    col_list = ", ".join(cols)
    conn.execute(f"ALTER TABLE {table_name} RENAME TO {tmp_name}")
    conn.execute(create_ddl)
    if cols:
        conn.execute(f"INSERT INTO {table_name} ({col_list}) SELECT {col_list} FROM {tmp_name}")
    conn.execute(f"DROP TABLE {tmp_name}")
    for idx_sql in index_ddls:
        conn.execute(idx_sql)


def _recover_or_refuse_leftover_old_tables(
    conn: sqlite3.Connection,
    existing_tables: Set[str],
    path: Path | str,
) -> None:
    """Recover unambiguous leftover `*_v7_old` tables from an interrupted upgrade, or refuse with SchemaVersionError (T-0150)."""
    known_old = {f"_{tbl}_v7_old": (tbl, marker, ddl, idxs) for tbl, marker, ddl, idxs in _MIGRATE_V7_SPECS}
    leftovers = sorted(t for t in existing_tables if t.endswith("_v7_old") or (t.startswith("_vod_") and t.endswith("_old")))
    if not leftovers:
        return
    unknown = [t for t in leftovers if t not in known_old]
    if unknown:
        raise SchemaVersionError(
            f"Leftover migration table(s) {unknown} detected at {path}. Inspect and recover manually before opening."
        )

    for old_name in leftovers:
        tbl, marker, create_ddl, index_ddls = known_old[old_name]
        old_cols = [row[1] for row in conn.execute(f"PRAGMA table_info({old_name})")]
        old_count = int(conn.execute(f"SELECT COUNT(*) FROM {old_name}").fetchone()[0])
        tbl_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
            (tbl,),
        ).fetchone()
        if tbl_row is not None:
            cur_count = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            if cur_count > 0 and old_count > 0:
                raise SchemaVersionError(
                    f"Interrupted migration left rows in both {tbl} ({cur_count}) and {old_name} ({old_count}) at {path}. "
                    "Inspect and recover manually before opening."
                )
            if cur_count == 0:
                if marker not in (tbl_row[0] or ""):
                    conn.execute(f"DROP TABLE {tbl}")
                    conn.execute(create_ddl)
                if old_cols and old_count > 0:
                    col_list = ", ".join(old_cols)
                    conn.execute(f"INSERT INTO {tbl} ({col_list}) SELECT {col_list} FROM {old_name}")
            # If cur_count > 0 and old_count == 0, current table already holds all rows; safe to drop empty leftover.
            conn.execute(f"DROP TABLE {old_name}")
            for idx_sql in index_ddls:
                conn.execute(idx_sql)
        else:
            conn.execute(create_ddl)
            if old_cols and old_count > 0:
                col_list = ", ".join(old_cols)
                conn.execute(f"INSERT INTO {tbl} ({col_list}) SELECT {col_list} FROM {old_name}")
            conn.execute(f"DROP TABLE {old_name}")
            for idx_sql in index_ddls:
                conn.execute(idx_sql)


def _migrate_v7_to_v8(conn: sqlite3.Connection, existing_tables: Set[str], path: Path | str) -> None:
    """Atomically upgrade a v7 (0.7.0) DraftVision database (or recover leftover `_v7_old` tables) to v8 (T-0146, T-0150).

    Uses manual transaction mode with explicit `BEGIN IMMEDIATE` so DDL (`ALTER`/`CREATE`/`DROP`),
    row copies, `vod_matches.schema_version`, and the `PRAGMA user_version` bump commit or roll back as one unit.
    """
    prev_iso = conn.isolation_level
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.isolation_level = None
    in_tx = False
    try:
        conn.execute("BEGIN IMMEDIATE")
        in_tx = True

        _recover_or_refuse_leftover_old_tables(conn, existing_tables, path)

        for tbl, marker, create_ddl, index_ddls in _MIGRATE_V7_SPECS:
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                (tbl,),
            ).fetchone()
            if row is not None and marker not in (row[0] or ""):
                _rebuild_table_preserving_rows(conn, tbl, create_ddl, index_ddls)

        conn.execute(
            "UPDATE vod_matches SET schema_version = ? WHERE schema_version = '0.7.0'",
            (SCHEMA_VERSION,),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
        conn.execute("COMMIT")
        in_tx = False
    except Exception:
        if in_tx:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise
    finally:
        conn.isolation_level = prev_iso
        conn.execute("PRAGMA foreign_keys = ON")

    fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_errors:
        raise SchemaVersionError(f"Foreign key check failed after v7->v8 migration: {fk_errors[:5]}")


def _migrate_v8_to_v9(conn: sqlite3.Connection) -> None:
    """Add `vod_players.ign_source` (T-0174) so name priority can rank draft/HUD/post-game reads above line-up reads."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(vod_players)")}
    if "ign_source" in cols:
        conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
        return
    prev_iso = conn.isolation_level
    conn.isolation_level = None
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ALTER TABLE vod_players ADD COLUMN ign_source TEXT CHECK (ign_source IN ('draft', 'lineup', 'hud', 'postgame') OR ign_source IS NULL)")
        conn.execute(
            "UPDATE vod_matches SET schema_version = ? WHERE schema_version = '0.8.0'",
            (SCHEMA_VERSION,),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.isolation_level = prev_iso


def get_code_provenance(repo_root: Optional[Path] = None) -> Tuple[Optional[str], Optional[int]]:
    """Return `(short_git_commit, is_dirty)` for the DraftVision checkout, or `(None, None)` outside git (T-0273)."""
    cwd = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    if not cwd.exists():
        return (None, None)
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha_proc.returncode != 0:
            return (None, None)
        sha = sha_proc.stdout.strip()
        if not sha:
            return (None, None)
        st_proc = subprocess.run(
            # Without this flag `git status` rewrites the index, and a timeout then leaves the repo locked.
            ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty: Optional[int] = (1 if st_proc.stdout.strip() else 0) if st_proc.returncode == 0 else None
        return (sha, dirty)
    except (OSError, subprocess.SubprocessError):
        return (None, None)


def _migrate_v9_to_v10(conn: sqlite3.Connection) -> None:
    """Atomically upgrade `vod_player_postgame` to v10: add `level` (1..15) and integer percent `teamfight_participation` (0..100) (T-0300)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='vod_player_postgame'"
    ).fetchone()
    if row is None:
        return
    table_sql = str(row[0] or "")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(vod_player_postgame)")}
    needs_rebuild = ("level" not in cols) or ("BETWEEN 0.0 AND 1.0" in table_sql)
    if not needs_rebuild:
        return
    prev_iso = conn.isolation_level
    conn.isolation_level = None
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ALTER TABLE vod_player_postgame RENAME TO _vod_player_postgame_v9_old")
        conn.execute(_VOD_PLAYER_POSTGAME_DDL)
        old_cols = [
            c
            for c in (
                "match_id",
                "side",
                "slot",
                "hero",
                "level",
                "kills",
                "deaths",
                "assists",
                "gold",
                "gpm",
                "hero_damage",
                "damage_taken",
                "turret_damage",
                "teamfight_participation",
                "mvp_score",
                "is_mvp",
                "final_items_json",
                "reconciled_with_hud",
                "confidence",
                "field_confidences_json",
            )
            if c in cols
        ]
        col_list = ", ".join(old_cols)
        conn.execute(
            f"INSERT INTO vod_player_postgame ({col_list}) SELECT {col_list} FROM _vod_player_postgame_v9_old"
        )
        conn.execute("DROP TABLE _vod_player_postgame_v9_old")
        conn.execute(
            "UPDATE vod_matches SET schema_version = ? WHERE schema_version IN ('0.8.0', '0.9.0')",
            (SCHEMA_VERSION,),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.isolation_level = prev_iso
        conn.execute("PRAGMA foreign_keys = ON")


def _ensure_vod_matches_columns(conn: sqlite3.Connection) -> None:
    """Idempotently add newer nullable columns to `vod_matches` on existing DBs (T-0275, T-0273, T-0300)."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(vod_matches)")}
    pg_states_sql = _sql_in(POSTGAME_SCREEN_STATES)
    for col_name, col_ddl in (
        ("blue_team_name", "TEXT"),
        ("red_team_name", "TEXT"),
        ("source_start_s", "REAL CHECK (source_start_s >= 0 OR source_start_s IS NULL)"),
        ("git_commit", "TEXT"),
        ("git_dirty", "INTEGER CHECK (git_dirty IN (0, 1) OR git_dirty IS NULL)"),
        ("pg_scoreboard_state", f"TEXT CHECK (pg_scoreboard_state IN ({pg_states_sql}) OR pg_scoreboard_state IS NULL)"),
        ("pg_damage_state", f"TEXT CHECK (pg_damage_state IN ({pg_states_sql}) OR pg_damage_state IS NULL)"),
        ("pg_mvp_state", f"TEXT CHECK (pg_mvp_state IN ({pg_states_sql}) OR pg_mvp_state IS NULL)"),
        ("pg_blue_towers", "INTEGER CHECK (pg_blue_towers >= 0 OR pg_blue_towers IS NULL)"),
        ("pg_red_towers", "INTEGER CHECK (pg_red_towers >= 0 OR pg_red_towers IS NULL)"),
        ("pg_blue_turtles", "INTEGER CHECK (pg_blue_turtles >= 0 OR pg_blue_turtles IS NULL)"),
        ("pg_red_turtles", "INTEGER CHECK (pg_red_turtles >= 0 OR pg_red_turtles IS NULL)"),
        ("pg_blue_lords", "INTEGER CHECK (pg_blue_lords >= 0 OR pg_blue_lords IS NULL)"),
        ("pg_red_lords", "INTEGER CHECK (pg_red_lords >= 0 OR pg_red_lords IS NULL)"),
        ("pg_blue_orange_buffs", "INTEGER CHECK (pg_blue_orange_buffs >= 0 OR pg_blue_orange_buffs IS NULL)"),
        ("pg_red_orange_buffs", "INTEGER CHECK (pg_red_orange_buffs >= 0 OR pg_red_orange_buffs IS NULL)"),
        ("pg_blue_purple_buffs", "INTEGER CHECK (pg_blue_purple_buffs >= 0 OR pg_blue_purple_buffs IS NULL)"),
        ("pg_red_purple_buffs", "INTEGER CHECK (pg_red_purple_buffs >= 0 OR pg_red_purple_buffs IS NULL)"),
    ):
        if col_name not in cols:
            conn.execute(f"ALTER TABLE vod_matches ADD COLUMN {col_name} {col_ddl}")


def open_db(path: Path | str) -> sqlite3.Connection:
    """Open an ADR-0007 DraftVision SQLite database and enforce schema version compatibility."""
    db_path = Path(path)
    if str(path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")

    existing_tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
    has_leftover_old = any(
        t.endswith("_v7_old") or (t.startswith("_vod_") and t.endswith("_old")) for t in existing_tables
    )

    if existing_tables and "vod_matches" in existing_tables and (
        user_ver == 7 or (user_ver in (8, 9, SCHEMA_USER_VERSION) and has_leftover_old)
    ):
        try:
            _migrate_v7_to_v8(conn, existing_tables, path)
        except Exception:
            conn.close()
            raise
    elif existing_tables and user_ver not in (8, 9, SCHEMA_USER_VERSION):
        conn.close()
        raise SchemaVersionError(
            f"Incompatible DraftVision database schema (user_version={user_ver}, "
            f"expected {SCHEMA_USER_VERSION} / {SCHEMA_VERSION}) at {path}. "
            "Recreate or migrate the database before opening."
        )

    if existing_tables and "vod_players" in existing_tables:
        _migrate_v8_to_v9(conn)
    if existing_tables and "vod_player_postgame" in existing_tables:
        _migrate_v9_to_v10(conn)

    conn.executescript(DDL)
    _ensure_vod_matches_columns(conn)
    conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
    return conn


@dataclass(frozen=True)
class DraftFingerprints:
    fp_picks: Optional[str]
    fp_full: Optional[str]
    fp_unordered: Optional[str]


def _canonical_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _resolve_list(
    heroes: Sequence[Optional[str]],
    resolve_fn: Optional[Callable[[Optional[str]], Optional[str]]],
    valid_set: Optional[Set[str]],
) -> Optional[list[str]]:
    out: list[str] = []
    for raw in heroes:
        if not raw or not raw.strip():
            return None
        name = resolve_fn(raw) if resolve_fn is not None else raw.strip()
        if name is None:
            return None
        if valid_set is not None and name not in valid_set:
            return None
        out.append(_canonical_key(name))
    return out


def draft_fingerprints(
    blue_picks: Sequence[Optional[str]],
    red_picks: Sequence[Optional[str]],
    blue_bans: Sequence[Optional[str]] = (),
    red_bans: Sequence[Optional[str]] = (),
    *,
    resolver=None,
    valid_heroes: Optional[Iterable[str]] = None,
) -> DraftFingerprints:
    """
    Compute canonical SHA-256 draft fingerprints for joining VODs to DraftPicks mlbb.db.

    Returns `DraftFingerprints(fp_picks, fp_full, fp_unordered)`:
    - `fp_picks`: side-aware (`blue|red`), order-agnostic within each side.
    - `fp_unordered`: side-agnostic (`min(blue,red)|max(blue,red)`) for joining the
      `27,432` mlbb.db games where `side_known = 0`.
    - `fp_full`: side-aware picks + bans.
    Rejects incomplete slots, unknown heroes (when `resolver`/`valid_heroes` supplied),
    and duplicate/cross-side heroes, returning `None` per ADR-0007.
    """
    resolve_fn = resolver.resolve if resolver is not None else None
    valid_set = set(valid_heroes) if valid_heroes is not None else None

    if len(blue_picks) != 5 or len(red_picks) != 5:
        return DraftFingerprints(None, None, None)

    b_picks = _resolve_list(blue_picks, resolve_fn, valid_set)
    r_picks = _resolve_list(red_picks, resolve_fn, valid_set)
    if b_picks is None or r_picks is None:
        return DraftFingerprints(None, None, None)

    # A legal tournament draft has 10 distinct picks across both teams.
    all_picks = set(b_picks) | set(r_picks)
    if len(set(b_picks)) != 5 or len(set(r_picks)) != 5 or len(all_picks) != 10:
        return DraftFingerprints(None, None, None)

    b_str = ",".join(sorted(b_picks))
    r_str = ",".join(sorted(r_picks))
    picks_payload = f"{b_str}|{r_str}"
    fp_picks = hashlib.sha256(picks_payload.encode("utf-8")).hexdigest()

    lo, hi = (b_str, r_str) if b_str <= r_str else (r_str, b_str)
    fp_unordered = hashlib.sha256(f"{lo}|{hi}".encode("utf-8")).hexdigest()

    if not blue_bans or not red_bans:
        return DraftFingerprints(fp_picks, None, fp_unordered)

    b_bans = _resolve_list(blue_bans, resolve_fn, valid_set)
    r_bans = _resolve_list(red_bans, resolve_fn, valid_set)
    if b_bans is None or r_bans is None:
        return DraftFingerprints(fp_picks, None, fp_unordered)

    all_bans = set(b_bans) | set(r_bans)
    if len(all_bans) != len(b_bans) + len(r_bans) or (all_bans & all_picks):
        return DraftFingerprints(fp_picks, None, fp_unordered)

    full_payload = f"{picks_payload}||{','.join(sorted(b_bans))}|{','.join(sorted(r_bans))}"
    fp_full = hashlib.sha256(full_payload.encode("utf-8")).hexdigest()
    return DraftFingerprints(fp_picks, fp_full, fp_unordered)
