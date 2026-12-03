"""8-table ADR-0007 SQLite schema and order-agnostic draft fingerprint contract."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

SCHEMA_VERSION = "0.1.0"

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
)

COOLDOWN_SOURCES: Tuple[str, ...] = (
    "observed_edge",
    "back_projected_base",
    "back_projected_pyt_range",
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


DDL = f"""
CREATE TABLE IF NOT EXISTS vod_matches (
    match_id TEXT PRIMARY KEY,
    source_url TEXT,
    source_path TEXT,
    tournament TEXT,
    stage TEXT,
    match_date TEXT,
    profile_name TEXT,
    blue_team TEXT,
    red_team TEXT,
    winner_side TEXT CHECK (winner_side IN ('blue', 'red') OR winner_side IS NULL),
    duration_s REAL CHECK (duration_s >= 0 OR duration_s IS NULL),
    fps REAL CHECK (fps > 0 OR fps IS NULL),
    width INTEGER CHECK (width > 0 OR width IS NULL),
    height INTEGER CHECK (height > 0 OR height IS NULL),
    fp_picks TEXT,
    fp_full TEXT,
    draftpicks_game_key TEXT,
    side_inferred_from_vod INTEGER CHECK (side_inferred_from_vod IN (0, 1) OR side_inferred_from_vod IS NULL),
    schema_version TEXT NOT NULL DEFAULT '{SCHEMA_VERSION}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS vod_players (
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
    ign TEXT,
    hero TEXT,
    role TEXT,
    battle_spell TEXT,
    emblem_talent TEXT,
    hero_confidence REAL CHECK (hero_confidence BETWEEN 0.0 AND 1.0 OR hero_confidence IS NULL),
    ign_confidence REAL CHECK (ign_confidence BETWEEN 0.0 AND 1.0 OR ign_confidence IS NULL),
    spell_confidence REAL CHECK (spell_confidence BETWEEN 0.0 AND 1.0 OR spell_confidence IS NULL),
    PRIMARY KEY (match_id, side, slot)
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
    PRIMARY KEY (match_id, frame_idx)
);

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
    payload_json TEXT
);

CREATE TABLE IF NOT EXISTS vod_item_purchases (
    purchase_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
    hero TEXT,
    equip_id INTEGER NOT NULL,
    item_name TEXT NOT NULL,
    item_tier INTEGER CHECK (item_tier BETWEEN 1 AND 3 OR item_tier IS NULL),
    action TEXT NOT NULL CHECK (action IN ('bought', 'upgraded', 'sold')),
    source TEXT NOT NULL CHECK (source IN ('inventory_grid', 'toast', 'reconciled')),
    replaced_equip_ids_json TEXT,
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    vod_time_s REAL NOT NULL CHECK (vod_time_s >= 0),
    team_gold INTEGER CHECK (team_gold >= 0 OR team_gold IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL)
);

CREATE TABLE IF NOT EXISTS vod_spell_events (
    spell_event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
    side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
    hero TEXT,
    spell_name TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('SPELL_USED', 'SPELL_READY', 'ULT_USED')),
    vod_time_s REAL NOT NULL CHECK (vod_time_s >= 0),
    game_clock_s REAL CHECK (game_clock_s >= 0 OR game_clock_s IS NULL),
    t_cast_s REAL CHECK (t_cast_s >= 0 OR t_cast_s IS NULL),
    observed_cd_s REAL CHECK (observed_cd_s >= 0 OR observed_cd_s IS NULL),
    estimated_ready_s REAL CHECK (estimated_ready_s >= 0 OR estimated_ready_s IS NULL),
    cooldown_source TEXT CHECK (cooldown_source IN ({_sql_in(COOLDOWN_SOURCES)}) OR cooldown_source IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL)
);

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
    teamfight_participation REAL CHECK (teamfight_participation BETWEEN 0.0 AND 1.0 OR teamfight_participation IS NULL),
    mvp_score REAL CHECK (mvp_score >= 0 OR mvp_score IS NULL),
    is_mvp INTEGER CHECK (is_mvp IN (0, 1) OR is_mvp IS NULL),
    final_items_json TEXT,
    reconciled_with_hud INTEGER CHECK (reconciled_with_hud IN (0, 1) OR reconciled_with_hud IS NULL),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    PRIMARY KEY (match_id, side, slot)
);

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
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0 OR confidence IS NULL),
    PRIMARY KEY (match_id, frame_idx, side, slot)
);

CREATE INDEX IF NOT EXISTS idx_vod_matches_fp_picks ON vod_matches(fp_picks);
CREATE INDEX IF NOT EXISTS idx_vod_matches_game_key ON vod_matches(draftpicks_game_key);
CREATE INDEX IF NOT EXISTS idx_vod_events_match_type ON vod_events(match_id, event_type, game_clock_s);
CREATE INDEX IF NOT EXISTS idx_vod_items_match_hero ON vod_item_purchases(match_id, hero, game_clock_s);
CREATE INDEX IF NOT EXISTS idx_vod_spells_match_hero ON vod_spell_events(match_id, hero, game_clock_s);
CREATE INDEX IF NOT EXISTS idx_vod_minimap_match_clock ON vod_minimap_tracks(match_id, game_clock_s);
"""


def open_db(path: Path | str) -> sqlite3.Connection:
    """Open an ADR-0007 DraftVision SQLite database and ensure all 8 tables exist."""
    db_path = Path(path)
    if str(path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(DDL)
    return conn


def _canonical_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def draft_fingerprints(
    blue_picks: Sequence[Optional[str]],
    red_picks: Sequence[Optional[str]],
    blue_bans: Sequence[Optional[str]] = (),
    red_bans: Sequence[Optional[str]] = (),
) -> Tuple[Optional[str], Optional[str]]:
    """
    Order-agnostic SHA-256 draft fingerprints for joining VODs to DraftPicks mlbb.db.

    Returns `(fp_picks, fp_full)`. Either fingerprint is `None` when any required
    slot is unresolved (`None` or empty), per ADR-0007.
    """
    if len(blue_picks) != 5 or len(red_picks) != 5:
        return (None, None)
    if any(not h or not h.strip() for h in blue_picks) or any(not h or not h.strip() for h in red_picks):
        return (None, None)

    b_picks = sorted(_canonical_key(h) for h in blue_picks if h)
    r_picks = sorted(_canonical_key(h) for h in red_picks if h)
    picks_payload = ",".join(b_picks) + "|" + ",".join(r_picks)
    fp_picks = hashlib.sha256(picks_payload.encode("utf-8")).hexdigest()

    if (
        not blue_bans
        or not red_bans
        or any(not h or not h.strip() for h in blue_bans)
        or any(not h or not h.strip() for h in red_bans)
    ):
        return (fp_picks, None)

    b_bans = sorted(_canonical_key(h) for h in blue_bans if h)
    r_bans = sorted(_canonical_key(h) for h in red_bans if h)
    full_payload = picks_payload + "||" + ",".join(b_bans) + "|" + ",".join(r_bans)
    fp_full = hashlib.sha256(full_payload.encode("utf-8")).hexdigest()
    return (fp_picks, fp_full)
