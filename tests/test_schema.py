import sqlite3
import pytest

from draftvision.events import VodEvent, save_events_to_db
from draftvision.ocr.draft import HeroResolver
from draftvision.schema import SCHEMA_USER_VERSION, TABLE_NAMES, SchemaVersionError, draft_fingerprints, open_db


def test_open_db_creates_all_eight_tables_and_enforces_adr0007_checks():
    conn = open_db(":memory:")
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert set(TABLE_NAMES) == tables

    conn.execute(
        "INSERT INTO vod_matches (match_id, profile_name, blue_team, red_team) VALUES (?, ?, ?, ?)",
        ("m6_g5", "mpl_id_s16", "FNATIC ONIC PH", "TEAM LIQUID ID"),
    )

    # Valid REPLAY frame with NULL telemetry inserts cleanly.
    conn.execute(
        """
        INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid)
        VALUES ('m6_g5', 0, 10.0, 'REPLAY', 0)
        """
    )

    # Invalid/REPLAY frame carrying non-NULL telemetry must be rejected (ADR-0007).
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid, blue_gold, gold_confidence)
            VALUES ('m6_g5', 1, 10.5, 'REPLAY', 0, 0, 0.9)
            """
        )

    # Valid live frame with value but NULL confidence must be rejected.
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid, blue_gold)
            VALUES ('m6_g5', 2, 11.0, 'IN_GAME', 1, 16300)
            """
        )

    # Valid live frame with paired value + confidence succeeds.
    conn.execute(
        """
        INSERT INTO vod_hud_frames (
            match_id, frame_idx, vod_time_s, scene, is_valid,
            game_clock_s, clock_confidence, blue_gold, red_gold, gold_confidence
        ) VALUES ('m6_g5', 3, 11.5, 'IN_GAME', 1, 372.0, 0.95, 16300, 18400, 0.92)
        """
    )

    # Player with hero but NULL hero_confidence or non-canonical battle_spell must fail.
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, hero) VALUES ('m6_g5', 'blue', 0, 'Fanny')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_players (match_id, side, slot, battle_spell, spell_confidence)
            VALUES ('m6_g5', 'blue', 0, 'NotASpell', 0.9)
            """
        )

    # vod_spell_events: ULT_USED requires spell_name NULL; SPELL_USED/SPELL_READY reject spell_name NULL.
    conn.execute(
        """
        INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, cooldown_source, dedup_key)
        VALUES ('m6_g5', 'blue', 0, NULL, 'ULT_USED', 120.0, 'ult_pip', 'ult:blue:0:120')
        """
    )
    conn.execute(
        """
        INSERT INTO vod_spell_events (
            match_id, side, slot, spell_name, event_type, vod_time_s, game_clock_s,
            t_cast_min_s, t_cast_max_s, cooldown_source, dedup_key
        ) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 125.0, 125.0, 100.0, 120.0, 'back_projected_pyt_range', 'sp:blue:0:125')
        """
    )
    for sql in (
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, dedup_key) VALUES ('m6_g5', 'blue', 0, NULL, 'SPELL_USED', 126.0, 'bad:null_spell')",
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, dedup_key) VALUES ('m6_g5', 'blue', 0, NULL, 'SPELL_READY', 127.0, 'bad:null_ready')",
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, game_clock_s, t_cast_s, t_cast_min_s, t_cast_max_s, cooldown_source, confidence, dedup_key) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 130.0, 130.0, 110.0, 100.0, 120.0, 'back_projected_pyt_range', 0.9, 'bad:bp_exact')",
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, game_clock_s, t_cast_s, t_cast_min_s, t_cast_max_s, cooldown_source, confidence, dedup_key) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 130.0, 130.0, 110.0, 109.0, 110.0, 'observed_edge', NULL, 'bad:no_conf')",
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, game_clock_s, t_cast_s, t_cast_min_s, t_cast_max_s, cooldown_source, confidence, dedup_key) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 130.0, 130.0, 125.0, 100.0, 120.0, 'observed_edge', 0.9, 'bad:out_of_bracket')",
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, t_cast_min_s, t_cast_max_s, dedup_key) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 125.0, 130.0, 120.0, 'bad:inverted')",
        "INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, dedup_key) VALUES ('m6_g5', 'blue', 0, 'FakeSpell', 'SPELL_USED', 125.0, 'bad:fake')",
        "INSERT INTO vod_events (match_id, event_type, vod_time_s, dedup_key) VALUES ('m6_g5', 'FIRST_BLOOD', 90.0, NULL)",
    ):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(sql)

    # Minimap visibility rules: fog_last_seen requires last_seen_clock_s; unknown/dead forbids x/y.
    conn.execute(
        """
        INSERT INTO vod_minimap_tracks (match_id, frame_idx, side, slot, visibility, last_seen_clock_s)
        VALUES ('m6_g5', 3, 'blue', 0, 'fog_last_seen', 360.0)
        """
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_minimap_tracks (match_id, frame_idx, side, slot, visibility)
            VALUES ('m6_g5', 4, 'blue', 0, 'fog_last_seen')
            """
        )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_minimap_tracks (match_id, frame_idx, side, slot, x, y, visibility)
            VALUES ('m6_g5', 5, 'blue', 0, 0.5, 0.5, 'unknown')
            """
        )

    # Replay dedup_key prevents duplicate events.
    conn.execute(
        """
        INSERT INTO vod_events (match_id, event_type, vod_time_s, dedup_key)
        VALUES ('m6_g5', 'FIRST_BLOOD', 90.0, 'fb:90')
        """
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_events (match_id, event_type, vod_time_s, dedup_key)
            VALUES ('m6_g5', 'FIRST_BLOOD', 95.0, 'fb:90')
            """
        )

    # Cascade delete removes child rows cleanly.
    conn.execute("DELETE FROM vod_matches WHERE match_id='m6_g5'")
    assert conn.execute("SELECT COUNT(*) FROM vod_hud_frames").fetchone()[0] == 0
    conn.close()


def test_draft_fingerprints_canonical_side_agnostic_and_duplicate_rejection():
    blue = ["Fanny", "Zhuxin", "Hylos", "Harith", "Phoveus"]
    red = ["Suyou", "Aurora", "Chou", "Bruno", "Gloo"]
    blue_bans = ["Hayabusa", "Ling", "Chip", "Mathilda", "Yve"]
    red_bans = ["Joy", "Luo Yi", "Gatotkaca", "Beatrix", "Khaleed"]
    resolver = HeroResolver(blue + red + blue_bans + red_bans)

    fp1 = draft_fingerprints(blue, red, blue_bans, red_bans, resolver=resolver)
    fp2 = draft_fingerprints(
        list(reversed(blue)), list(reversed(red)),
        list(reversed(blue_bans)), list(reversed(red_bans)),
        resolver=resolver,
    )
    assert fp1.fp_picks is not None and len(fp1.fp_picks) == 64
    assert fp1 == fp2

    # Swapping blue and red changes fp_picks but preserves fp_unordered (for mlbb.db side_known=0 joins).
    fp_swapped = draft_fingerprints(red, blue, resolver=resolver)
    assert fp_swapped.fp_picks != fp1.fp_picks
    assert fp_swapped.fp_unordered == fp1.fp_unordered

    # Unknown hero, duplicate pick, or cross-side mirror pick must return None.
    assert draft_fingerprints(blue[:4] + ["NotAHero"], red, resolver=resolver).fp_picks is None
    assert draft_fingerprints(blue[:4] + ["Fanny"], red, resolver=resolver).fp_picks is None
    assert draft_fingerprints(blue, ["Fanny"] + red[1:], resolver=resolver).fp_picks is None
    # Ban colliding with a pick drops fp_full while keeping valid fp_picks.
    bad_ban = draft_fingerprints(blue, red, ["Fanny"] + blue_bans[1:], red_bans, resolver=resolver)
    assert bad_ban.fp_picks == fp1.fp_picks and bad_ban.fp_full is None


def test_open_db_refuses_legacy_schema_and_save_events_raises_on_check_error(tmp_path):
    legacy_db = tmp_path / "legacy_v01.db"
    raw = sqlite3.connect(str(legacy_db))
    raw.execute("CREATE TABLE vod_matches (match_id TEXT PRIMARY KEY)")
    raw.commit()
    raw.close()

    with pytest.raises(SchemaVersionError, match="user_version=0"):
        open_db(legacy_db)

    fresh_db = tmp_path / "fresh.db"
    conn = open_db(fresh_db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'm6_world')")
    # CHECK violation in save_events_to_db must RAISE, never silently drop via INSERT OR IGNORE.
    bad_event = VodEvent(
        event_type="NOT_A_REAL_EVENT",
        game_clock_s=10.0,
        vod_time_s=10.0,
        side="blue",
        confidence=0.9,
        dedup_key="bad:1",
    )
    with pytest.raises(sqlite3.IntegrityError):
        save_events_to_db(conn, "m1", [bad_event])
    conn.close()


def test_t0146_migrates_v7_db_from_03729fe_to_v8_preserving_rows(tmp_path):
    """Opening a v7 (03729fe) DB upgrades schema to v8 so action='unknown' and ITEM_SEEN succeed (T-0146)."""
    import subprocess
    import sys
    from pathlib import Path
    from draftvision.schema import DDL, SCHEMA_VERSION

    # Construct an exact pre-29cbcfa v7 schema (without 'unknown' and 'ITEM_SEEN').
    v7_ddl = (
        DDL.replace("'ITEM_SEEN', ", "")
        .replace(", 'ITEM_SEEN'", "")
        .replace("'bought', 'upgraded', 'sold', 'unknown'", "'bought', 'upgraded', 'sold'")
        .replace(f"DEFAULT '{SCHEMA_VERSION}'", "DEFAULT '0.7.0'")
    )
    v7_db = tmp_path / "pre_29cbcfa_v7.db"
    raw = sqlite3.connect(str(v7_db))
    raw.executescript(v7_ddl)
    raw.execute("PRAGMA user_version = 7")
    raw.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m1', 'm6_world')")
    raw.execute(
        "INSERT INTO vod_item_purchases (match_id, side, hud_slot, equip_id, item_name, action, source, vod_time_s, confidence, dedup_key) "
        "VALUES ('m1', 'blue', 0, 3207, 'Immortality', 'bought', 'toast', 120.0, 0.9, 'keep:item')"
    )
    raw.execute(
        "INSERT INTO vod_events (match_id, event_type, game_clock_s, vod_time_s, side, confidence, dedup_key) "
        "VALUES ('m1', 'KILL', 60.0, 100.0, 'blue', 0.9, 'keep:kill')"
    )
    raw.commit()
    with pytest.raises(sqlite3.IntegrityError):
        raw.execute(
            "INSERT INTO vod_item_purchases (match_id, side, hud_slot, equip_id, item_name, action, source, vod_time_s, confidence, dedup_key) "
            "VALUES ('m1', 'blue', 0, 3207, 'Immortality', 'unknown', 'toast', 125.0, 0.9, 'pre:unknown')"
        )
    raw.close()

    conn = open_db(v7_db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION == 10
    assert conn.execute("SELECT schema_version FROM vod_matches WHERE match_id='m1'").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("SELECT dedup_key FROM vod_item_purchases WHERE match_id='m1'").fetchall()[0][0] == "keep:item"
    assert conn.execute("SELECT dedup_key FROM vod_events WHERE match_id='m1'").fetchall()[0][0] == "keep:kill"
    conn.execute(
        "INSERT INTO vod_item_purchases (match_id, side, hud_slot, equip_id, item_name, action, source, vod_time_s, confidence, dedup_key) "
        "VALUES ('m1', 'blue', 0, 3207, 'Immortality', 'unknown', 'toast', 125.0, 0.9, 'new:unknown')"
    )
    conn.execute(
        "INSERT INTO vod_events (match_id, event_type, game_clock_s, vod_time_s, side, confidence, dedup_key) "
        "VALUES ('m1', 'ITEM_SEEN', 65.0, 125.0, 'blue', 0.9, 'new:item_seen')"
    )
    conn.commit()
    conn.close()

    # Also test a DB created directly by commit 03729fe's own schema.py when git history is present.
    repo_root = Path(__file__).resolve().parents[1]
    has_rev = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", "03729fe:src/draftvision/schema.py"],
        capture_output=True,
    ).returncode == 0
    if has_rev:
        old_src = tmp_path / "src_03729fe"
        old_src.mkdir()
        arch = subprocess.run(
            ["git", "-C", str(repo_root), "archive", "03729fe", "src"],
            capture_output=True,
            check=True,
        )
        subprocess.run(["tar", "-x", "-C", str(old_src)], input=arch.stdout, check=True)
        db_03729fe = tmp_path / "made_by_03729fe.db"
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {str(old_src / 'src')!r}); "
                f"from draftvision.schema import open_db; "
                f"c = open_db({str(db_03729fe)!r}); "
                f"c.execute(\"INSERT INTO vod_matches(match_id) VALUES ('m0')\"); c.commit(); c.close()",
            ],
            check=True,
        )
        migrated = open_db(db_03729fe)
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
        migrated.execute(
            "INSERT INTO vod_item_purchases (match_id, side, hud_slot, equip_id, item_name, action, source, vod_time_s, confidence, dedup_key) "
            "VALUES ('m0', 'blue', 0, 1, 'X', 'unknown', 'toast', 1.0, 0.9, 'k0')"
        )
        migrated.execute(
            "INSERT INTO vod_events (match_id, event_type, game_clock_s, vod_time_s, side, confidence, dedup_key) "
            "VALUES ('m0', 'ITEM_SEEN', 1.0, 1.0, 'blue', 0.9, 'e0')"
        )
        migrated.commit()
        migrated.close()


def test_t0150_migration_is_atomic_under_hard_kill_and_handles_leftover_old_tables(tmp_path):
    """Hard-killing v7->v8 upgrade rolls back atomically; leftover _v7_old recovers or refuses cleanly (T-0150)."""
    import subprocess
    import sys
    from pathlib import Path
    from draftvision.schema import DDL, SCHEMA_VERSION

    v7_ddl = (
        DDL.replace("'ITEM_SEEN', ", "")
        .replace(", 'ITEM_SEEN'", "")
        .replace("'bought', 'upgraded', 'sold', 'unknown'", "'bought', 'upgraded', 'sold'")
        .replace(f"DEFAULT '{SCHEMA_VERSION}'", "DEFAULT '0.7.0'")
    )

    def _make_v7(db_path: Path) -> None:
        raw = sqlite3.connect(str(db_path))
        raw.executescript(v7_ddl)
        raw.execute("PRAGMA user_version = 7")
        raw.execute("INSERT INTO vod_matches (match_id, schema_version) VALUES ('m', '0.7.0')")
        for i in range(25):
            raw.execute(
                "INSERT INTO vod_events (match_id, event_type, vod_time_s, dedup_key) VALUES ('m', 'KILL', ?, ?)",
                (float(i), f"k{i}"),
            )
        for i in range(10):
            raw.execute(
                "INSERT INTO vod_item_purchases (match_id, side, equip_id, item_name, action, source, vod_time_s, dedup_key) "
                "VALUES ('m', 'blue', 1, 'X', 'bought', 'toast', ?, ?)",
                (float(i), f"i{i}"),
            )
        raw.commit()
        raw.close()

    # 1. Hard-kill via os._exit(9) at DDL/copy/drop/version steps -> SQLite rolls back every step atomically.
    for trigger in ("INSERT INTO vod_events", "DROP TABLE _vod_events", "DROP TABLE _vod_item", f"PRAGMA user_version = {SCHEMA_USER_VERSION}"):
        db_path = tmp_path / f"kill_{trigger.replace(' ', '_')}.db"
        _make_v7(db_path)
        killer = (
            "import os, sqlite3, draftvision.schema as S\n"
            "real = sqlite3.connect\n"
            "def con(*a, **k):\n"
            "    c = real(*a, **k)\n"
            f"    c.set_trace_callback(lambda q: os._exit(9) if q.startswith({trigger!r}) else None)\n"
            "    return c\n"
            "S.sqlite3.connect = con\n"
            f"S.open_db({str(db_path)!r})\n"
        )
        proc = subprocess.run([sys.executable, "-c", killer])
        assert proc.returncode == 9

        # After crash: still cleanly v7 with all 25 events, 10 items, and ZERO leftover _old tables!
        chk = sqlite3.connect(str(db_path))
        assert chk.execute("PRAGMA user_version").fetchone()[0] == 7
        assert chk.execute("SELECT COUNT(*) FROM vod_events").fetchone()[0] == 25
        assert chk.execute("SELECT COUNT(*) FROM vod_item_purchases").fetchone()[0] == 10
        leftovers = [r[0] for r in chk.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%_old'")]
        assert leftovers == []
        chk.close()

        # Next open completes upgrade cleanly to v8 with every row preserved!
        upgraded = open_db(db_path)
        assert upgraded.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
        assert upgraded.execute("SELECT COUNT(*) FROM vod_events").fetchone()[0] == 25
        assert upgraded.execute("SELECT COUNT(*) FROM vod_item_purchases").fetchone()[0] == 10
        upgraded.close()

    # 2. Simulate DB already damaged by an earlier pre-fix crash: vod_events empty, rows in _vod_events_v7_old (even at v8).
    damaged = tmp_path / "damaged_leftover.db"
    _make_v7(damaged)
    raw = sqlite3.connect(str(damaged))
    raw.execute("ALTER TABLE vod_events RENAME TO _vod_events_v7_old")
    raw.executescript(DDL)
    raw.execute("PRAGMA user_version = 8")
    raw.commit()
    raw.close()

    recovered = open_db(damaged)
    assert recovered.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
    assert recovered.execute("SELECT COUNT(*) FROM vod_events").fetchone()[0] == 25
    assert recovered.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='_vod_events_v7_old'").fetchall() == []
    recovered.execute(
        "INSERT INTO vod_events (match_id, event_type, vod_time_s, dedup_key) VALUES ('m', 'ITEM_SEEN', 99.0, 'seen:1')"
    )
    recovered.commit()
    recovered.close()

    # 3. Ambiguous conflict: BOTH vod_events and _vod_events_v7_old hold rows -> refuse with SchemaVersionError!
    conflict = tmp_path / "conflict_leftover.db"
    _make_v7(conflict)
    raw2 = sqlite3.connect(str(conflict))
    raw2.execute("ALTER TABLE vod_events RENAME TO _vod_events_v7_old")
    raw2.executescript(DDL)
    raw2.execute("INSERT INTO vod_events (match_id, event_type, vod_time_s, dedup_key) VALUES ('m', 'KILL', 99.0, 'extra')")
    raw2.execute("PRAGMA user_version = 8")
    raw2.commit()
    raw2.close()

    with pytest.raises(SchemaVersionError, match="Interrupted migration"):
        open_db(conflict)


def test_t0300_v9_to_v10_schema_migration_and_postgame_constraints(tmp_path):
    """T-0300 (rule 25): v9 DB upgrades cleanly to v10 with all 13 vod_matches columns, level 1..15, and TP% 0..100."""
    db_path = tmp_path / "v9_upgrade.db"
    conn = open_db(db_path)
    conn.execute("INSERT INTO vod_matches (match_id, schema_version) VALUES ('sol_g1', '0.9.0')")
    conn.execute(
        "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, gold) "
        "VALUES ('sol_g1', 'blue', 0, 'Starblade', 4, 1, 7, 10200)"
    )
    conn.commit()
    # Downgrade vod_player_postgame to v9 shape (no level, old 0..1 TP% check) & user_version=9.
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DROP TABLE vod_player_postgame")
    conn.execute(
        """
        CREATE TABLE vod_player_postgame (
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
            field_confidences_json TEXT,
            PRIMARY KEY (match_id, side, slot)
        )
        """
    )
    conn.execute(
        "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, gold) "
        "VALUES ('sol_g1', 'blue', 0, 'Starblade', 4, 1, 7, 10200)"
    )
    conn.execute("PRAGMA user_version = 9")
    conn.commit()
    conn.close()

    upgraded = open_db(db_path)
    assert upgraded.execute("PRAGMA user_version").fetchone()[0] == 10
    m_cols = {r[1] for r in upgraded.execute("PRAGMA table_info(vod_matches)")}
    for col in (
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
    ):
        assert col in m_cols

    # Existing row preserved and accepts level 1..15 and integer TP% 0..100.
    upgraded.execute(
        "UPDATE vod_player_postgame SET level = 15, teamfight_participation = 78 WHERE match_id = 'sol_g1' AND side = 'blue' AND slot = 0"
    )
    upgraded.execute(
        "UPDATE vod_matches SET pg_scoreboard_state = 'read', pg_damage_state = 'shown_unread', pg_mvp_state = 'not_shown', "
        "pg_blue_towers = 7, pg_red_orange_buffs = 9 WHERE match_id = 'sol_g1'"
    )
    upgraded.commit()

    # Invalid values rejected by CHECK constraints.
    with pytest.raises(sqlite3.IntegrityError):
        upgraded.execute("UPDATE vod_player_postgame SET level = 16 WHERE match_id = 'sol_g1'")
    with pytest.raises(sqlite3.IntegrityError):
        upgraded.execute("UPDATE vod_player_postgame SET teamfight_participation = 105 WHERE match_id = 'sol_g1'")
    with pytest.raises(sqlite3.IntegrityError):
        upgraded.execute("UPDATE vod_matches SET pg_mvp_state = 'guessed' WHERE match_id = 'sol_g1'")
    upgraded.close()
