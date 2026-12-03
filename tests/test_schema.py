import sqlite3
import pytest

from draftvision.ocr.draft import HeroResolver
from draftvision.schema import TABLE_NAMES, draft_fingerprints, open_db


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

    # vod_spell_events: ULT_USED requires spell_name NULL; SPELL_USED requires canonical spell and min<=max.
    conn.execute(
        """
        INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, cooldown_source)
        VALUES ('m6_g5', 'blue', 0, NULL, 'ULT_USED', 120.0, 'ult_pip')
        """
    )
    conn.execute(
        """
        INSERT INTO vod_spell_events (
            match_id, side, slot, spell_name, event_type, vod_time_s,
            t_cast_min_s, t_cast_max_s, cooldown_source
        ) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 125.0, 100.0, 120.0, 'back_projected_pyt_range')
        """
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_spell_events (
                match_id, side, slot, spell_name, event_type, vod_time_s, t_cast_min_s, t_cast_max_s
            ) VALUES ('m6_g5', 'blue', 0, 'Flicker', 'SPELL_USED', 125.0, 130.0, 120.0)
            """
        )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s)
            VALUES ('m6_g5', 'blue', 0, 'FakeSpell', 'SPELL_USED', 125.0)
            """
        )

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
