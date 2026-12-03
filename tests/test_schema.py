import sqlite3
import pytest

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
    # ADR-0007: occluded/missing telemetry stays NULL, never fabricated 0.
    conn.execute(
        """
        INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid)
        VALUES ('m6_g5', 0, 10.0, 'REPLAY', 0)
        """
    )
    row = conn.execute("SELECT * FROM vod_hud_frames WHERE match_id='m6_g5'").fetchone()
    assert row["game_clock_s"] is None
    assert row["blue_gold"] is None
    assert row["is_valid"] == 0

    # Invalid confidence (>1.0) must be rejected at the schema boundary.
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_players (match_id, side, slot, hero, hero_confidence)
            VALUES ('m6_g5', 'blue', 0, 'Fanny', 1.5)
            """
        )

    # Invalid scene name must be rejected.
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid)
            VALUES ('m6_g5', 1, 10.5, 'BOGUS_SCENE', 1)
            """
        )

    # Cascade delete removes child rows cleanly.
    conn.execute("DELETE FROM vod_matches WHERE match_id='m6_g5'")
    assert conn.execute("SELECT COUNT(*) FROM vod_hud_frames").fetchone()[0] == 0
    conn.close()


def test_draft_fingerprints_are_order_agnostic_and_null_when_incomplete():
    blue = ["Fanny", "Zhuxin", "Hylos", "Harith", "Phoveus"]
    red = ["Suyou", "Aurora", "Chou", "Bruno", "Gloo"]
    blue_bans = ["Hayabusa", "Ling", "Chip", "Mathilda", "Yve"]
    red_bans = ["Joy", "Luo Yi", "Gatotkaca", "Beatrix", "Khaleed"]

    fp1, full1 = draft_fingerprints(blue, red, blue_bans, red_bans)
    fp2, full2 = draft_fingerprints(list(reversed(blue)), list(reversed(red)), list(reversed(blue_bans)), list(reversed(red_bans)))
    assert fp1 is not None and len(fp1) == 64
    assert fp1 == fp2
    assert full1 == full2

    # Swapping blue and red produces a distinct fingerprint so side assignment is preserved.
    fp_swapped, _ = draft_fingerprints(red, blue)
    assert fp_swapped != fp1

    # Missing or unresolved hero slot -> None (ADR-0007).
    assert draft_fingerprints(blue[:4] + [None], red) == (None, None)
    assert draft_fingerprints(blue[:4], red) == (None, None)
    fp_only, full_missing = draft_fingerprints(blue, red, blue_bans[:2] + [None], red_bans)
    assert fp_only == fp1 and full_missing is None
