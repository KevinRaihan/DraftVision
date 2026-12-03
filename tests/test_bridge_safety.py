"""Bridge safety tests (T-0130): swap flag, contradicting teams, destination refusal, row replacement."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from draftvision.bridge import export_to_draftpicks_db, find_draftpicks_game_key
from draftvision.events import VodEvent, save_events_to_db
from draftvision.schema import DDL, draft_fingerprints, open_db

BLUE = ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"]
RED = ["Irithel", "Khaleed", "Yve", "Alpha", "Edith"]


def _dp_db(path: Path) -> sqlite3.Connection:
    dp = sqlite3.connect(str(path))
    dp.execute(
        """
        CREATE TABLE game (
            game_key TEXT PRIMARY KEY, tournament TEXT, date TEXT,
            team1 TEXT, team2 TEXT, side_known INTEGER NOT NULL, blue_team_index INTEGER,
            team1_picks TEXT NOT NULL, team2_picks TEXT NOT NULL,
            team1_bans TEXT NOT NULL, team2_bans TEXT NOT NULL
        )
        """
    )
    dp.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "g1",
            "M6 World Championship",
            "2024-12-15",
            "FNATIC ONIC PH",
            "Team Liquid ID",
            1,
            2,
            json.dumps(RED),
            json.dumps(BLUE),
            json.dumps([]),
            json.dumps([]),
        ),
    )
    dp.commit()
    dp.row_factory = sqlite3.Row
    return dp


def test_swapped_sides_against_known_game_is_flagged_not_joined(tmp_path):
    dp = _dp_db(tmp_path / "mlbb.db")
    fps = draft_fingerprints(RED, BLUE)
    res = find_draftpicks_game_key(dp, fp_picks=fps.fp_picks, fp_unordered=fps.fp_unordered)
    dp.close()
    assert res.game_key is None
    assert res.match_method == "swapped_sides"


def test_unordered_join_only_for_side_unknown_games(tmp_path):
    b2 = ["Fanny", "Luo Yi", "Gatotkaca", "Harith", "Phoveus"]
    r2 = ["Suyou", "Aurora", "Chou", "Bruno", "Gloo"]
    dp = _dp_db(tmp_path / "mlbb.db")
    dp.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("g2", "MPL ID S16", "2025-10-01", "ONIC", "AE", 0, None, json.dumps(r2), json.dumps(b2), json.dumps([]), json.dumps([])),
    )
    dp.commit()
    fps = draft_fingerprints(b2, r2)
    res = find_draftpicks_game_key(dp, fp_picks=fps.fp_picks, fp_unordered=fps.fp_unordered)
    dp.close()
    assert res.game_key == "g2" and res.match_method == "fp_unordered"


def test_contradicting_team_names_give_no_key(tmp_path):
    dp = _dp_db(tmp_path / "mlbb.db")
    fps = draft_fingerprints(BLUE, RED)
    res = find_draftpicks_game_key(
        dp,
        fp_picks=fps.fp_picks,
        fp_unordered=fps.fp_unordered,
        team_hints=("Nobody Esports", "Wrong Team"),
    )
    dp.close()
    assert res.game_key is None


def test_matching_team_names_still_join(tmp_path):
    dp = _dp_db(tmp_path / "mlbb.db")
    fps = draft_fingerprints(BLUE, RED)
    res = find_draftpicks_game_key(
        dp,
        fp_picks=fps.fp_picks,
        fp_unordered=fps.fp_unordered,
        team_hints=("Team Liquid ID", "FNATIC ONIC PH"),
    )
    dp.close()
    assert res.game_key == "g1"


def test_export_refuses_missing_destination_and_non_draftpicks_db(tmp_path):
    src = open_db(":memory:")
    src.execute("INSERT INTO vod_matches(match_id) VALUES ('m')")
    missing = tmp_path / "nope" / "mlbb.db"
    summary = export_to_draftpicks_db(src, missing, "m")
    assert summary.refusal and summary.draftpicks_game_key is None
    assert not missing.exists()
    plain = tmp_path / "plain.db"
    plain_conn = sqlite3.connect(str(plain))
    plain_conn.executescript(DDL)
    plain_conn.commit()
    plain_conn.close()
    summary = export_to_draftpicks_db(src, plain, "m")
    assert summary.refusal and "game table" in summary.refusal
    src.close()


def test_re_export_replaces_rows_and_leaves_game_table_untouched(tmp_path):
    dp_path = tmp_path / "mlbb.db"
    dp = _dp_db(dp_path)
    game_before = [tuple(r) for r in dp.execute("SELECT * FROM game ORDER BY game_key")]
    dp.close()

    src = open_db(":memory:")
    fps = draft_fingerprints(BLUE, RED)
    src.execute(
        "INSERT INTO vod_matches(match_id, fp_picks, fp_unordered, blue_team, red_team) VALUES ('m', ?, ?, 'Team Liquid ID', 'FNATIC ONIC PH')",
        (fps.fp_picks, fps.fp_unordered),
    )
    save_events_to_db(
        src,
        "m",
        [
            VodEvent("KILL", 100.0, 100.0, side="blue", confidence=0.6, dedup_key="kill:blue:1"),
            VodEvent("KILL", 101.0, 101.0, side="blue", confidence=0.6, dedup_key="kill:blue:2"),
        ],
    )
    first = export_to_draftpicks_db(src, dp_path, "m")
    assert first.draftpicks_game_key == "g1"
    assert first.rows_exported["vod_events"] == 2

    src.execute("DELETE FROM vod_events WHERE dedup_key = 'kill:blue:2'")
    src.execute("UPDATE vod_events SET game_clock_s = 140.0, confidence = 0.98")
    src.commit()
    second = export_to_draftpicks_db(src, dp_path, "m")
    assert second.rows_exported["vod_events"] == 1

    verify = sqlite3.connect(str(dp_path))
    stored = verify.execute("SELECT game_clock_s, confidence, dedup_key FROM vod_events WHERE match_id='m'").fetchall()
    assert stored == [(140.0, 0.98, "kill:blue:1")]
    assert [tuple(r) for r in verify.execute("SELECT * FROM game ORDER BY game_key")] == game_before
    verify.close()
    src.close()
