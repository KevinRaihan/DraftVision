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


def test_t0144_broadcast_tags_initials_unknown_neutral_contradictions_and_recompute_key(tmp_path):
    """T-0144: tags/initials join, unknown tags stay neutral, bare regions/1-char veto, export recomputes stale keys, clean team vote."""
    from draftvision.ocr.draft import DraftResult, DraftSlot, aggregate_draft_sequence

    dp_path = tmp_path / "mlbb_t0144.db"
    dp = _dp_db(dp_path)
    blue2 = ["Harith", "Grock", "Fanny", "Pharsa", "Arlott"]
    red2 = ["Kimmy", "Yu Zhong", "Lancelot", "Chou", "Angela"]
    dp.execute(
        "INSERT INTO game VALUES (?, 'MPL ID S16', '2025-11-01', 'ONIC', 'Alter Ego', 1, 1, ?, ?, '[]', '[]')",
        ("g2", json.dumps(blue2), json.dumps(red2)),
    )
    blue3 = ["Wanwan", "Tigreal", "Ling", "Kagura", "Lapu-Lapu"]
    red3 = ["Beatrix", "Khufra", "Nolan", "Valentina", "Terizla"]
    dp.execute(
        "INSERT INTO game VALUES (?, 'MSC 2025', '2025-07-10', 'Selangor Red Giants', 'Team Falcons', 1, 1, ?, ?, '[]', '[]')",
        ("g3", json.dumps(blue3), json.dumps(red3)),
    )
    dp.commit()

    fps1 = draft_fingerprints(BLUE, RED)
    fps2 = draft_fingerprints(blue2, red2)
    fps3 = draft_fingerprints(blue3, red3)

    # 1. Broadcast tags, initials, OCR '1D' -> 'ID', and unknown tag neutral.
    for hints in (("FNOP", "TLID"), ("FNATIC ONIC PH", "TEAM LIQUID 1D"), ("ONIC PH", "LIQUID ID"), ("ZZQX", "TLID")):
        r = find_draftpicks_game_key(dp, fp_picks=fps1.fp_picks, fp_unordered=fps1.fp_unordered, team_hints=hints)
        assert r.game_key == "g1", f"Expected g1 for {hints}, got {r}"
    for hints in (("ONIC", "AE"), ("ONIC ESPORTS", "ALTER EGO ESPORTS"), ("ONIC ID", "ALTER EGO")):
        r = find_draftpicks_game_key(dp, fp_picks=fps2.fp_picks, fp_unordered=fps2.fp_unordered, team_hints=hints)
        assert r.game_key == "g2", f"Expected g2 for {hints}, got {r}"
    # Unseen team initials derived without hardcoding: Selangor Red Giants -> SRG
    r3 = find_draftpicks_game_key(dp, fp_picks=fps3.fp_picks, fp_unordered=fps3.fp_unordered, team_hints=("SRG", "FLCN"))
    assert r3.game_key == "g3"

    # 2. Contradictions & invalid bare region/1-char hints veto!
    for bad in (("RRQ Hoshi", "EVOS"), ("Team Liquid ID", "Alter Ego"), ("I", "L"), ("ID", "PH")):
        r = find_draftpicks_game_key(dp, fp_picks=fps1.fp_picks, fp_unordered=fps1.fp_unordered, team_hints=bad)
        assert r.game_key is None, f"Expected None for {bad}, got {r}"
    dp.close()

    # 3. Export recomputes key even when vod_matches.draftpicks_game_key already held an old key!
    src = open_db(":memory:")
    src.execute(
        "INSERT INTO vod_matches(match_id, fp_picks, fp_unordered, draftpicks_game_key) VALUES ('m_re', ?, ?, 'g1')",
        (fps1.fp_picks, fps1.fp_unordered),
    )
    assert export_to_draftpicks_db(src, dp_path, "m_re").draftpicks_game_key == "g1"
    # Draft changes to g2 -> stale 'g1' must be replaced by 'g2'!
    src.execute("UPDATE vod_matches SET fp_picks = ?, fp_unordered = ?", (fps2.fp_picks, fps2.fp_unordered))
    src.commit()
    res_g2 = export_to_draftpicks_db(src, dp_path, "m_re")
    assert res_g2.draftpicks_game_key == "g2" and res_g2.match_method == "fp_picks"
    # Draft withdrawn -> stale key cleared to None!
    src.execute("UPDATE vod_matches SET fp_picks = NULL, fp_unordered = NULL")
    src.commit()
    res_none = export_to_draftpicks_db(src, dp_path, "m_re")
    assert res_none.draftpicks_game_key is None
    src.close()

    # 4. Noisy team name ('n03 AE' at higher confidence) loses to clean 'AE' in aggregate_draft_sequence!
    empty_b = [DraftSlot("blue", i, None, None, None, None, None) for i in range(5)]
    empty_r = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
    f1 = DraftResult("ONIC", "n03 AE", empty_b, empty_r, [None] * 5, [None] * 5, None, None, None, 0.95, 0.99)
    f2 = DraftResult("ONIC", "AE", empty_b, empty_r, [None] * 5, [None] * 5, None, None, None, 0.95, 0.90)
    agg = aggregate_draft_sequence([(1.0, f1), (2.0, f2)])
    assert agg.red_team == "AE"


def test_t0148_team_veto_applies_to_side_unknown_unordered_matches(tmp_path):
    """Contradicting team hints must also veto side_known=0 (fp_unordered) matches (T-0148)."""
    dp_path = tmp_path / "mlbb_unord_veto.db"
    dp = _dp_db(dp_path)
    blue2 = ["Harith", "Grock", "Fanny", "Pharsa", "Arlott"]
    red2 = ["Kimmy", "Yu Zhong", "Lancelot", "Chou", "Angela"]
    dp.execute(
        "INSERT INTO game VALUES ('g_unord', 'M6', '2024-12-15', 'Team Liquid ID', 'Fnatic ONIC PH', 0, 1, ?, ?, '[]', '[]')",
        (json.dumps(blue2), json.dumps(red2)),
    )
    dp.execute(
        "INSERT INTO game VALUES ('g_other', 'MPL ID S16', '2025-11-01', 'ONIC', 'Alter Ego', 1, 1, ?, ?, '[]', '[]')",
        (json.dumps(["Fanny", "Tigreal", "Ling", "Kagura", "Chou"]), json.dumps(["Beatrix", "Khufra", "Nolan", "Valentina", "Terizla"])),
    )
    dp.commit()

    # Side-swapped picks -> fp_picks does NOT match, only fp_unordered matches g_unord (side_known=0).
    swapped_fps = draft_fingerprints(red2, blue2)
    matched = find_draftpicks_game_key(
        dp,
        fp_picks=swapped_fps.fp_picks,
        fp_unordered=swapped_fps.fp_unordered,
        team_hints=("TLID", "FNOP"),
    )
    assert matched.game_key == "g_unord" and matched.match_method == "fp_unordered"

    vetoed = find_draftpicks_game_key(
        dp,
        fp_picks=swapped_fps.fp_picks,
        fp_unordered=swapped_fps.fp_unordered,
        team_hints=("ONIC", "Alter Ego"),
    )
    assert vetoed.game_key is None
    dp.close()
