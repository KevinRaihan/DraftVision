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


def test_t0161_bridge_generic_bare_region_contradiction_initials_and_analyze_clears_key(tmp_path, monkeypatch):
    """T-0161: guard bare generic/region hints, region contradictions, unlisted initials, and stale key clearing in analyze_match."""
    import numpy as np
    from draftvision import pipeline
    from draftvision.bridge import _team_matches_hint
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    # 1. Bare generic org word ('PRO') whose text happens to equal a team's generated initials ('Prime Red Owls' -> 'pro')
    #    must still NEVER match because h_core is empty.
    assert _team_matches_hint("PRO", "Prime Red Owls") is False
    assert _team_matches_hint("ID", "Team Liquid ID") is False

    # 2. Contradicting explicit region codes with identical core name ('Team Liquid PH' vs 'Team Liquid ID').
    assert _team_matches_hint("Team Liquid PH", "Team Liquid ID") is False
    assert _team_matches_hint("ONIC ID", "FNATIC ONIC PH") is False
    assert _team_matches_hint("Team Liquid ID", "Team Liquid ID") is True

    # 3. Generated initials for teams NOT in _COMMON_TEAM_TAGS (e.g. 'Aurora Gaming' -> 'ag', 'Keep Best Gaming' -> 'kbg').
    assert _team_matches_hint("AG", "Aurora Gaming") is True
    assert _team_matches_hint("KBG", "Keep Best Gaming") is True

    dp_path = tmp_path / "mlbb_t0161.db"
    dp = _dp_db(dp_path)
    b_unlisted = ["Fanny", "Tigreal", "Ling", "Kagura", "Chou"]
    r_unlisted = ["Beatrix", "Khufra", "Nolan", "Valentina", "Terizla"]
    dp.execute(
        "INSERT INTO game VALUES ('g_init', 'M6', '2024-12-10', 'Aurora Gaming', 'Keep Best Gaming', 1, 1, ?, ?, '[]', '[]')",
        (json.dumps(b_unlisted), json.dumps(r_unlisted)),
    )
    dp.commit()
    fps_init = draft_fingerprints(b_unlisted, r_unlisted)
    assert find_draftpicks_game_key(
        dp, fp_picks=fps_init.fp_picks, fp_unordered=fps_init.fp_unordered, team_hints=("AG", "KBG")
    ).game_key == "g_init"
    fps1 = draft_fingerprints(BLUE, RED)
    assert find_draftpicks_game_key(
        dp, fp_picks=fps1.fp_picks, fp_unordered=fps1.fp_unordered, team_hints=("Team Liquid PH", "FNATIC ONIC PH")
    ).game_key is None
    dp.close()

    # 4. analyze_match(..., draftpicks_db=...) must clear a stale draftpicks_game_key when no game matches.
    vod_db = tmp_path / "vod_stale.db"
    conn = open_db(vod_db)
    conn.execute(
        "INSERT INTO vod_matches (match_id, profile_name, draftpicks_game_key) VALUES ('m_stale', 'm6_world', 'g1')"
    )
    conn.commit()
    conn.close()

    repo_root = Path(__file__).resolve().parents[1]
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fake_frames = [Frame(index=i, vod_time_s=float(i), image_bgr=blank) for i in range(4)]
    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(fake_frames))
    monkeypatch.setattr(
        pipeline,
        "observe_frame",
        lambda *a, frame_idx, vod_time_s, **kw: SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=100.0 + vod_time_s,
            clock_confidence=0.95,
            has_minimap=True,
        ),
    )
    summary = pipeline.analyze_match(
        vod="synthetic.mp4",
        profile_path=str(repo_root / "profiles" / "m6_world.yaml"),
        db_path=str(vod_db),
        match_id="m_stale",
        fps=1.0,
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=False,
        enable_postgame=False,
        draftpicks_db=str(dp_path),
    )
    assert summary.error is None
    assert summary.draftpicks_game_key is None
    verify = open_db(vod_db)
    stored_key = verify.execute("SELECT draftpicks_game_key FROM vod_matches WHERE match_id='m_stale'").fetchone()[0]
    verify.close()
    assert stored_key is None


def test_t0159_export_to_vod_db_refuses_mlbb_and_exports_directory_idempotently(tmp_path: Path) -> None:
    """T-0159: export_to_vod_db refuses mlbb.db (byte-identical), creates standalone vod.db from a dir, joins read-only, and is idempotent."""
    import hashlib
    from draftvision.bridge import export_to_vod_db
    from draftvision.cli import main as cli_main

    # 1. Build a fake read-only DraftPicks mlbb.db with made-up heroes and teams.
    dp_path = tmp_path / "mlbb.db"
    b_heroes = ["HeroA1", "HeroA2", "HeroA3", "HeroA4", "HeroA5"]
    r_heroes = ["HeroB1", "HeroB2", "HeroB3", "HeroB4", "HeroB5"]
    dp = sqlite3.connect(str(dp_path))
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
            "fake_g1",
            "Test League S1",
            "2025-10-15 18:00",
            "Solar Wolves",
            "Lunar Foxes",
            1,
            1,
            json.dumps(b_heroes),
            json.dumps(r_heroes),
            "[]",
            "[]",
        ),
    )
    dp.commit()
    dp.close()
    sha_before = hashlib.sha256(dp_path.read_bytes()).hexdigest()

    # 2. Build a directory of two synthetic DraftVision per-match DBs.
    dbs_dir = tmp_path / "season_dbs"
    dbs_dir.mkdir()
    fps1 = draft_fingerprints(b_heroes, r_heroes)

    for idx, (mid, fp_p, fp_u, winner) in enumerate(
        (
            ("fake_m1", fps1.fp_picks, fps1.fp_unordered, "blue"),
            ("fake_m2", None, None, "red"),
        )
    ):
        c = open_db(dbs_dir / f"{mid}.db")
        c.execute(
            "INSERT INTO vod_matches (match_id, blue_team, red_team, winner_side, fp_picks, fp_unordered) "
            "VALUES (?, 'Solar Wolves', 'Lunar Foxes', ?, ?, ?)",
            (mid, winner, fp_p, fp_u),
        )
        c.execute(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, hero, hero_confidence) "
            "VALUES (?, 'blue', 0, 'Zelmar', 0.95, ?, 0.96)",
            (mid, b_heroes[idx]),
        )
        c.execute(
            "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, confidence) "
            "VALUES (?, 'blue', 0, ?, ?, 1, 5, 0.94)",
            (mid, b_heroes[idx], 4 + idx),
        )
        c.commit()
        c.close()

    # 3. Direct refusal on mlbb.db (by filename AND by native `game` table on a renamed copy).
    ref_named = export_to_vod_db(dbs_dir, dp_path)
    assert ref_named.refusal is not None and "mlbb.db" in ref_named.refusal
    renamed_dp = tmp_path / "other_name.db"
    renamed_dp.write_bytes(dp_path.read_bytes())
    ref_table = export_to_vod_db(dbs_dir, renamed_dp)
    assert ref_table.refusal is not None and "game" in ref_table.refusal

    # CLI must also return exit 1 when pointed at mlbb.db.
    assert cli_main(["export-draftpicks", "--src-db", str(dbs_dir), "--dst-db", str(dp_path)]) == 1

    # 4. Export directory into a brand-new standalone vod.db with read-only draftpicks_db join.
    vod_db = tmp_path / "out" / "vod.db"
    assert (
        cli_main(
            [
                "export-draftpicks",
                "--src-db",
                str(dbs_dir),
                "--dst-db",
                str(vod_db),
                "--draftpicks-db",
                str(dp_path),
                "--tournament",
                "Test League S1",
            ]
        )
        == 0
    )
    assert vod_db.exists()

    # Run a second time to verify idempotency.
    second = export_to_vod_db(
        dbs_dir,
        vod_db,
        draftpicks_db=dp_path,
        tournament_hint="Test League S1",
    )
    assert second.refusal is None
    assert second.matches_exported == 2
    assert second.matches_joined == 1

    # Verify vod.db contents and byte-identical mlbb.db.
    vconn = sqlite3.connect(f"file:{vod_db}?mode=ro", uri=True)
    vconn.row_factory = sqlite3.Row
    matches = {
        r["match_id"]: dict(r)
        for r in vconn.execute("SELECT match_id, draftpicks_game_key, tournament, match_date FROM vod_matches")
    }
    assert len(matches) == 2
    assert matches["fake_m1"]["draftpicks_game_key"] == "fake_g1"
    assert matches["fake_m1"]["match_date"] == "2025-10-15 18:00"
    assert matches["fake_m2"]["match_date"] is None
    assert vconn.execute("SELECT COUNT(*) FROM vod_players").fetchone()[0] == 2
    assert vconn.execute("SELECT COUNT(*) FROM vod_player_postgame").fetchone()[0] == 2
    vconn.close()

    sha_after = hashlib.sha256(dp_path.read_bytes()).hexdigest()
    assert sha_after == sha_before


def test_t0254_export_refuses_nonexistent_mlbb_by_name_and_opens_draftpicks_readonly(tmp_path: Path, monkeypatch) -> None:
    """T-0159 / T-0254: non-existent mlbb.db is refused by filename alone, and draftpicks_db is opened strictly mode=ro."""
    from draftvision import bridge
    from draftvision.bridge import export_to_vod_db

    src_db = tmp_path / "fake_src.db"
    c = open_db(src_db)
    c.execute(
        "INSERT INTO vod_matches (match_id, blue_team, red_team, winner_side) VALUES ('m_ro', 'Solar Wolves', 'Lunar Foxes', 'blue')"
    )
    c.commit()
    c.close()

    # 1. Non-existent target named mlbb.db (case-insensitive) must be refused by filename alone without creating it.
    for fname in ("mlbb.db", "MLBB.DB"):
        nonexistent_mlbb = tmp_path / fname
        assert not nonexistent_mlbb.exists()
        ref = export_to_vod_db(src_db, nonexistent_mlbb)
        assert ref.refusal is not None and "mlbb.db" in ref.refusal.lower()
        assert not nonexistent_mlbb.exists()

    # 2. Verify draftpicks_db is explicitly opened with uri=True and mode=ro (not read-write).
    dp_path = tmp_path / "readonly_dp.db"
    dp = sqlite3.connect(str(dp_path))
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
    dp.commit()
    dp.close()

    real_connect = sqlite3.connect
    connect_calls: list[tuple[str, bool]] = []

    def _spy_connect(database, *args, **kwargs):
        connect_calls.append((str(database), bool(kwargs.get("uri", False))))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(bridge.sqlite3, "connect", _spy_connect)
    vod_out = tmp_path / "standalone_vod.db"
    res = export_to_vod_db(src_db, vod_out, draftpicks_db=dp_path)
    assert res.refusal is None
    dp_calls = [(db, uri) for db, uri in connect_calls if dp_path.name in db]
    assert dp_calls, "Expected export_to_vod_db to connect to draftpicks_db"
    assert all(uri and "mode=ro" in db for db, uri in dp_calls)


def test_t0304_export_to_vod_db_preserves_all_v10_columns_and_upgrades_v9_target(tmp_path: Path) -> None:
    """T-0304: export_to_vod_db copies every v10 postgame column and migrates an existing v9 vod.db."""
    from draftvision.bridge import export_to_vod_db

    src_db = tmp_path / "src_v10.db"
    c = open_db(src_db)
    c.execute(
        """
        INSERT INTO vod_matches (
            match_id, blue_team, red_team, winner_side,
            pg_scoreboard_state, pg_damage_state, pg_mvp_state,
            pg_blue_towers, pg_red_towers, pg_blue_turtles, pg_red_turtles,
            pg_blue_lords, pg_red_lords, pg_blue_orange_buffs, pg_red_orange_buffs,
            pg_blue_purple_buffs, pg_red_purple_buffs
        ) VALUES (
            'm_v10', 'SLW', 'LFX', 'blue',
            'read', 'read', 'read',
            9, 2, 3, 0,
            2, 0, 12, 8,
            11, 7
        )
        """
    )
    c.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, hero, hero_confidence) VALUES ('m_v10', 'blue', 0, 'Zelmar', 0.95, 'Starblade', 0.95)"
    )
    items_json = json.dumps(
        [
            {"slot": 0, "state": "item", "equip_id": None, "base_equip_id": 2304, "name": "Tough Boots", "confidence": 0.96},
            {"slot": 1, "state": "item", "equip_id": 2013, "base_equip_id": None, "name": "War Axe", "confidence": 0.99},
            {"slot": 2, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
            {"slot": 3, "state": "unread", "equip_id": None, "base_equip_id": None, "name": None, "confidence": None},
            {"slot": 4, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
            {"slot": 5, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
        ]
    )
    c.execute(
        """
        INSERT INTO vod_player_postgame (
            match_id, side, slot, hero, level, kills, deaths, assists, gold,
            gpm, hero_damage, damage_taken, turret_damage,
            teamfight_participation, mvp_score, is_mvp, final_items_json, confidence
        ) VALUES (
            'm_v10', 'blue', 0, 'Starblade', 15, 7, 1, 9, 13450,
            782.0, 68420, 41200, NULL,
            84, NULL, 1, ?, 0.95
        )
        """,
        (items_json,),
    )
    c.commit()
    c.close()

    # 1. Fresh vod.db receives every v10 match and player postgame column verbatim.
    fresh_vod = tmp_path / "fresh_vod.db"
    res = export_to_vod_db(src_db, fresh_vod)
    assert res.refusal is None
    assert res.matches_exported == 1

    vconn = sqlite3.connect(str(fresh_vod))
    vconn.row_factory = sqlite3.Row
    m = vconn.execute("SELECT * FROM vod_matches WHERE match_id = 'm_v10'").fetchone()
    assert m["pg_scoreboard_state"] == "read"
    assert m["pg_damage_state"] == "read"
    assert m["pg_mvp_state"] == "read"
    assert (m["pg_blue_towers"], m["pg_red_towers"]) == (9, 2)
    assert (m["pg_blue_turtles"], m["pg_red_turtles"]) == (3, 0)
    assert (m["pg_blue_lords"], m["pg_red_lords"]) == (2, 0)
    assert (m["pg_blue_orange_buffs"], m["pg_red_orange_buffs"]) == (12, 8)
    assert (m["pg_blue_purple_buffs"], m["pg_red_purple_buffs"]) == (11, 7)

    pg = vconn.execute("SELECT * FROM vod_player_postgame WHERE match_id = 'm_v10' AND side = 'blue' AND slot = 0").fetchone()
    assert pg["level"] == 15
    assert pg["hero_damage"] == 68420
    assert pg["damage_taken"] == 41200
    assert pg["turret_damage"] is None
    assert pg["gpm"] == 782.0
    assert pg["teamfight_participation"] == 84
    assert pg["mvp_score"] is None
    assert pg["is_mvp"] == 1
    assert json.loads(pg["final_items_json"])[0]["base_equip_id"] == 2304
    assert json.loads(pg["final_items_json"])[1]["equip_id"] == 2013
    vconn.close()

    # 2. Existing v9 vod.db (missing level & pg_* columns) upgrades cleanly and preserves older rows.
    legacy_vod = tmp_path / "legacy_v9_vod.db"
    lconn = open_db(legacy_vod)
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
        lconn.execute(f"ALTER TABLE vod_matches DROP COLUMN {col}")
    lconn.execute("DROP TABLE vod_player_postgame")
    lconn.executescript(
        """
        CREATE TABLE vod_player_postgame (
            match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
            side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
            slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
            hero TEXT,
            kills INTEGER,
            deaths INTEGER,
            assists INTEGER,
            gold INTEGER,
            gpm REAL,
            hero_damage INTEGER,
            damage_taken INTEGER,
            turret_damage INTEGER,
            teamfight_participation REAL CHECK (teamfight_participation BETWEEN 0.0 AND 1.0 OR teamfight_participation IS NULL),
            mvp_score REAL,
            is_mvp INTEGER,
            final_items_json TEXT,
            reconciled_with_hud INTEGER DEFAULT 0,
            confidence REAL,
            field_confidences_json TEXT,
            PRIMARY KEY (match_id, side, slot)
        );
        UPDATE vod_matches SET schema_version = '0.9.0';
        INSERT INTO vod_matches (match_id, schema_version, blue_team, red_team, winner_side) VALUES ('m_old', '0.9.0', 'SLW', 'LFX', 'red');
        INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, hero, hero_confidence) VALUES ('m_old', 'blue', 0, 'Kaelen', 0.9, 'Frostguard', 0.9);
        INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, confidence) VALUES ('m_old', 'blue', 0, 'Frostguard', 1, 4, 8, 0.9);
        PRAGMA user_version = 9;
        """
    )
    lconn.commit()
    lconn.close()

    res2 = export_to_vod_db(src_db, legacy_vod)
    assert res2.refusal is None
    lcheck = sqlite3.connect(str(legacy_vod))
    lcheck.row_factory = sqlite3.Row
    assert lcheck.execute("SELECT COUNT(*) FROM vod_matches").fetchone()[0] == 2
    old_pg = lcheck.execute("SELECT level, kills FROM vod_player_postgame WHERE match_id = 'm_old'").fetchone()
    assert old_pg["level"] is None and old_pg["kills"] == 1
    new_pg = lcheck.execute("SELECT level, hero_damage, teamfight_participation, is_mvp FROM vod_player_postgame WHERE match_id = 'm_v10'").fetchone()
    assert (new_pg["level"], new_pg["hero_damage"], new_pg["teamfight_participation"], new_pg["is_mvp"]) == (15, 68420, 84, 1)
    lcheck.close()


