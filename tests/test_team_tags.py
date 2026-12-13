"""Tests for cross-screen and data-built team tag confirmation (T-0248, made-up names only)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from draftvision.bridge import (
    export_to_vod_db,
    load_competition_teams_from_db,
    strict_tag_matches_team,
)
from draftvision.ocr.draft import reconcile_team_tag
from draftvision.schema import draft_fingerprints, open_db


def test_t0248_strict_tag_matches_rejects_sponsor_glue_and_split_fragments():
    # Valid exact, acronym, first-core-token, and single-word abbreviation tags pass.
    assert strict_tag_matches_team("KORA", "KORA")
    assert strict_tag_matches_team("AB", "Alpha Bravo")
    assert strict_tag_matches_team("DORN", "Dorn United Esports")
    assert strict_tag_matches_team("VEP", "Vexa Prime")
    assert strict_tag_matches_team("SPN", "Supernova")
    assert strict_tag_matches_team("TLID", "Team Lumina ID")

    # Misread tags, sponsor-glued tags, and trailing split halves are rejected.
    assert not strict_tag_matches_team("QNL", "QNIC")
    assert not strict_tag_matches_team("KORA INS", "KORA")
    assert not strict_tag_matches_team("KORA DO", "KORA")
    assert not strict_tag_matches_team("ALIER", "Alpha Bravo")
    assert not strict_tag_matches_team("BRAVO", "Alpha Bravo")


def test_t0248_reconcile_requires_second_screen_or_known_teams():
    # Single unconfirmed draft tag with no other screen and no known team list -> NULL.
    assert reconcile_team_tag("QNL", 1.0, []) == (None, None)

    # Draft vs top_bar disagreement (1 vs 1, no 3rd screen, no known list) -> NULL.
    assert reconcile_team_tag("QNL", 1.0, [("top_bar", "QNIC", 1.0)]) == (None, None)

    # Draft misread overridden when BOTH top_bar and postgame agree at high confidence.
    tag, conf = reconcile_team_tag(
        "QNL",
        1.0,
        [("top_bar", "QNIC", 1.0), ("postgame", "QNIC", 1.0)],
    )
    assert tag == "QNIC" and conf == 1.0

    # Low-confidence non-draft agreement does NOT override a differing draft tag -> NULL.
    assert (
        reconcile_team_tag(
            "VEXQ",
            1.0,
            [("top_bar", "VEXO", 0.5), ("postgame", "VEXO CLAN", 1.0)],
        )
        == (None, None)
    )

    # Glued sponsor word on draft is stripped to the clean agreed top-bar tag.
    tag2, conf2 = reconcile_team_tag("KORA INS", 0.99, [("top_bar", "KORA", 0.95)])
    assert tag2 == "KORA" and conf2 == 0.95

    # Concise draft tag confirmed by full top-bar org name keeps concise draft tag.
    tag3, _ = reconcile_team_tag("AB", 0.95, [("top_bar", "ALPHA BRAVO ESPORTS", 1.0)])
    assert tag3 == "AB"


def test_t0248_reconcile_with_data_built_competition_teams():
    known = {"QNIC", "Alpha Bravo", "KORA", "Dorn United Esports"}

    # Wrong draft tag rejected, valid top_bar tag confirmed by competition list.
    tag, _ = reconcile_team_tag("QNL", 1.0, [("top_bar", "QNIC", 0.92)], known_teams=known)
    assert tag == "QNIC"

    # Unconfirmed misread with no valid alternative -> NULL.
    assert reconcile_team_tag("QNL", 1.0, [], known_teams=known) == (None, None)
    assert reconcile_team_tag("KORA INS", 1.0, [], known_teams=known) == (None, None)
    assert reconcile_team_tag("BRAVO", 1.0, [], known_teams=known) == (None, None)

    # Valid tag in competition list is confirmed even on a single screen.
    tag_ok, _ = reconcile_team_tag("AB", 0.90, [], known_teams=known)
    assert tag_ok == "AB"

    # Two screens pointing to two DIFFERENT valid teams -> NULL (contradiction).
    assert (
        reconcile_team_tag("QNIC", 1.0, [("top_bar", "KORA", 1.0)], known_teams=known)
        == (None, None)
    )


def test_t0248_export_to_vod_db_nulls_unmatched_tags_and_joins(tmp_path: Path):
    dp_db = tmp_path / "league_data.db"
    conn_dp = sqlite3.connect(str(dp_db))
    conn_dp.execute(
        """
        CREATE TABLE game (
            game_key TEXT PRIMARY KEY,
            tournament TEXT,
            date TEXT,
            team1 TEXT,
            team2 TEXT,
            side_known INTEGER NOT NULL,
            blue_team_index INTEGER,
            team1_picks TEXT,
            team2_picks TEXT,
            team1_bans TEXT,
            team2_bans TEXT
        )
        """
    )
    bp = ["HeroA", "HeroB", "HeroC", "HeroD", "HeroE"]
    rp = ["HeroF", "HeroG", "HeroH", "HeroI", "HeroJ"]
    fps = draft_fingerprints(bp, rp, [], [])
    conn_dp.execute(
        """
        INSERT INTO game VALUES (
            'gk_1', 'Cup/Region/Season 1', '2026-01-01',
            'QNIC', 'KORA', 1, 1, ?, ?, '[]', '[]'
        )
        """,
        (json.dumps(bp), json.dumps(rp)),
    )
    conn_dp.commit()

    teams = load_competition_teams_from_db(conn_dp, tournament_hint="Cup/Region/Season 1")
    assert teams == {"QNIC", "KORA"}
    conn_dp.close()

    src_db = tmp_path / "src.db"
    sc = open_db(src_db)
    sc.execute(
        """
        INSERT INTO vod_matches (
            match_id, blue_team, blue_team_confidence,
            red_team, red_team_confidence, fp_picks, fp_unordered
        ) VALUES ('m1', 'QNL', 1.0, 'KORA INS', 0.99, ?, ?)
        """,
        (fps.fp_picks, fps.fp_unordered),
    )
    sc.commit()
    sc.close()

    vod_db = tmp_path / "vod.db"
    summary = export_to_vod_db(
        src_db,
        vod_db,
        draftpicks_db=dp_db,
        tournament_hint="Cup/Region/Season 1",
    )
    assert summary.refusal is None
    assert summary.matches_joined == 1

    vc = sqlite3.connect(str(vod_db))
    row = vc.execute(
        "SELECT blue_team, blue_team_confidence, red_team, red_team_confidence, draftpicks_game_key "
        "FROM vod_matches WHERE match_id='m1'"
    ).fetchone()
    vc.close()
    assert row == (None, None, None, None, "gk_1")
