"""Phase 1 tests: single-pass analyze-match CLI, full-clip defaults, bridge tuple-row support, ocr-draft --db."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.bridge import find_draftpicks_game_key
from draftvision.cli import build_parser, main as cli_main
from draftvision.schema import draft_fingerprints, open_db


REPO_ROOT = Path(__file__).resolve().parent.parent
M6_CLIP = REPO_ROOT / "outputs" / "clips" / "m6_g5_700_790.mp4"
M6_DRAFT = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_300s.png"


def test_cli_duration_defaults_to_none_for_full_clip_analysis():
    parser = build_parser()
    for cmd in ("analyze-hud", "analyze-spells", "analyze-items", "analyze-minimap", "analyze-match"):
        args = parser.parse_args([cmd, "--vod", "dummy.mp4", "--profile", "profiles/m6_world.yaml"])
        assert args.duration is None, f"{cmd} must default --duration to None (full VOD)"


def test_bridge_find_draftpicks_game_key_works_without_row_factory():
    """find_draftpicks_game_key must work on plain sqlite3.Connection (row_factory=None)."""
    conn = sqlite3.connect(":memory:")
    assert conn.row_factory is None
    conn.execute(
        """
        CREATE TABLE game (
            game_key TEXT PRIMARY KEY,
            tournament TEXT,
            date TEXT,
            team1 TEXT,
            team2 TEXT,
            side_known INTEGER,
            blue_team_index INTEGER,
            team1_picks TEXT,
            team2_picks TEXT,
            team1_bans TEXT,
            team2_bans TEXT
        )
        """
    )
    blue = ["Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger"]
    red = ["Irithel", "Khaleed", "Edith", "Alpha", "Yve"]
    conn.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, 1, 1, ?, ?, '[]', '[]')",
        ("M6#G5", "M6 World Championship", "2024-12-15", "TLID", "FNOP", json.dumps(blue), json.dumps(red)),
    )
    fps = draft_fingerprints(blue, red)
    res = find_draftpicks_game_key(conn, fp_picks=fps.fp_picks, fp_unordered=fps.fp_unordered, tournament_hint="M6")
    assert res.game_key == "M6#G5"
    assert res.match_method == "fp_picks"
    assert res.candidate_count == 1
    conn.close()


def test_ocr_draft_cli_persists_to_db_and_analyze_match_fails_on_blank_video(tmp_path, capsys):
    db_path = tmp_path / "draft_cli.db"
    if M6_DRAFT.exists():
        rc = cli_main(
            [
                "ocr-draft",
                "--image",
                str(M6_DRAFT),
                "--profile",
                str(REPO_ROOT / "profiles" / "m6_world.yaml"),
                "--catalog",
                str(REPO_ROOT / "data" / "catalog" / "catalog.json"),
                "--heroes-dir",
                str(REPO_ROOT / "data" / "assets" / "heroes"),
                "--db",
                str(db_path),
                "--match-id",
                "m6_test",
                "--vod-time",
                "300.0",
            ]
        )
        assert rc == 0
        capsys.readouterr()
        conn = open_db(db_path)
        cnt = conn.execute("SELECT COUNT(*) FROM vod_players WHERE match_id='m6_test' AND ign IS NOT NULL").fetchone()[0]
        assert cnt == 10
        conn.close()

    blank = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (1920, 1080))
    black = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(4):
        writer.write(black)
    writer.release()

    rc_blank = cli_main(
        [
            "analyze-match",
            "--vod",
            str(blank),
            "--profile",
            str(REPO_ROOT / "profiles" / "m6_world.yaml"),
            "--fps",
            "1",
            "--duration",
            "2",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc_blank == 1
    assert payload["error"]


@pytest.mark.skipif(not M6_CLIP.exists(), reason="Real M6 clip not present")
def test_analyze_match_single_pass_auto_profile_on_real_m6_clip(tmp_path, capsys):
    db_path = tmp_path / "single_pass.db"
    rc = cli_main(
        [
            "analyze-match",
            "--vod",
            str(M6_CLIP),
            "--profile",
            "auto",
            "--profiles-dir",
            str(REPO_ROOT / "profiles"),
            "--fps",
            "1",
            "--duration",
            "10",
            "--catalog",
            str(REPO_ROOT / "data" / "catalog" / "catalog.json"),
            "--heroes-dir",
            str(REPO_ROOT / "data" / "assets" / "heroes"),
            "--spells-dir",
            str(REPO_ROOT / "data" / "assets" / "spells"),
            "--items-dir",
            str(REPO_ROOT / "data" / "assets" / "items"),
            "--blue-heroes",
            "Zhuxin,Hayabusa,Hilda,Carmilla,Granger",
            "--red-heroes",
            "Irithel,Khaleed,Edith,Alpha,Yve",
            "--db",
            str(db_path),
            "--match-id",
            "m6_sp",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["profile"] == "m6_world"
    assert out["valid_gameplay_frames"] >= 6
    assert out["minimap_tracks"] > 0
    conn = open_db(db_path)
    assert conn.execute("SELECT COUNT(*) FROM vod_hud_frames WHERE match_id='m6_sp' AND is_valid=1").fetchone()[0] >= 6
    assert conn.execute("SELECT COUNT(*) FROM vod_minimap_tracks WHERE match_id='m6_sp'").fetchone()[0] > 0
    conn.close()
