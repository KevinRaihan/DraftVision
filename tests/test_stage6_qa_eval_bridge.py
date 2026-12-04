"""End-to-end tests for Stage 6 QA renderer, ground-truth eval, and DraftPicks bridge (T-0093)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.bridge import export_to_draftpicks_db, find_draftpicks_game_key
from draftvision.detectors.items import ItemPurchaseEvent, save_item_purchases_to_db
from draftvision.detectors.minimap import MinimapTrackPoint, save_minimap_tracks_to_db
from draftvision.detectors.spells import SpellEvent, SpellSlotReading, save_spell_events_to_db
from draftvision.eval import evaluate_match_against_gt
from draftvision.events import VodEvent, save_events_to_db
from draftvision.ocr.draft import DraftResult, DraftSlot, save_draft_to_db
from draftvision.ocr.hud import HUDFrameReading, save_hud_frames_to_db
from draftvision.profiles import load_profile
from draftvision.qa import render_qa_frame, render_qa_video
from draftvision.schema import draft_fingerprints, open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_DRAFTPICKS_DB = Path("/Users/kyv/Documents/DraftPicks/backend/data/mlbb.db")


def _make_synthetic_mp4(path: Path, frames: int = 4, fps: int = 2) -> None:
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"color=c=0x1e2630:s=1920x1080:r={fps}:d={frames / fps}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(cmd, check=True)


def test_qa_render_frame_and_mp4_roundtrip(tmp_path: Path) -> None:
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    hud = HUDFrameReading(
        frame_idx=1000, vod_time_s=1.0, scene="IN_GAME", is_valid=True,
        game_clock_s=372.0, clock_confidence=0.96,
        blue_kills=3, red_kills=6, kills_confidence=0.95,
        blue_gold=16300, red_gold=18400, gold_confidence=0.94,
        blue_turrets=0, red_turrets=1, turrets_confidence=0.95,
    )
    mm_tracks = [
        MinimapTrackPoint(1000, 1.0, 372.0, "blue", 3, "Hayabusa", 0.43, 0.31, "visible", 372.0, 0.94, "turtle_pit"),
        MinimapTrackPoint(1000, 1.0, 372.0, "red", 2, "Yve", 0.74, 0.76, "fog_last_seen", 360.0, None, "bot_lane"),
    ]
    sp_readings = [
        SpellSlotReading("blue", 0, "Flicker", None, 0.9, False, 1.04, 120.0, None, 0.0, True, 0.6),
        SpellSlotReading("red", 0, "Sprint", None, 0.8, True, 2.5, 90.0, 22, 0.9, False, 0.0),
    ]
    annotated = render_qa_frame(
        frame, prof, hud=hud, minimap_tracks=mm_tracks,
        turret_alive={"blue_top_outer": False},
        spell_readings=sp_readings,
        recent_events=["[06:12] KILL red", "[06:12] ULT_USED red[3]"],
    )
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)

    # Full MP4 render pipeline via ffmpeg stdin pipe.
    src_mp4 = tmp_path / "src.mp4"
    out_mp4 = tmp_path / "qa_out.mp4"
    _make_synthetic_mp4(src_mp4, frames=4, fps=2)
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_qa', 'm6_world')")
    save_hud_frames_to_db(conn, "m_qa", [hud])
    save_minimap_tracks_to_db(conn, "m_qa", mm_tracks)

    summary = render_qa_video(str(src_mp4), prof, out_mp4, conn=conn, match_id="m_qa", fps=2.0, start_s=0.0, duration_s=2.0)
    conn.close()
    assert summary["frames_written"] >= 3
    assert out_mp4.exists() and summary["size_bytes"] > 1000
    cap = cv2.VideoCapture(str(out_mp4))
    ok, read_back = cap.read()
    cap.release()
    assert ok and read_back.shape == (1080, 1920, 3)


def test_ground_truth_evaluator_computes_draft_hud_and_event_f1() -> None:
    conn = open_db(":memory:")
    blue = ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"]
    red = ["Irithel", "Khaleed", "Yve", "Alpha", "Edith"]
    fps = draft_fingerprints(blue, red)
    draft = DraftResult(
        blue_team="TLID", red_team="FNOP",
        blue_picks=[DraftSlot("blue", i, f"B{i}", h, 0.95, 0.94, "exact") for i, h in enumerate(blue)],
        red_picks=[DraftSlot("red", i, f"R{i}", h, 0.95, 0.94, "exact") for i, h in enumerate(red)],
        blue_bans=[None] * 5, red_bans=[None] * 5,
        fp_picks=fps.fp_picks, fp_full=fps.fp_full, fp_unordered=fps.fp_unordered,
    )
    save_draft_to_db(conn, "m_eval", draft, vod_time_s=300.0, profile_name="m6_world")
    save_hud_frames_to_db(conn, "m_eval", [
        HUDFrameReading(0, 720.0, "IN_GAME", True, 372.0, 0.98, 3, 6, 0.97, 16300, 18400, 0.96, 0, 1, 0.95),
    ])
    save_events_to_db(conn, "m_eval", [
        VodEvent("KILL", 371.0, 719.0, side="red", confidence=0.95, dedup_key="kill:red:6"),
        VodEvent("TURRET_DESTROYED", 390.0, 738.0, side="red", confidence=0.90, dedup_key="turret_destroyed:red:1"),
    ])
    save_spell_events_to_db(conn, "m_eval", [
        SpellEvent("red", 3, "Alpha", None, "ULT_USED", 718.0, 371.0, 371.0, 371.0, 371.0, None, None, "ult_pip", 1.0),
    ])
    save_item_purchases_to_db(conn, "m_eval", [
        ItemPurchaseEvent("red", 0, "Irithel", 3005, "Windtalker", 3, "bought", "toast", (), 672.0, 1020.0, None, 0.92, "item:red:0:3005:bought:c1:t660"),
    ])

    gt = {
        "draft": {"blue_picks": blue, "red_picks": red},
        "hud_snapshots": [
            {"game_clock_s": 372.0, "blue_kills": 3, "red_kills": 6, "blue_gold": 16200, "red_gold": 18500, "blue_turrets": 0, "red_turrets": 1},
        ],
        "events": [
            {"event_type": "KILL", "side": "red", "game_clock_s": 372.0},
            {"event_type": "TURRET_DESTROYED", "side": "red", "game_clock_s": 391.0},
            {"event_type": "ULT_USED", "side": "red", "game_clock_s": 371.0},
            {"event_type": "ITEM_BOUGHT", "side": "red", "game_clock_s": 672.0, "label": "Windtalker"},
        ],
    }
    report = evaluate_match_against_gt(conn, "m_eval", gt, event_time_tolerance_s=4.0)
    conn.close()
    assert report.draft_pick_accuracy == 1.0
    assert report.hud_kills_exact_rate == 1.0
    assert report.hud_turrets_exact_rate == 1.0
    assert report.hud_gold_within_3pct_rate == 1.0
    assert report.hud_gold_mae == 100.0
    assert report.overall_f1 == 1.0
    assert report.event_metrics["KILL"].mean_time_err_s == 1.0


def test_draftpicks_bridge_fingerprint_join_ambiguity_and_isolated_export(tmp_path: Path) -> None:
    # Build synthetic DraftPicks mlbb.db with one side_known=1 game and one side_known=0 game.
    dp_path = tmp_path / "mlbb.db"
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
    blue = ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"]
    red = ["Irithel", "Khaleed", "Yve", "Alpha", "Edith"]
    # Store blue as team2 (blue_team_index=2) to verify side-swapping alignment!
    dp.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("m6_gf_g5_key", "M6 World Championship", "2024-12-15", "FNATIC ONIC PH", "Team Liquid ID", 1, 2,
         json.dumps(red), json.dumps(blue), json.dumps([]), json.dumps([])),
    )
    # Also test side_known=0 join via fp_unordered.
    b2 = ["Fanny", "Luo Yi", "Gatotkaca", "Harith", "Phoveus"]
    r2 = ["Suyou", "Aurora", "Chou", "Bruno", "Gloo"]
    dp.execute(
        "INSERT INTO game VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("mpl_unord_g1", "MPL ID S16", "2025-10-01", "ONIC", "AE", 0, None,
         json.dumps(r2), json.dumps(b2), json.dumps([]), json.dumps([])),
    )
    dp.commit()
    dp.row_factory = sqlite3.Row

    fps1 = draft_fingerprints(blue, red)
    m1 = find_draftpicks_game_key(dp, fp_picks=fps1.fp_picks, fp_unordered=fps1.fp_unordered)
    assert m1.game_key == "m6_gf_g5_key" and m1.match_method == "fp_picks"

    fps2 = draft_fingerprints(b2, r2)
    m2 = find_draftpicks_game_key(dp, fp_picks=fps2.fp_picks, fp_unordered=fps2.fp_unordered)
    assert m2.game_key == "mpl_unord_g1" and m2.match_method == "fp_unordered"
    dp.close()

    # Build source DraftVision DB and export into dp_path's isolated vod_* tables.
    src_conn = open_db(":memory:")
    draft = DraftResult(
        blue_team="Team Liquid ID", red_team="FNATIC ONIC PH",
        blue_picks=[DraftSlot("blue", i, f"B{i}", h, 0.95, 0.94, "exact") for i, h in enumerate(blue)],
        red_picks=[DraftSlot("red", i, f"R{i}", h, 0.95, 0.94, "exact") for i, h in enumerate(red)],
        blue_bans=[None] * 5, red_bans=[None] * 5,
        fp_picks=fps1.fp_picks, fp_full=fps1.fp_full, fp_unordered=fps1.fp_unordered,
    )
    save_draft_to_db(src_conn, "dv_m6_g5", draft, vod_time_s=300.0, profile_name="m6_world")
    save_events_to_db(src_conn, "dv_m6_g5", [
        VodEvent("FIRST_BLOOD", 90.0, 440.0, side="red", confidence=0.95, dedup_key="first_blood"),
    ])

    summary = export_to_draftpicks_db(src_conn, dp_path, "dv_m6_g5", tournament_hint="M6")
    assert summary.draftpicks_game_key == "m6_gf_g5_key"
    assert summary.rows_exported["vod_players"] == 10
    assert summary.rows_exported["vod_events"] == 11  # 10 DRAFT_PICK + 1 FIRST_BLOOD

    # Re-export replaces the match's rows: same content, same stored count, no duplicates.
    summary2 = export_to_draftpicks_db(src_conn, dp_path, "dv_m6_g5", tournament_hint="M6")
    assert summary2.rows_exported["vod_events"] == 11

    # A correction and a deletion in the source carry over on the next export (T-0130).
    src_conn.execute("UPDATE vod_events SET game_clock_s = 445.0 WHERE dedup_key = 'first_blood'")
    src_conn.execute("DELETE FROM vod_events WHERE event_type = 'DRAFT_PICK' AND side = 'blue' AND actor_hero = 'Hilda'")
    src_conn.commit()
    summary3 = export_to_draftpicks_db(src_conn, dp_path, "dv_m6_g5", tournament_hint="M6")
    assert summary3.rows_exported["vod_events"] == 10
    src_conn.close()

    verify = sqlite3.connect(str(dp_path))
    assert verify.execute("SELECT COUNT(*) FROM game").fetchone()[0] == 2
    assert verify.execute("SELECT draftpicks_game_key FROM vod_matches WHERE match_id='dv_m6_g5'").fetchone()[0] == "m6_gf_g5_key"
    assert verify.execute("SELECT COUNT(*) FROM vod_events WHERE match_id='dv_m6_g5'").fetchone()[0] == 10
    assert verify.execute("SELECT game_clock_s FROM vod_events WHERE match_id='dv_m6_g5' AND dedup_key='first_blood'").fetchone()[0] == 445.0
    hilda = verify.execute(
        "SELECT COUNT(*) FROM vod_events WHERE match_id='dv_m6_g5' AND event_type='DRAFT_PICK' AND side='blue' AND actor_hero='Hilda'"
    ).fetchone()[0]
    assert hilda == 0
    verify.close()


@pytest.mark.local
def test_live_readonly_fingerprint_join_against_real_draftpicks_mlbb_db() -> None:
    from tests._local import require_local_paths

    require_local_paths(LIVE_DRAFTPICKS_DB)
    conn = sqlite3.connect(f"file:{LIVE_DRAFTPICKS_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    blue = ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"]
    red = ["Irithel", "Khaleed", "Yve", "Alpha", "Edith"]
    fps = draft_fingerprints(blue, red)
    res = find_draftpicks_game_key(
        conn,
        fp_picks=fps.fp_picks,
        fp_unordered=fps.fp_unordered,
        tournament_hint="M6",
        team_hints=("Team Liquid ID", "FNATIC ONIC PH"),
    )
    conn.close()
    assert res.game_key is not None, f"Expected live M6 GF Game 5 match in real mlbb.db, got {res}"
    assert res.match_method in ("fp_full", "fp_picks", "fp_unordered")
