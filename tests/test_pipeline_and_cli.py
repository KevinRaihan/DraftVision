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


@pytest.mark.local
def test_analyze_match_single_pass_auto_profile_on_real_m6_clip(tmp_path, capsys):
    from tests._local import require_local_paths

    require_local_paths(
        M6_CLIP,
        REPO_ROOT / "data" / "catalog" / "catalog.json",
        REPO_ROOT / "data" / "assets" / "heroes",
        REPO_ROOT / "data" / "assets" / "spells",
        REPO_ROOT / "data" / "assets" / "items",
    )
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


@pytest.mark.local
def test_ocr_draft_and_postgame_attach_to_existing_match_without_source_url_conflict(tmp_path: Path, capsys) -> None:
    """Attaching ocr-draft or ocr-postgame screenshots to an existing VOD match_id keeps original source_url."""
    from draftvision.ocr.hud import ensure_match_row
    from tests._local import require_local_paths

    mpl_pg = REPO_ROOT / "outputs" / "phase3_cal" / "mpl_11735s.png"
    m6_draft = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_300s.png"
    require_local_paths(mpl_pg, m6_draft, REPO_ROOT / "data" / "catalog" / "catalog.json")

    db_path = tmp_path / "attach.db"
    conn = open_db(db_path)
    ensure_match_row(conn, "m_attach", source_url="https://example.com/match.mp4", profile_name="mpl_id_s16_gf")
    conn.commit()
    conn.close()

    rc = cli_main(
        [
            "ocr-postgame",
            "--image",
            str(mpl_pg),
            "--profile",
            str(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml"),
            "--catalog",
            str(REPO_ROOT / "data" / "catalog" / "catalog.json"),
            "--db",
            str(db_path),
            "--match-id",
            "m_attach",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    conn = open_db(db_path)
    row = conn.execute("SELECT source_url, winner_side FROM vod_matches WHERE match_id='m_attach'").fetchone()
    assert row["source_url"] == "https://example.com/match.mp4"
    assert row["winner_side"] == "red"
    assert conn.execute("SELECT COUNT(*) FROM vod_player_postgame WHERE match_id='m_attach'").fetchone()[0] == 10
    conn.close()


def test_aggregate_draft_sequence_dedups_same_side_postswap_move() -> None:
    """When a hero moves from slot 4 (early) to slot 0 (late) on the same side, keep slot 0 and clear slot 4."""
    from draftvision.ocr.draft import DraftResult, DraftSlot, aggregate_draft_sequence

    def _slot(side: str, idx: int, ign: str, hero: str | None, conf: float | None = 1.0) -> DraftSlot:
        return DraftSlot(
            side=side,
            slot=idx,
            ign=ign,
            hero=hero,
            ign_confidence=1.0,
            hero_confidence=conf if hero else None,
            hero_match_kind="exact" if hero else None,
        )

    early = DraftResult(
        blue_team="SOLA",
        red_team="VEXA",
        blue_picks=[
            _slot("blue", 0, "Vexlor", None),
            _slot("blue", 1, "Wexin", None),
            _slot("blue", 2, "solvik", None),
            _slot("blue", 3, "Kaelen", "Carmilla"),
            _slot("blue", 4, "Dorin", "Granger"),
        ],
        red_picks=[
            _slot("red", 0, "Orin", None),
            _slot("red", 1, "K1NGRUN", None),
            _slot("red", 2, "Bram Vex", None),
            _slot("red", 3, "Morven", "Alpha"),
            _slot("red", 4, "Talen", "Yve"),
        ],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )
    late = DraftResult(
        blue_team="SOLA",
        red_team="VEXA",
        blue_picks=[
            _slot("blue", 0, "Vexlor", "Granger"),
            _slot("blue", 1, "Wexin", None),
            _slot("blue", 2, "solvik", None),
            _slot("blue", 3, "Kaelen", None),
            _slot("blue", 4, "Dorin", None),
        ],
        red_picks=[
            _slot("red", 0, "Orin", "Irithel"),
            _slot("red", 1, "K1NGRUN", "Alpha"),
            _slot("red", 2, "Bram Vex", None),
            _slot("red", 3, "Morven", "Khaleed"),
            _slot("red", 4, "Talen", None),
        ],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )

    agg = aggregate_draft_sequence([(300.0, early), (305.0, late)])
    assert agg.blue_picks[0].hero == "Granger"
    assert agg.blue_picks[3].hero == "Carmilla"
    assert agg.blue_picks[4].hero is None
    assert agg.red_picks[1].hero == "Alpha"
    assert agg.red_picks[3].hero == "Khaleed"


@pytest.mark.local
def test_t0136_analyze_match_real_mpl_draft_results_and_m6_lineup_all_10_heroes(tmp_path: Path, capsys) -> None:
    """T-0136 + T-0133 end-to-end CLI proof on real MPL GF and M6 draft + lineup + gameplay + results clips."""
    import subprocess
    from tests._local import require_local_paths

    mpl_files = [
        REPO_ROOT / "outputs" / "phase3_cal" / "mpl_10040s.png",
        REPO_ROOT / "outputs" / "phase3_cal" / "mpl_10080s.png",
        REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10200.png",
        REPO_ROOT / "outputs" / "phase3_cal" / "mpl_11735s.png",
    ]
    m6_files = [
        REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_300s.png",
        REPO_ROOT / "outputs" / "phase3_cal" / "m6_305s.png",
        REPO_ROOT / "outputs" / "phase3_cal" / "m6_345s.png",
        REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_720s.png",
    ]
    require_local_paths(
        *mpl_files,
        *m6_files,
        REPO_ROOT / "data" / "catalog" / "catalog.json",
        REPO_ROOT / "data" / "assets" / "heroes",
    )

    def _build_clip(out_mp4: Path, segments: list[tuple[Path, int]]) -> None:
        ins: list[str] = []
        for p, dur in segments:
            ins.extend(["-loop", "1", "-t", str(dur), "-i", str(p)])
        n = len(segments)
        filt = (
            "".join(f"[{i}]scale=1920:1080,setsar=1,format=yuv420p[v{i}];" for i in range(n))
            + "".join(f"[v{i}]" for i in range(n))
            + f"concat=n={n}:v=1,fps=10"
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", filt, "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", str(out_mp4)],
            check=True,
        )

    # 1. MPL ID S16 GF Game 1: draft (10040s+10080s) + gameplay (10200s) + results (11735s) via --profile auto!
    mpl_mp4 = tmp_path / "mpl_gf_e2e.mp4"
    mpl_db = tmp_path / "mpl_gf_e2e.db"
    _build_clip(mpl_mp4, [(mpl_files[0], 4), (mpl_files[1], 4), (mpl_files[2], 6), (mpl_files[3], 4)])
    rc_mpl = cli_main([
        "analyze-match", "--vod", str(mpl_mp4), "--profile", "auto",
        "--profiles-dir", str(REPO_ROOT / "profiles"),
        "--catalog", str(REPO_ROOT / "data" / "catalog" / "catalog.json"),
        "--heroes-dir", str(REPO_ROOT / "data" / "assets" / "heroes"),
        "--spells-dir", str(REPO_ROOT / "data" / "assets" / "spells"),
        "--items-dir", str(REPO_ROOT / "data" / "assets" / "items"),
        "--fps", "1", "--db", str(mpl_db), "--match-id", "mpl_e2e",
    ])
    mpl_out = json.loads(capsys.readouterr().out)
    assert rc_mpl == 0
    assert mpl_out["profile"] == "mpl_id_s16_gf"
    assert mpl_out["draft_frames_parsed"] >= 2
    assert mpl_out["postgame_frames_parsed"] == 1
    assert mpl_out["hud_slot_map_resolved"] == 10

    conn = open_db(mpl_db)
    m_row = conn.execute("SELECT blue_team, red_team, winner_side, fp_unordered FROM vod_matches WHERE match_id='mpl_e2e'").fetchone()
    assert (m_row["blue_team"], m_row["red_team"], m_row["winner_side"]) == ("ONIC", "AE", "red")
    assert m_row["fp_unordered"] is not None
    assert conn.execute("SELECT COUNT(*) FROM vod_player_postgame WHERE match_id='mpl_e2e'").fetchone()[0] == 10
    mpl_players = {
        (r["side"], int(r["slot"])): (r["ign"], r["hero"])
        for r in conn.execute("SELECT side, slot, ign, hero FROM vod_players WHERE match_id='mpl_e2e'")
    }
    assert {k: v[1] for k, v in mpl_players.items()} == {
        ("blue", 0): "Pharsa",
        ("blue", 1): "Uranus",
        ("blue", 2): "Lancelot",
        ("blue", 3): "Harith",
        ("blue", 4): "Grock",
        ("red", 0): "Khaleed",
        ("red", 1): "Yu Zhong",
        ("red", 2): "Granger",
        ("red", 3): "Kimmy",
        ("red", 4): "Hayabusa",
    }
    conn.close()

    # 2. M6 World GF Game 5: draft (300s + 305s) + post-swap line-up (345s) + live HUD (720s) -> ALL 10 EXACT FINAL HEROES!
    m6_mp4 = tmp_path / "m6_e2e.mp4"
    m6_db = tmp_path / "m6_e2e.db"
    _build_clip(m6_mp4, [(m6_files[0], 4), (m6_files[1], 4), (m6_files[2], 4), (m6_files[3], 6)])
    rc_m6 = cli_main([
        "analyze-match", "--vod", str(m6_mp4), "--profile", str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        "--catalog", str(REPO_ROOT / "data" / "catalog" / "catalog.json"),
        "--heroes-dir", str(REPO_ROOT / "data" / "assets" / "heroes"),
        "--spells-dir", str(REPO_ROOT / "data" / "assets" / "spells"),
        "--items-dir", str(REPO_ROOT / "data" / "assets" / "items"),
        "--fps", "1", "--db", str(m6_db), "--match-id", "m6_e2e",
    ])
    m6_out = json.loads(capsys.readouterr().out)
    assert rc_m6 == 0
    assert m6_out["hud_slot_map_resolved"] == 10

    conn = open_db(m6_db)
    m6_players = {
        r["ign"]: (r["side"], r["slot"], r["hud_slot"], r["hero"])
        for r in conn.execute("SELECT side, slot, hud_slot, ign, hero FROM vod_players WHERE match_id='m6_e2e'")
    }
    assert m6_players == {
        "AeronnShikii": ("blue", 0, 0, "Granger"),
        "Widy": ("blue", 1, 1, "Carmilla"),
        "yehezkiel": ("blue", 2, 2, "Zhuxin"),
        "Faviannn": ("blue", 3, 3, "Hayabusa"),
        "Aran": ("blue", 4, 4, "Hilda"),
        "Kirk": ("red", 0, 4, "Edith"),
        "K1NGKONG": ("red", 1, 3, "Alpha"),
        "Super Frince": ("red", 2, 2, "Yve"),
        "Brusko": ("red", 3, 1, "Khaleed"),
        "Kelra": ("red", 4, 0, "Irithel"),
    }
    assert conn.execute("SELECT fp_picks FROM vod_matches WHERE match_id='m6_e2e'").fetchone()[0] is not None
    conn.close()


def test_t0169_auto_pre_profile_buffer_keeps_all_draft_frames_without_thinning(tmp_path: Path, monkeypatch) -> None:
    """T-0169: --profile auto retains full pre-profile draft sequence without 16-frame thinning so late swaps are read."""
    import numpy as np
    from draftvision import pipeline
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.profiles import load_profile
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": [{"name": "Baxia"}, {"name": "Kimmy"}], "items": []}))

    # 50 pre-profile frames (t=0..98s, 2s apart): draft sits at t=10..96s with post-swap at t=90..96s,
    # followed by 4 live gameplay frames (t=100..106s) where --profile auto finally detects the layout.
    # Encode timestamp in top-left pixel so parse_draft_frame knows which frame it received after JPEG round-trip.
    frames = []
    for i in range(54):
        t = float(i * 2)
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:40, :40] = (min(255, int(t) * 2), 100, 50)
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(
        pipeline,
        "detect_profile_from_frame",
        lambda img, *a, **kw: (prof, []) if int(img[10, 10, 0]) >= 198 else (None, []),
    )
    monkeypatch.setattr(
        pipeline,
        "observe_frame",
        lambda img, *a, frame_idx, vod_time_s, **kw: SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=(vod_time_s - 90.0) if vod_time_s >= 100.0 else None,
            clock_confidence=0.95 if vod_time_s >= 100.0 else 0.0,
            has_minimap=vod_time_s >= 100.0,
            has_draft_ui=10.0 <= vod_time_s <= 96.0,
        ),
    )

    def _fake_parse_draft(img, *_a, **_kw) -> DraftResult:
        t_approx = int(img[10, 10, 0]) // 2
        hero0 = "Kimmy" if t_approx >= 90 else "Baxia"
        b_picks = [DraftSlot("blue", 0, "QAZX", hero0, 0.99, 1.0, "exact")] + [
            DraftSlot("blue", i, None, None, None, None, None) for i in range(1, 5)
        ]
        r_picks = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
        return DraftResult("NOVA", "ZARA", b_picks, r_picks, [None] * 5, [None] * 5, None, None, None, 0.99, 0.99)

    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_parse_draft)

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    db = tmp_path / "auto_full_draft.db"
    summary = pipeline.analyze_match(
        vod="synthetic.mp4",
        profile_path="auto",
        profiles_dir=REPO_ROOT / "profiles",
        db_path=db,
        match_id="m169",
        fps=0.5,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    assert summary.profile == "mpl_id_s16_gf"
    # 86s draft at 4.5s cadence -> ~15-19 frames (old 16-frame thinned buffer gave <= 7 and missed t=90..96).
    assert summary.draft_frames_parsed >= 14
    conn = open_db(db)
    row = conn.execute(
        "SELECT draft_hero FROM vod_players WHERE match_id='m169' AND side='blue' AND slot=0"
    ).fetchone()
    conn.close()
    assert row is not None and row[0] == "Kimmy"


def test_t0177_tail_draft_index_selection_focuses_portrait_matching_on_settled_end():
    from draftvision.pipeline import _select_tail_draft_indices

    assert _select_tail_draft_indices(0) == []
    assert _select_tail_draft_indices(4, max_frames=6) == [0, 1, 2, 3]
    sel = _select_tail_draft_indices(30, max_frames=6)
    assert len(sel) == 6
    assert sel[-5:] == [25, 26, 27, 28, 29]
    assert 0 <= sel[0] < 25


def test_t0177_post_gameplay_false_draft_frames_never_overwrite_pregame_draft(tmp_path: Path, monkeypatch) -> None:
    """T-0177: false DRAFT detections after gameplay begins must never overwrite real pre-game draft picks/bans."""
    import numpy as np
    from draftvision import pipeline
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": [{"name": "Alpha"}, {"name": "Beta"}, {"name": "Gamma"}], "items": []}))

    # t=0..10: real DRAFT; t=20..40: live IN_GAME (>=3 valid frames); t=60..70: false post-game DRAFT.
    frames = []
    for i, t in enumerate((0.0, 5.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 60.0, 65.0, 70.0)):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[0, 0, 0] = int(t)
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(
        pipeline,
        "observe_frame",
        lambda img, *a, frame_idx, vod_time_s, **kw: SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=(vod_time_s - 10.0) if 20.0 <= vod_time_s <= 40.0 else None,
            clock_confidence=0.95 if 20.0 <= vod_time_s <= 40.0 else 0.0,
            has_minimap=20.0 <= vod_time_s <= 40.0,
            has_draft_ui=(vod_time_s <= 10.0 or vod_time_s >= 60.0),
        ),
    )

    def _fake_parse_draft(img, *_a, **_kw) -> DraftResult:
        t = int(img[0, 0, 0])
        hero = "Alpha" if t <= 10 else "Gamma"
        ban = "Beta" if t <= 10 else "Gamma"
        b_picks = [DraftSlot("blue", 0, "ZARO", hero, 0.99, 0.95, "exact")] + [
            DraftSlot("blue", i, None, None, None, None, None) for i in range(1, 5)
        ]
        r_picks = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
        return DraftResult(
            blue_team="SOL",
            red_team="LUN",
            blue_picks=b_picks,
            red_picks=r_picks,
            blue_bans=[ban, None, None, None, None],
            red_bans=[None] * 5,
            fp_picks=None,
            fp_full=None,
            blue_ban_confidences=[0.95, None, None, None, None],
            red_ban_confidences=[None] * 5,
            blue_team_confidence=0.99,
            red_team_confidence=0.99,
        )

    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_parse_draft)
    monkeypatch.setattr(pipeline, "_hud_reading_fits_layout", lambda *a, **kw: True)

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    db = tmp_path / "postgame_draft_guard.db"
    summary = pipeline.analyze_match(
        vod="synthetic.mp4",
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db,
        match_id="m177_pg_draft",
        fps=0.25,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    conn = open_db(db)
    picks = [r[0] for r in conn.execute("SELECT actor_hero FROM vod_events WHERE event_type='DRAFT_PICK'")]
    bans = [r[0] for r in conn.execute("SELECT actor_hero FROM vod_events WHERE event_type='DRAFT_BAN'")]
    conn.close()
    assert picks == ["Alpha"]
    assert bans == ["Beta"]


def test_t0177_sparse_draft_end_gap_probe_recovers_last_pick_between_frames(tmp_path: Path, monkeypatch) -> None:
    """T-0177: at sparse fps (<0.5), probing the gap after the last DRAFT frame catches a final pick
    that locked in between sparse frames without changing dense-fps behavior."""
    import cv2
    import numpy as np
    from draftvision import pipeline
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    cat = tmp_path / "catalog.json"
    heroes = [f"Hero{i}" for i in range(10)]
    cat.write_text(json.dumps({"heroes": [{"name": h} for h in heroes], "items": []}))
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()
    # One dummy hero PNG so portrait_matcher is instantiated.
    cv2.imwrite(str(heroes_dir / "hero0.png"), np.full((64, 64, 3), 80, dtype=np.uint8))

    # Create a real tiny video file so Path(vod).is_file() is True; stub cv2.VideoCapture to serve a frame at t=12.5s.
    fake_vod = tmp_path / "sparse_draft.mp4"
    fake_vod.write_bytes(b"fake")

    frames = []
    for i, t in enumerate((0.0, 10.0, 20.0, 30.0, 40.0)):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[0, 0, 0] = int(t)
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))

    class _FakeCap:
        def __init__(self, _p):
            self._pos = 0.0

        def isOpened(self):
            return True

        def set(self, _prop, val):
            self._pos = float(val) / 1000.0

        def read(self):
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            img[0, 0, 0] = int(round(self._pos))
            return True, img

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    monkeypatch.setattr("draftvision.scene.detect_draft_banner_heuristic", lambda img, _p: int(img[0, 0, 0]) <= 15)
    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "_hud_reading_fits_layout", lambda *a, **kw: True)
    monkeypatch.setattr(pipeline, "fill_draft_portraits", lambda _im, _p, _r, dr, _m: dr)
    monkeypatch.setattr(
        pipeline,
        "observe_frame",
        lambda img, *a, frame_idx, vod_time_s, **kw: SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=(vod_time_s - 10.0) if vod_time_s >= 20.0 else None,
            clock_confidence=0.95 if vod_time_s >= 20.0 else 0.0,
            has_minimap=vod_time_s >= 20.0,
            has_draft_ui=vod_time_s <= 10.0,
        ),
    )

    def _fake_parse_draft(img, *_a, **_kw) -> DraftResult:
        t = int(img[0, 0, 0])
        bp = [DraftSlot("blue", i, f"B{i}", f"Hero{i}", 0.99, 0.95, "exact") for i in range(5)]
        # Red slot 4 ('Hero9') only appears in the gap at t=12..15s (missed by 0.1 fps t=0,10,20)!
        rp = [
            DraftSlot("red", i, f"R{i}", f"Hero{5 + i}" if (i < 4 or t >= 12) else None, 0.99, 0.95 if (i < 4 or t >= 12) else None, "exact" if (i < 4 or t >= 12) else None)
            for i in range(5)
        ]
        return DraftResult("SOL", "LUN", bp, rp, [None] * 5, [None] * 5, None, None, blue_team_confidence=0.99, red_team_confidence=0.99)

    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_parse_draft)

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    db = tmp_path / "gap_probe.db"
    summary = pipeline.analyze_match(
        vod=str(fake_vod),
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db,
        match_id="m177_gap",
        fps=0.1,
        catalog_path=cat,
        heroes_dir=heroes_dir,
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    conn = open_db(db)
    picks = sorted(r[0] for r in conn.execute("SELECT actor_hero FROM vod_events WHERE event_type='DRAFT_PICK'"))
    conn.close()
    assert picks == sorted(heroes)


def test_t0252_reconcile_final_kills_from_postgame_updates_hud_and_events():
    """T-0252: verified results-screen kills (matching opponent deaths) update final HUD kills and
    emit uncertain-window KILL events without inventing clock timestamps; inconsistent/huge deltas stay untouched."""
    from draftvision.events import reconcile_final_kills_from_postgame

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m252', 'mpl_id_s16_gf')")
    for t_s, bk, rk in [(10.0, 0, 0), (20.0, 2, 1), (30.0, 4, 2)]:
        conn.execute(
            """
            INSERT INTO vod_hud_frames (
                match_id, frame_idx, vod_time_s, scene, is_valid, game_index,
                game_clock_s, clock_confidence, blue_kills, red_kills, kills_confidence
            ) VALUES ('m252', ?, ?, 'IN_GAME', 1, 0, ?, 0.95, ?, ?, 0.95)
            """,
            (int(t_s * 1000), t_s, t_s, bk, rk),
        )
    # Post-game: blue has 6 kills (2 more than final HUD 4), red has 6 deaths -> verified!
    # Red has 3 kills (1 more than final HUD 2), blue has 3 deaths -> verified!
    b_k = [2, 1, 1, 1, 1]
    b_d = [1, 1, 1, 0, 0]
    r_k = [1, 1, 1, 0, 0]
    r_d = [2, 1, 1, 1, 1]
    for sl in range(5):
        conn.execute(
            "INSERT INTO vod_player_postgame (match_id, side, slot, kills, deaths, assists, confidence) "
            "VALUES ('m252', 'blue', ?, ?, ?, 2, 0.96)",
            (sl, b_k[sl], b_d[sl]),
        )
        conn.execute(
            "INSERT INTO vod_player_postgame (match_id, side, slot, kills, deaths, assists, confidence) "
            "VALUES ('m252', 'red', ?, ?, ?, 1, 0.94)",
            (sl, r_k[sl], r_d[sl]),
        )
    conn.commit()

    added = reconcile_final_kills_from_postgame(conn, "m252")
    assert len(added) == 3  # +2 blue, +1 red
    assert all(ev.game_clock_s is None and (ev.payload or {}).get("uncertain_window") is True for ev in added)

    last_hud = conn.execute(
        "SELECT blue_kills, red_kills FROM vod_hud_frames WHERE match_id='m252' ORDER BY frame_idx DESC LIMIT 1"
    ).fetchone()
    assert tuple(last_hud) == (6, 3)

    # Opposite case: if postgame kills contradict opponent deaths (OCR misread), do nothing.
    conn.execute("UPDATE vod_player_postgame SET kills = 10 WHERE match_id='m252' AND side='blue' AND slot=0")
    conn.commit()
    assert reconcile_final_kills_from_postgame(conn, "m252") == []
    conn.close()


@pytest.mark.parametrize("wrong_from", [None, 84.0])
def test_t0252_sparse_end_of_game_tail_probe_captures_final_turret_and_kills(tmp_path: Path, monkeypatch, wrong_from):
    """T-0252: at 0.1 fps, a final turret and kill occurring in the last seconds before POST_GAME
    are captured by the dense 0.5 s tail probe and confirmed into final HUD counts and KILL events.

    T-0322: a clock that goes back there is a misread or a replay, and is not stored.
    """
    import cv2
    import numpy as np
    from draftvision import pipeline
    from draftvision.ocr.hud import HUDFrameReading
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    fake_vod = tmp_path / "sparse_end.mp4"
    fake_vod.write_bytes(b"fake")

    # Sparse 0.1 fps frames: live play t=0..80s (kills 0->4, turrets 0->5), then POST_GAME at t=90s.
    # The final push at t=82..85s adds +1 kill (4->5) and +1 turret (5->6) before nexus falls at t=86s!
    sparse_ts = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
    frames = [Frame(index=i, vod_time_s=t, image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8)) for i, t in enumerate(sparse_ts)]

    class _FakeCap:
        def __init__(self, _path):
            self._pos_ms = 0.0

        def isOpened(self):
            return True

        def set(self, _prop, val):
            self._pos_ms = float(val)

        def get(self, _prop):
            return self._pos_ms

        def read(self):
            return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

        def release(self):
            pass

    def _fake_observe(_img, *_a, frame_idx, vod_time_s, **_kw):
        is_pg = vod_time_s >= 86.0
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=None if is_pg else (vod_time_s + (10.0 if wrong_from is None or vod_time_s < wrong_from else 0.0)),
            clock_confidence=0.0 if is_pg else 0.95,
            has_minimap=not is_pg,
            has_postgame_ui=is_pg,
        )

    def _fake_read_hud(self, _img, dec):
        if not dec.is_valid:
            return HUDFrameReading(
                frame_idx=dec.frame_idx,
                vod_time_s=dec.vod_time_s,
                scene=dec.scene,
                is_valid=False,
                game_index=dec.game_index,
                game_clock_s=None,
                clock_confidence=None,
            )
        t = dec.vod_time_s
        bk = 0 if t < 35.0 else (4 if t < 82.0 else 5)
        bt = 0 if t < 35.0 else (2 if t < 55.0 else (4 if t < 82.0 else 5))
        return HUDFrameReading(
            frame_idx=dec.frame_idx,
            vod_time_s=dec.vod_time_s,
            scene=dec.scene,
            is_valid=True,
            game_index=dec.game_index,
            game_clock_s=dec.game_clock_s,
            clock_confidence=0.95,
            blue_kills=bk,
            red_kills=0,
            kills_confidence=0.95,
            blue_gold=10000 + int(t * 100),
            red_gold=9000 + int(t * 80),
            gold_confidence=0.95,
            blue_turrets=bt,
            red_turrets=0,
            turrets_confidence=0.95,
            blue_lords=0,
            red_lords=0,
            lords_confidence=0.95,
            blue_turtles=0,
            red_turtles=0,
            turtles_confidence=0.95,
        )

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _fake_observe)
    monkeypatch.setattr("draftvision.ocr.hud.HUDReader.read_frame", _fake_read_hud)

    db = tmp_path / "tail_probe.db"
    summary = pipeline.analyze_match(
        vod=str(fake_vod),
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db,
        match_id="m252_tail",
        fps=0.1,
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=False,
        enable_postgame=False,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    conn = open_db(db)
    last_hud = conn.execute(
        "SELECT blue_kills, blue_turrets FROM vod_hud_frames WHERE match_id='m252_tail' AND is_valid=1 ORDER BY frame_idx DESC LIMIT 1"
    ).fetchone()
    b_kill_evs = conn.execute(
        "SELECT COUNT(*) FROM vod_events WHERE match_id='m252_tail' AND event_type='KILL' AND side='blue'"
    ).fetchone()[0]
    clocks = [r[0] for r in conn.execute("SELECT game_clock_s FROM vod_hud_frames WHERE is_valid=1 ORDER BY vod_time_s")]
    conn.close()
    assert tuple(last_hud) == (5, 5)
    assert b_kill_evs == 5
    assert clocks == sorted(clocks) and clocks[-1] == (95.5 if wrong_from is None else 93.5)


def test_t0254_blank_draft_frames_do_not_evict_populated_tail_draft_frame(tmp_path: Path, monkeypatch):
    """T-0177 / T-0254: empty/transition draft frames must not evict a populated draft frame from tail_draft_frames."""
    import numpy as np
    from draftvision import pipeline
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    fake_vod = tmp_path / "draft_tail_keep.mp4"
    fake_vod.write_bytes(b"fake")

    # Frame 0 (t=0s) is a real populated draft screen tagged with pixel [0,0,0] = 42.
    # Frames 1..7 (t=10..70s) are blank transition frames tagged with 0 (more than tail_draft_max_frames=6).
    # Frame 8 (t=80s) enters IN_GAME, flushing tail_draft_frames into fill_draft_portraits.
    frames = []
    for i in range(9):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        if i == 0:
            img[0, 0, 0] = 42
        frames.append(Frame(index=i, vod_time_s=float(i * 10), image_bgr=img))

    def _fake_observe(_img, *_a, frame_idx, vod_time_s, **_kw):
        is_draft = frame_idx < 8
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=None if is_draft else 15.0,
            clock_confidence=0.0 if is_draft else 0.95,
            has_draft_ui=is_draft,
            has_minimap=not is_draft,
        )

    def _fake_parse_draft(img_bgr, *_a, **_kw):
        if int(img_bgr[0, 0, 0]) == 42:
            b = [DraftSlot("blue", i, f"Zel{i}", None, 0.95, None, None) for i in range(5)]
            r = [DraftSlot("red", i, f"Kor{i}", None, 0.95, None, None) for i in range(5)]
            return DraftResult("SOL", "LUN", b, r, [None] * 5, [None] * 5, None, None, None, 0.95, 0.95)
        b = [DraftSlot("blue", i, None, None, None, None, None) for i in range(5)]
        r = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
        return DraftResult(None, None, b, r, [None] * 5, [None] * 5, None, None, None, None, None)

    flushed_tags: list[int] = []

    def _fake_fill_portraits(img_bgr, _prof, _res, draft_res, _matcher):
        flushed_tags.append(int(img_bgr[0, 0, 0]))
        return draft_res

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    class _StubMatcher:
        pass

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _fake_observe)
    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_parse_draft)
    monkeypatch.setattr(pipeline, "fill_draft_portraits", _fake_fill_portraits)
    monkeypatch.setattr(pipeline, "PortraitTemplateMatcher", lambda *_a, **_kw: _StubMatcher())

    db = tmp_path / "draft_tail_keep.db"
    fake_catalog = tmp_path / "catalog.json"
    fake_catalog.write_text('{"heroes": [{"name": "Starblade"}, {"name": "Ironveil"}]}', encoding="utf-8")
    fake_heroes_dir = tmp_path / "heroes"
    fake_heroes_dir.mkdir()
    summary = pipeline.analyze_match(
        vod=str(fake_vod),
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db,
        match_id="m254_draft_tail",
        fps=0.1,
        catalog_path=fake_catalog,
        heroes_dir=fake_heroes_dir,
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    assert flushed_tags == [42]


def test_t0273_code_provenance_detects_clean_dirty_and_non_git(tmp_path: Path) -> None:
    """T-0273: get_code_provenance reports clean (sha, 0), dirty (sha, 1), and (None, None) outside git."""
    import subprocess
    from draftvision.schema import get_code_provenance

    non_git = tmp_path / "no_git"
    non_git.mkdir()
    assert get_code_provenance(non_git) == (None, None)

    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    tracked = repo / "sample.txt"
    tracked.write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "sample.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    expected_sha = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert get_code_provenance(repo) == (expected_sha, 0)

    tracked.write_text("v2\n", encoding="utf-8")
    assert get_code_provenance(repo) == (expected_sha, 1)


def test_t0273_analyze_match_stores_provenance_and_exports_to_vod_db(tmp_path: Path, monkeypatch) -> None:
    """T-0273: analyze_match records git_commit, git_dirty, and profile_name on vod_matches and exports them to vod.db."""
    import numpy as np
    from draftvision import pipeline
    from draftvision.bridge import export_to_vod_db
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    fake_vod = tmp_path / "fake.mp4"
    fake_vod.write_bytes(b"")
    frames = [
        Frame(index=0, vod_time_s=0.0, image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8)),
        Frame(index=1, vod_time_s=10.0, image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8)),
    ]

    def _fake_observe(_img, *_a, frame_idx, vod_time_s, **_kw):
        is_draft = frame_idx == 0
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=None if is_draft else 15.0,
            clock_confidence=0.0 if is_draft else 0.95,
            has_draft_ui=is_draft,
            has_minimap=not is_draft,
        )

    def _fake_parse_draft(*_a, **_kw):
        b = [DraftSlot("blue", i, f"Zel{i}", None, 0.95, None, None) for i in range(5)]
        r = [DraftSlot("red", i, f"Kor{i}", None, 0.95, None, None) for i in range(5)]
        return DraftResult(
            blue_team="SOL",
            red_team="LUN",
            blue_picks=b,
            red_picks=r,
            blue_bans=[None] * 5,
            red_bans=[None] * 5,
            fp_picks=None,
            fp_full=None,
            fp_unordered=None,
            blue_team_confidence=0.95,
            red_team_confidence=0.95,
        )

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    monkeypatch.setattr(pipeline, "get_code_provenance", lambda *_a, **_kw: ("abc1234", 0))
    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _fake_observe)
    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_parse_draft)

    match_db = tmp_path / "match_prov.db"
    fake_catalog = tmp_path / "catalog.json"
    fake_catalog.write_text('{"heroes": [{"name": "Starblade"}]}', encoding="utf-8")
    summary = pipeline.analyze_match(
        vod=str(fake_vod),
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=match_db,
        match_id="m273_prov",
        fps=0.1,
        catalog_path=fake_catalog,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    assert summary.git_commit == "abc1234"
    assert summary.git_dirty == 0

    conn = open_db(match_db)
    row = conn.execute(
        "SELECT profile_name, git_commit, git_dirty FROM vod_matches WHERE match_id = ?",
        ("m273_prov",),
    ).fetchone()
    conn.close()
    assert row is not None
    assert (row["profile_name"], row["git_commit"], row["git_dirty"]) == ("m6_world", "abc1234", 0)

    vod_db = tmp_path / "vod.db"
    exp = export_to_vod_db(match_db, vod_db)
    assert exp.refusal is None
    assert exp.matches_exported == 1
    vconn = open_db(vod_db)
    vrow = vconn.execute(
        "SELECT profile_name, git_commit, git_dirty FROM vod_matches WHERE match_id = ?",
        ("m273_prov",),
    ).fetchone()
    vconn.close()
    assert vrow is not None
    assert (vrow["profile_name"], vrow["git_commit"], vrow["git_dirty"]) == ("m6_world", "abc1234", 0)






