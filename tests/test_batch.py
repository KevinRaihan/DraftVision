"""T-0154: fake-runner tests for resumable, disk-safe `draftvision batch` processing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from draftvision.batch import load_match_list, run_batch
from draftvision.cli import main as cli_main
from draftvision.pipeline import MatchAnalysisSummary
from draftvision.schema import open_db


def _write_fake_match_db(db_path: Path, match_id: str, *, n_players: int = 10) -> None:
    conn = open_db(db_path)
    conn.execute(
        "INSERT INTO vod_matches (match_id, profile_name, blue_team, red_team, winner_side) VALUES (?, 'test_prof', 'SOL', 'LUN', 'blue')",
        (match_id,),
    )
    for i in range(n_players):
        side = "blue" if i < 5 else "red"
        slot = i % 5
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, hero, hero_confidence) VALUES (?, ?, ?, ?, 0.95, ?, 0.95)",
            (match_id, side, slot, f"P{i}", f"Hero{i}"),
        )
    conn.commit()
    conn.close()


def _ok_summary(match_id: str, *, error: str | None = None, incomplete: bool = False) -> MatchAnalysisSummary:
    return MatchAnalysisSummary(
        match_id=match_id,
        profile="test_prof",
        frames_decoded=10,
        valid_gameplay_frames=8,
        draft_frames_parsed=2,
        postgame_frames_parsed=1,
        hud_slot_map_resolved=10,
        core_events=0,
        spell_events=0,
        item_purchases=0,
        minimap_tracks=0,
        minimap_visible_tracks=0,
        turret_events=0,
        draftpicks_game_key=None,
        qa_out=None,
        elapsed_s=0.1,
        incomplete=incomplete,
        error=error,
    )


def test_t0154_batch_resume_skips_finished_and_redoes_partial_tmp(tmp_path: Path) -> None:
    """Killing mid-game leaves only a .tmp DB; resuming skips finished games and redoes the partial one."""
    list_file = tmp_path / "matches.csv"
    list_file.write_text(
        "match_id,source,profile,title\n"
        "sol_lun_g1,/tmp/fake1.mp4,auto,SOL vs LUN Game 1\n"
        "sol_lun_g2,/tmp/fake2.mp4,auto,SOL vs LUN Game 2\n"
        "sol_lun_g3,/tmp/fake3.mp4,auto,SOL vs LUN Game 3\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    calls: List[str] = []

    def _runner_interrupt(vod, *, db_path, match_id, **_kw):
        calls.append(match_id)
        if match_id == "sol_lun_g1":
            _write_fake_match_db(Path(db_path), match_id)
            return _ok_summary(match_id)
        # Simulate abrupt crash mid-write on game 2 leaving a half-written .tmp file.
        Path(db_path).write_bytes(b"partial-uncommitted-db")
        raise KeyboardInterrupt("simulated kill mid-game")

    try:
        run_batch(list_file, out_dir, runner_fn=_runner_interrupt)
    except KeyboardInterrupt:
        pass

    assert calls == ["sol_lun_g1", "sol_lun_g2"]
    assert (out_dir / "dbs" / "sol_lun_g1.db").exists()
    assert not (out_dir / "dbs" / "sol_lun_g2.db").exists()
    assert (out_dir / "dbs" / ".sol_lun_g2.db.tmp").exists()

    # Resume: game 1 must be skipped, partial .tmp cleaned, games 2 and 3 completed.
    resumed_calls: List[str] = []

    def _runner_ok(vod, *, db_path, match_id, **_kw):
        resumed_calls.append(match_id)
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(list_file, out_dir, runner_fn=_runner_ok)
    assert resumed_calls == ["sol_lun_g2", "sol_lun_g3"]
    assert summary.total == 3
    assert summary.ok == 3
    assert summary.skipped_existing == 1
    assert summary.failed == 0
    assert summary.incomplete == 0
    assert summary.rows_per_table["vod_matches"] == 3
    assert summary.rows_per_table["vod_players"] == 30
    assert not (out_dir / "dbs" / ".sol_lun_g2.db.tmp").exists()
    assert json.loads((out_dir / "summary.json").read_text())["ok"] == 3


def test_t0154_batch_failure_and_incomplete_are_logged_and_never_stop_queue(tmp_path: Path) -> None:
    """Failed and incomplete (T-0213) games are recorded with reasons, leave no final DB, and never halt the queue."""
    list_file = tmp_path / "matches.jsonl"
    list_file.write_text(
        "\n".join(
            [
                json.dumps({"match_id": "g_err", "source": "/tmp/a.mp4", "profile": "auto", "title": "Game A"}),
                json.dumps({"match_id": "g_inc", "source": "/tmp/b.mp4", "profile": "auto", "title": "Game B"}),
                json.dumps({"match_id": "g_ok", "source": "/tmp/c.mp4", "profile": "auto", "title": "Game C"}),
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    def _runner(vod, *, db_path, match_id, **_kw):
        if match_id == "g_err":
            raise RuntimeError("corrupt video stream")
        if match_id == "g_inc":
            return _ok_summary(match_id, error="Apple Vision returned 0 reads", incomplete=True)
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(list_file, out_dir, runner_fn=_runner)
    assert summary.total == 3
    assert summary.ok == 1
    assert summary.failed == 1
    assert summary.incomplete == 1
    assert summary.pending == 0
    assert not (out_dir / "dbs" / "g_err.db").exists()
    assert not (out_dir / "dbs" / "g_inc.db").exists()
    assert (out_dir / "dbs" / "g_ok.db").exists()
    by_id: Dict[str, Dict] = {f["match_id"]: f for f in summary.failed_games}
    assert by_id["g_err"]["status"] == "failed" and "corrupt video stream" in (by_id["g_err"]["error"] or "")
    assert by_id["g_inc"]["status"] == "incomplete" and "Apple Vision" in (by_id["g_inc"]["error"] or "")


def test_t0154_batch_disk_cleanup_and_max_two_videos_and_local_preserved(tmp_path: Path) -> None:
    """Remote downloads are deleted after each game (even on failure) unless --keep-videos; local files untouched."""
    local_vid = tmp_path / "local_match.mp4"
    local_vid.write_bytes(b"local-data")

    list_file = tmp_path / "matches.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "rem_1,https://example.invalid/watch?v=1,auto\n"
        "rem_2_fail,https://example.invalid/watch?v=2,auto\n"
        f"loc_3,{local_vid},auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    max_seen_on_disk = 0

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        nonlocal max_seen_on_disk
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"video-bytes")
        cur = len([x for x in ddir.iterdir() if x.is_file()])
        max_seen_on_disk = max(max_seen_on_disk, cur)
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        assert Path(vod).exists()
        if match_id == "rem_2_fail":
            return _ok_summary(match_id, error="layout mismatch")
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        keep_videos=False,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 2 and summary.failed == 1
    assert max_seen_on_disk == 1
    assert list((out_dir / "downloads").iterdir()) == []
    assert local_vid.exists()  # Local video outside downloads/ must never be deleted!

    # Opposite case: --keep-videos retains downloaded files but still enforces max_videos_on_disk=2.
    list_3 = tmp_path / "matches3.csv"
    list_3.write_text(
        "match_id,source,profile\n"
        "r1,https://example.invalid/1,auto\n"
        "r2,https://example.invalid/2,auto\n"
        "r3,https://example.invalid/3,auto\n",
        encoding="utf-8",
    )
    out_keep = tmp_path / "out_keep"
    run_batch(
        list_3,
        out_keep,
        keep_videos=True,
        max_videos_on_disk=2,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    kept = sorted(p.name for p in (out_keep / "downloads").iterdir() if p.is_file())
    assert len(kept) <= 2


def test_t0154_batch_stops_cleanly_below_free_space_floor_and_resumes(tmp_path: Path, monkeypatch, capsys) -> None:
    """Batch stops cleanly (exit code 2, resumable) before downloading when free space < 15 GB."""
    list_file = tmp_path / "matches.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "g1,https://example.invalid/1,auto\n"
        "g2,https://example.invalid/2,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    free_seq = iter([20 * (1024**3), 12 * (1024**3), 12 * (1024**3)])
    downloaded: List[str] = []

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        downloaded.append(mid)
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"v")
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    s1 = run_batch(
        list_file,
        out_dir,
        min_free_gb=15.0,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: next(free_seq, 12 * (1024**3)),
    )
    assert s1.stopped_low_disk is True
    assert s1.ok == 1
    assert s1.pending == 1
    assert s1.failed == 0
    assert downloaded == ["g1"]  # g2 was never downloaded once disk dropped below 15 GB!

    # CLI exit code is 2 on low-disk stop.
    monkeypatch.setattr(
        "draftvision.cli.run_batch",
        lambda *a, **kw: s1,
    )
    rc = cli_main(["batch", "--list", str(list_file), "--out", str(out_dir)])
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["stopped_low_disk"] is True

    # Once space recovers (> 15 GB), resuming completes g2 cleanly without re-running g1.
    s2 = run_batch(
        list_file,
        out_dir,
        min_free_gb=15.0,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 40 * (1024**3),
    )
    assert s2.stopped_low_disk is False
    assert s2.ok == 2
    assert s2.pending == 0
    assert s2.skipped_existing == 1
    assert downloaded == ["g1", "g2"]


def test_t0154_load_match_list_rejects_duplicate_ids(tmp_path: Path) -> None:
    bad = tmp_path / "dup.csv"
    bad.write_text("match_id,source\na,x.mp4\na,y.mp4\n", encoding="utf-8")
    try:
        load_match_list(bad)
    except ValueError as exc:
        assert "Duplicate match_id" in str(exc)
    else:
        raise AssertionError("Expected duplicate match_id error")


def test_t0154_batch_prefetch_caps_videos_at_two_and_cleans_up(tmp_path: Path) -> None:
    """With --prefetch enabled, at most 2 downloaded videos exist on disk at any instant and 0 remain after."""
    list_file = tmp_path / "matches.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "p1,https://example.invalid/1,auto\n"
        "p2,https://example.invalid/2,auto\n"
        "p3,https://example.invalid/3,auto\n"
        "p4,https://example.invalid/4,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_pf"
    peak = 0

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        nonlocal peak
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"v")
        cur = len([x for x in ddir.iterdir() if x.is_file()])
        peak = max(peak, cur)
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        assert Path(vod).exists()
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        prefetch=True,
        keep_videos=False,
        max_videos_on_disk=2,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 4
    assert peak <= 2
    assert list((out_dir / "downloads").iterdir()) == []


def test_t0254_prefetch_respects_two_video_cap_and_preserves_unrelated_files(tmp_path: Path) -> None:
    """T-0154 / T-0254: prefetch refuses a 3rd video when 2 are already on disk, and unrelated files are never deleted."""
    import threading

    list_file = tmp_path / "matches.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "q1,https://example.invalid/1,auto\n"
        "q2,https://example.invalid/2,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_cap"
    downloads_dir = out_dir / "downloads"
    downloads_dir.mkdir(parents=True)
    # Pre-existing unrelated video file owned by the user: must not be deleted AND counts toward the 2-video cap.
    unrelated = downloads_dir / "unrelated_user_clip.mp4"
    unrelated.write_bytes(b"keep-me")

    peak = 0
    q2_started = threading.Event()
    q2_prefetched_during_q1 = False

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        nonlocal peak
        if mid == "q2":
            q2_started.set()
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"v")
        cur = len([x for x in ddir.iterdir() if x.is_file()])
        peak = max(peak, cur)
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        nonlocal q2_prefetched_during_q1
        assert Path(vod).exists()
        if match_id == "q1":
            # If prefetch ignored the 2-video cap (unrelated + q1 == 2), q2 would start downloading right now.
            if q2_started.wait(timeout=0.08):
                q2_prefetched_during_q1 = True
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        prefetch=True,
        keep_videos=False,
        max_videos_on_disk=2,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 2
    assert q2_prefetched_during_q1 is False
    assert peak <= 2
    assert unrelated.exists()
    assert [p.name for p in downloads_dir.iterdir() if p.is_file()] == ["unrelated_user_clip.mp4"]


