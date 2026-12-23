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


def test_t0272_rate_limit_waits_with_growing_backoff_and_recovers(tmp_path: Path) -> None:
    """T-0272 rule 1: HTTP 429 / anti-bot check is retried with growing backoff and stores the video when it clears."""
    list_file = tmp_path / "rl_ok.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "sol_1,https://example.invalid/1,auto\n"
        "sol_2,https://example.invalid/2,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rl_ok"
    attempts: Dict[str, int] = {}
    sleeps: List[float] = []

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        attempts[mid] = attempts.get(mid, 0) + 1
        if mid == "sol_1" and attempts[mid] == 1:
            raise RuntimeError("yt-dlp exited 1: HTTP Error 429: Too Many Requests")
        if mid == "sol_1" and attempts[mid] == 2:
            raise RuntimeError("yt-dlp exited 1: ERROR: Sign in to confirm you're not a bot")
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"video")
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        rate_limit_max_retries=3,
        rate_limit_backoff_base_s=10.0,
        rate_limit_backoff_max_s=100.0,
        sleep_fn=sleeps.append,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 2
    assert summary.failed == 0
    assert summary.pending == 0
    assert summary.stopped_rate_limit is False
    assert sleeps == [10.0, 20.0]
    assert attempts == {"sol_1": 3, "sol_2": 1}


def test_t0272_rate_limit_stops_cleanly_leaving_rest_pending_not_failed(tmp_path: Path, monkeypatch, capsys) -> None:
    """T-0272 rule 1: persistent 429 past retry limit stops cleanly, marks 0 failed, and leaves current + rest pending."""
    list_file = tmp_path / "rl_stop.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "g1,https://example.invalid/1,auto\n"
        "g2,https://example.invalid/2,auto\n"
        "g3,https://example.invalid/3,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rl_stop"
    seen_ids: List[str] = []
    sleeps: List[float] = []

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        seen_ids.append(mid)
        if mid == "g1":
            p = ddir / f"{mid}.mp4"
            p.write_bytes(b"v")
            return p
        raise RuntimeError("yt-dlp exited 1: HTTP Error 429: Too Many Requests | Sign in to confirm you're not a bot")

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        rate_limit_max_retries=3,
        rate_limit_backoff_base_s=5.0,
        rate_limit_backoff_max_s=60.0,
        sleep_fn=sleeps.append,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 1
    assert summary.failed == 0
    assert summary.pending == 2
    assert summary.stopped_rate_limit is True
    assert summary.stop_reason is not None and "Rate-limit" in summary.stop_reason
    assert sleeps == [5.0, 10.0, 20.0]
    assert "g3" not in seen_ids

    # CLI exits with distinct code 3 on rate-limit stop.
    monkeypatch.setattr("draftvision.cli.run_batch", lambda *a, **kw: summary)
    rc = cli_main(["batch", "--list", str(list_file), "--out", str(out_dir)])
    assert rc == 3
    assert json.loads(capsys.readouterr().out)["stopped_rate_limit"] is True


def test_t0272_broken_download_resumes_part_file_and_succeeds(tmp_path: Path) -> None:
    """T-0272 rule 2: a broken-off download retains its .part file across retry so it resumes cleanly."""
    list_file = tmp_path / "resume_part.csv"
    list_file.write_text("match_id,source,profile\npart_g1,https://example.invalid/1,auto\n", encoding="utf-8")
    out_dir = tmp_path / "out_part"
    sleeps: List[float] = []
    calls = {"n": 0}
    saw_part_on_retry = {"ok": False}

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        calls["n"] += 1
        part = ddir / f"{mid}.mp4.part"
        if calls["n"] == 1:
            part.write_bytes(b"first-half")
            raise RuntimeError("yt-dlp exited 1: [download] Got error: 60214 bytes read, 10173572 more expected.")
        saw_part_on_retry["ok"] = part.exists() and part.read_bytes() == b"first-half"
        part.unlink(missing_ok=True)
        final = ddir / f"{mid}.mp4"
        final.write_bytes(b"full-video")
        return final

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        download_max_retries=2,
        download_backoff_base_s=2.0,
        sleep_fn=sleeps.append,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 1
    assert summary.failed == 0
    assert calls["n"] == 2
    assert saw_part_on_retry["ok"] is True
    assert sleeps == [2.0]


def test_t0272_resume_picks_up_pending_and_failed_download_only(tmp_path: Path) -> None:
    """T-0272 rule 3: default resume picks up pending and failed-download entries only, skipping ok, analysis-failed, and incomplete."""
    list_file = tmp_path / "resume_filter.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "g_ok,https://example.invalid/1,auto\n"
        "g_analysis_fail,https://example.invalid/2,auto\n"
        "g_incomplete,https://example.invalid/3,auto\n"
        "g_dl_fail,https://example.invalid/4,auto\n"
        "g_pending,https://example.invalid/5,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_rf"
    (out_dir / "dbs").mkdir(parents=True)
    _write_fake_match_db(out_dir / "dbs" / "g_ok.db", "g_ok")
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "games": {
                    "g_ok": {"match_id": "g_ok", "status": "ok", "row_counts": {"vod_matches": 1}},
                    "g_analysis_fail": {"match_id": "g_analysis_fail", "status": "failed", "error": "layout mismatch"},
                    "g_incomplete": {"match_id": "g_incomplete", "status": "incomplete", "error": "Vision silent"},
                    "g_dl_fail": {"match_id": "g_dl_fail", "status": "failed", "error": "download_error: RuntimeError: reset"},
                }
            }
        ),
        encoding="utf-8",
    )

    attempted: List[str] = []

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        attempted.append(mid)
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"v")
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    summary = run_batch(
        list_file,
        out_dir,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert attempted == ["g_dl_fail", "g_pending"]
    assert summary.ok == 3
    assert summary.failed == 1
    assert summary.incomplete == 1
    assert summary.pending == 0


def test_t0272_yt_dlp_resumes_and_never_uses_cookies_unless_opted_in(tmp_path: Path, monkeypatch) -> None:
    """T-0272 rules 2 & 5: download_video_yt_dlp always passes --continue and never passes cookies unless explicitly set."""
    import subprocess
    from draftvision.batch import download_video_yt_dlp

    seen_cmds: List[List[str]] = []

    def _fake_run(cmd, **_kw):
        seen_cmds.append(list(cmd))
        (tmp_path / "m_ck.mp4").write_bytes(b"v")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    download_video_yt_dlp("https://example.invalid/v", tmp_path, "m_ck", yt_dlp_bin="yt-dlp")
    assert "--continue" in seen_cmds[0]
    assert "--cookies" not in seen_cmds[0]
    assert "--cookies-from-browser" not in seen_cmds[0]

    ck_file = tmp_path / "cookies.txt"
    ck_file.write_text("# Netscape", encoding="utf-8")
    download_video_yt_dlp("https://example.invalid/v", tmp_path, "m_ck", yt_dlp_bin="yt-dlp", cookies_file=ck_file)
    assert "--cookies" in seen_cmds[1] and str(ck_file) in seen_cmds[1]

    download_video_yt_dlp(
        "https://example.invalid/v", tmp_path, "m_ck", yt_dlp_bin="yt-dlp", cookies_from_browser="chrome"
    )
    assert "--cookies-from-browser" in seen_cmds[2] and "chrome" in seen_cmds[2]


def test_t0273_batch_summary_lists_commits_and_backfills_from_existing_dbs(tmp_path: Path) -> None:
    """T-0273: batch summary counts every commit (with -dirty suffix) across ok games and backfills existing DBs."""
    list_file = tmp_path / "prov.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "p_old,https://example.invalid/1,auto\n"
        "p_clean,https://example.invalid/2,auto\n"
        "p_dirty,https://example.invalid/3,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_prov"
    dbs_dir = out_dir / "dbs"
    dbs_dir.mkdir(parents=True)

    # Pre-existing ok match whose manifest entry predates git_commit: batch must backfill from its DB.
    old_db = dbs_dir / "p_old.db"
    _write_fake_match_db(old_db, "p_old")
    conn = open_db(old_db)
    conn.execute("UPDATE vod_matches SET git_commit = '111aaaa', git_dirty = 0 WHERE match_id = 'p_old'")
    conn.commit()
    conn.close()
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "games": {
                    "p_old": {
                        "match_id": "p_old",
                        "source": "https://example.invalid/1",
                        "profile": "auto",
                        "status": "ok",
                        "db_path": str(old_db),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def _downloader(url: str, ddir: Path, mid: str) -> Path:
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"v")
        return p

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        gc, gd = ("222bbbb", 0) if match_id == "p_clean" else ("333cccc", 1)
        c = open_db(Path(db_path))
        c.execute("UPDATE vod_matches SET git_commit = ?, git_dirty = ? WHERE match_id = ?", (gc, gd, match_id))
        c.commit()
        c.close()
        s = _ok_summary(match_id)
        return MatchAnalysisSummary(**{**s.as_dict(), "git_commit": gc, "git_dirty": gd})

    summary = run_batch(
        list_file,
        out_dir,
        runner_fn=_runner,
        downloader_fn=_downloader,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert summary.ok == 3
    assert summary.commits == {"111aaaa": 1, "222bbbb": 1, "333cccc-dirty": 1}
    disk_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary["commits"] == {"111aaaa": 1, "222bbbb": 1, "333cccc-dirty": 1}


def test_t0291_network_down_stops_after_consecutive_download_failures_leaving_rest_pending(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """T-0291: after N consecutive download failures (timeouts or any non-rate-limit download error),
    the batch stops cleanly, leaves remaining games pending, and reports that the network looks down."""
    list_file = tmp_path / "net_down.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "sol_1,https://example.invalid/1,auto\n"
        "sol_2,https://example.invalid/2,auto\n"
        "sol_3,https://example.invalid/3,auto\n"
        "sol_4,https://example.invalid/4,auto\n"
        "sol_5,https://example.invalid/5,auto\n"
        "sol_6,https://example.invalid/6,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_net_down"
    attempted: List[str] = []
    progress_msgs: List[str] = []

    def _always_timeout(url: str, ddir: Path, mid: str) -> Path:
        attempted.append(mid)
        raise RuntimeError(
            "yt-dlp exited 1: HTTPSConnectionPool(host='example.invalid', port=443): Read timed out. (read timeout=20.0)"
        )

    def _runner(vod, *, db_path, match_id, **_kw):
        raise AssertionError("Analyzer must not run when every download times out")

    summary = run_batch(
        list_file,
        out_dir,
        download_max_retries=1,
        max_consecutive_download_failures=3,
        sleep_fn=lambda _s: None,
        runner_fn=_runner,
        downloader_fn=_always_timeout,
        free_bytes_fn=lambda _p: 50 * (1024**3),
        on_progress=progress_msgs.append,
    )
    # 3 games tried (each with 1 initial + 1 transient retry = 2 calls), 4..6 untouched and pending.
    assert sorted(set(attempted)) == ["sol_1", "sol_2", "sol_3"]
    assert summary.ok == 0
    assert summary.failed == 3
    assert summary.pending == 3
    assert summary.stopped_network_down is True
    assert summary.stopped_rate_limit is False
    assert summary.stop_reason is not None and "network" in summary.stop_reason.lower() and "down" in summary.stop_reason.lower()
    assert any("network looks down" in m.lower() for m in progress_msgs)
    disk_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary["stopped_network_down"] is True
    assert disk_summary["pending"] == 3

    # CLI exits cleanly with code 4 on network-down stop.
    monkeypatch.setattr("draftvision.cli.run_batch", lambda *a, **kw: summary)
    rc = cli_main(["batch", "--list", str(list_file), "--out", str(out_dir)])
    assert rc == 4
    assert json.loads(capsys.readouterr().out)["stopped_network_down"] is True


def test_t0291_non_consecutive_download_failures_reset_streak_and_non_timeout_errors_also_stop(
    tmp_path: Path,
) -> None:
    """T-0291: a successful download resets the consecutive-failure streak, while N consecutive
    non-timeout download errors (e.g. DNS failure) also trigger the network-down stop."""
    list_file = tmp_path / "mixed_dl.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "m1,https://example.invalid/1,auto\n"
        "m2,https://example.invalid/2,auto\n"
        "m3,https://example.invalid/3,auto\n"
        "m4,https://example.invalid/4,auto\n"
        "m5,https://example.invalid/5,auto\n"
        "m6,https://example.invalid/6,auto\n",
        encoding="utf-8",
    )

    def _runner(vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        return _ok_summary(match_id)

    # 1. Two fails -> 1 ok (resets streak) -> two fails -> 1 ok: never hits 3 consecutive -> completes all 6.
    def _intermittent(url: str, ddir: Path, mid: str) -> Path:
        if mid in ("m1", "m2", "m4", "m5"):
            raise RuntimeError("yt-dlp exited 1: ERROR: Video unavailable")
        p = ddir / f"{mid}.mp4"
        p.write_bytes(b"v")
        return p

    s_ok = run_batch(
        list_file,
        tmp_path / "out_intermittent",
        download_max_retries=0,
        max_consecutive_download_failures=3,
        sleep_fn=lambda _s: None,
        runner_fn=_runner,
        downloader_fn=_intermittent,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert s_ok.stopped_network_down is False
    assert s_ok.ok == 2
    assert s_ok.failed == 4
    assert s_ok.pending == 0

    # 2. Non-timeout DNS errors in a row also trip the consecutive-failure stop.
    seen_dns: List[str] = []

    def _always_dns(url: str, ddir: Path, mid: str) -> Path:
        seen_dns.append(mid)
        raise RuntimeError("yt-dlp exited 1: Failed to resolve host (NameResolutionError)")

    s_dns = run_batch(
        list_file,
        tmp_path / "out_dns",
        download_max_retries=0,
        max_consecutive_download_failures=2,
        sleep_fn=lambda _s: None,
        runner_fn=_runner,
        downloader_fn=_always_dns,
        free_bytes_fn=lambda _p: 50 * (1024**3),
    )
    assert seen_dns == ["m1", "m2"]
    assert s_dns.stopped_network_down is True
    assert s_dns.failed == 2
    assert s_dns.pending == 4


def test_t0299_cli_passes_max_consecutive_download_failures_to_batch(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """T-0299: real CLI `draftvision batch --max-consecutive-download-failures 1` stops after 1 failure with exit 4."""
    import shutil
    import time
    from types import SimpleNamespace

    list_file = tmp_path / "cli_net_down.csv"
    list_file.write_text(
        "match_id,source,profile\n"
        "sol_1,https://example.invalid/1,auto\n"
        "sol_2,https://example.invalid/2,auto\n"
        "sol_3,https://example.invalid/3,auto\n"
        "sol_4,https://example.invalid/4,auto\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_cli_net_down"
    attempted: List[str] = []

    def _always_fail(url: str, ddir: Path, mid: str, **_kw) -> Path:
        attempted.append(mid)
        raise RuntimeError("yt-dlp exited 1: Failed to resolve host (NameResolutionError)")

    monkeypatch.setattr("draftvision.batch.download_video_yt_dlp", _always_fail)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free=50 * (1024**3)))
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    rc = cli_main(
        [
            "batch",
            "--list",
            str(list_file),
            "--out",
            str(out_dir),
            "--max-consecutive-download-failures",
            "1",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 4
    assert attempted == ["sol_1"]
    assert payload["failed"] == 1
    assert payload["pending"] == 3
    assert payload["stopped_network_down"] is True








def test_t0335_stored_games_that_end_far_from_their_published_length_are_listed(tmp_path: Path) -> None:
    """A game cut short, or one with foreign footage behind it, still stores fine; the summary has to say so."""
    clocks = {"short": 580.0, "long": 640.0, "right": 591.0, "clockless": None, "unpublished": 300.0}
    list_file = tmp_path / "matches.json"
    list_file.write_text(
        json.dumps(
            [
                {"match_id": m, "source": f"/tmp/{m}.mp4", "duration_s": None if m == "unpublished" else 600}
                for m in clocks
            ]
        )
    )

    def _runner(_vod, *, db_path, match_id, **_kw):
        _write_fake_match_db(Path(db_path), match_id)
        conn = open_db(Path(db_path))
        for i, (clock, live) in enumerate([(100.0, 1), (clocks[match_id], 1), (None, 0)]):
            scene = "IN_GAME" if live else "UNKNOWN"
            conn.execute(
                "INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid, clock_confidence, game_clock_s) "
                "VALUES (?, ?, ?, ?, ?, 0.9, ?)",
                (match_id, i, float(i), scene, live, None if match_id == "clockless" else clock),
            )
        conn.commit()
        conn.close()
        return _ok_summary(match_id)

    summary = run_batch(list_file, tmp_path / "out", runner_fn=_runner)
    assert summary.ok == 5
    assert summary.wrong_length == {"short": [580.0, 600.0], "long": [640.0, 600.0]}
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["wrong_length"] == summary.wrong_length
