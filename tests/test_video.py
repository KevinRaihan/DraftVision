import subprocess
from pathlib import Path

import pytest

from draftvision.video import VideoStreamError, build_ffmpeg_stream_cmd, probe_video, stream_frames


def test_build_ffmpeg_stream_cmd_validates_inputs():
    cmd = build_ffmpeg_stream_cmd("clip.mp4", fps=2.0, start_s=5.0, duration_s=10.0)
    assert "-vf" in cmd
    vf = cmd[cmd.index("-vf") + 1]
    # T-0106: scale preserves aspect ratio, pad restores the analysis size, showinfo carries real PTS.
    assert vf.startswith("fps=2.0,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080")
    assert vf.endswith("showinfo")
    assert "-copyts" in cmd and "-start_at_zero" in cmd and "-t" not in cmd
    assert "bgr24" in cmd and "pipe:1" in cmd

    with pytest.raises(ValueError):
        build_ffmpeg_stream_cmd("clip.mp4", fps=0.0)
    with pytest.raises(ValueError):
        build_ffmpeg_stream_cmd("clip.mp4", start_s=-1.0)
    with pytest.raises(ValueError):
        build_ffmpeg_stream_cmd("clip.mp4", duration_s=0.0)


def test_stream_frames_and_probe_on_real_synthetic_mp4(tmp_path: Path):
    mp4 = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10",
            "-t", "2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(mp4),
        ],
        check=True,
    )

    info = probe_video(str(mp4))
    assert info.width == 640 and info.height == 360
    assert info.duration_s is not None and 1.8 <= info.duration_s <= 2.3

    frames = list(stream_frames(str(mp4), fps=2.0, width=320, height=180))
    assert len(frames) >= 3
    assert frames[0].image_bgr.shape == (180, 320, 3)
    assert frames[0].vod_time_s == 0.0
    assert frames[1].vod_time_s == 0.5

    # Early break must cleanly terminate ffmpeg without raising.
    gen = stream_frames(str(mp4), fps=2.0, width=320, height=180)
    first = next(gen)
    assert first.index == 0
    gen.close()


def test_t0147_nonzero_start_pts_mp4_ts_and_offset_mkv(tmp_path: Path):
    """Non-zero container start PTS (.ts and offset .mkv) must rebase to 0 and keep full duration windows (T-0147)."""
    a_mp4 = tmp_path / "a.mp4"
    a_ts = tmp_path / "a.ts"
    off_mkv = tmp_path / "off.mkv"
    src_43 = tmp_path / "43.mp4"

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
            "-i", "color=black:s=320x180:r=15:d=15,geq=lum='16+floor(T)*14':cb=128:cr=128",
            "-c:v", "libx264", "-g", "45", "-pix_fmt", "yuv420p",
            str(a_mp4),
        ],
        check=True,
    )
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a_mp4), "-c", "copy", str(a_ts)], check=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(a_mp4), "-c", "copy", "-output_ts_offset", "100", str(off_mkv)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(a_mp4), "-vf", "setsar=1,scale=240:180", "-c:v", "libx264", str(src_43)],
        check=True,
    )

    def _encoded_sec(im) -> float:
        v = float(im[70:110, 140:180].mean())
        return (v * 219.0 / 255.0) / 14.0

    for path in (a_mp4, a_ts, off_mkv):
        full = list(stream_frames(str(path), fps=1.0, width=320, height=180))
        assert len(full) == 15, f"{path.name}: expected 15 frames, got {len(full)}"
        assert full[0].vod_time_s == 0.0
        assert full[-1].vod_time_s == 14.0

        window = list(stream_frames(str(path), fps=1.0, start_s=6.0, duration_s=5.0, width=320, height=180))
        assert [f.vod_time_s for f in window] == [6.0, 7.0, 8.0, 9.0, 10.0], path.name
        assert abs(_encoded_sec(window[0].image_bgr) - 6.0) < 0.8
        assert abs(_encoded_sec(window[-1].image_bgr) - 10.0) < 0.8

        tail = list(stream_frames(str(path), fps=1.0, start_s=6.0, width=320, height=180))
        assert len(tail) == 9 and tail[0].vod_time_s == 6.0 and tail[-1].vod_time_s == 14.0

    padded = next(iter(stream_frames(str(src_43), fps=1.0, width=320, height=180))).image_bgr
    assert padded.shape == (180, 320, 3)
    assert float(padded[:, :20].mean()) == 0.0


def test_t0147_stream_frames_raises_on_missing_and_corrupt_source(tmp_path: Path):
    """stream_frames must raise VideoStreamError on missing or truncated sources (T-0147 exit check)."""
    missing = tmp_path / "nope.mp4"
    with pytest.raises(VideoStreamError):
        list(stream_frames(str(missing), fps=1.0, width=320, height=180))

    corrupt = tmp_path / "bad.mp4"
    corrupt.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\xff" * 256)
    with pytest.raises(VideoStreamError):
        list(stream_frames(str(corrupt), fps=1.0, width=320, height=180))


def test_t0161_pre_seek_before_start_and_long_gop_ts_recovery(tmp_path: Path):
    """Input pre-seek starts 5s before start_s, and long-GOP (12s) MPEG-TS never loses early frames (T-0161)."""
    cmd = build_ffmpeg_stream_cmd("clip.ts", fps=1.0, start_s=20.0, duration_s=5.0)
    assert "-ss" in cmd
    ss_val = float(cmd[cmd.index("-ss") + 1])
    assert ss_val == pytest.approx(15.0)

    a_mp4 = tmp_path / "longgop.mp4"
    a_ts = tmp_path / "longgop.ts"
    off_ts = tmp_path / "longgop_off.ts"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
            "-i", "color=black:s=320x180:r=15:d=40,geq=lum='16+floor(T)*5':cb=128:cr=128",
            "-c:v", "libx264", "-g", "180", "-keyint_min", "180", "-sc_threshold", "0",
            "-pix_fmt", "yuv420p", str(a_mp4),
        ],
        check=True,
    )
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(a_mp4), "-c", "copy", str(a_ts)], check=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(a_mp4), "-c", "copy", "-output_ts_offset", "100", str(off_ts)],
        check=True,
    )

    def _encoded_sec(im) -> float:
        return (float(im[70:110, 140:180].mean()) * 219.0 / 255.0) / 5.0

    for path in (a_ts, off_ts):
        for start in (10.0, 23.0, 33.0):
            frames = list(stream_frames(str(path), fps=1.0, start_s=start, duration_s=5.0, width=320, height=180))
            assert [f.vod_time_s for f in frames] == [start + k for k in range(5)], f"{path.name}@{start}"
            assert abs(_encoded_sec(frames[0].image_bgr) - start) < 0.8
            assert abs(_encoded_sec(frames[-1].image_bgr) - (start + 4.0)) < 0.8


def test_t0204_stream_cmd_defaults_to_deterministic_software_decode():
    """T-0204: default ffmpeg decode must avoid hardware-decoder pixel drift and pin filter_threads=1."""
    cmd = build_ffmpeg_stream_cmd("clip.mp4", fps=1.0)
    assert "-hwaccel" not in cmd
    assert "-filter_threads" in cmd
    assert cmd[cmd.index("-filter_threads") + 1] == "1"

    # Opposite case: an explicit non-None hwaccel is still honored when requested.
    explicit = build_ffmpeg_stream_cmd("clip.mp4", fps=1.0, hwaccel="vaapi")
    assert "-hwaccel" in explicit
    assert explicit[explicit.index("-hwaccel") + 1] == "vaapi"


def test_t0204_stream_frames_pts_has_no_wall_clock_timeout(monkeypatch):
    """T-0204: frame timestamps and window frame choice must wait for showinfo PTS, never a wall-clock timeout."""
    import io
    import queue
    import threading
    import time

    import numpy as np
    import draftvision.video as video_mod

    w, h = 16, 16
    frame_bytes = w * h * 3
    raw_frames = [
        np.full((h, w, 3), fill_value=v, dtype=np.uint8).tobytes()
        for v in (10, 90, 180)
    ]
    pts_lines = [
        b"[Parsed_showinfo_3 @ 0x1] n:0 pts:125 pts_time:1.250\n",
        b"[Parsed_showinfo_3 @ 0x1] n:1 pts:575 pts_time:5.750\n",
        b"[Parsed_showinfo_3 @ 0x1] n:2 pts:1050 pts_time:10.500\n",
    ]

    class _DelayedStderr:
        def __init__(self, lines):
            self._lines = list(lines)

        def __iter__(self):
            for ln in self._lines:
                time.sleep(0.03)
                yield ln

        def close(self):
            pass

    seen_cmds: list = []

    class _FakeProc:
        def __init__(self, cmd, *args, **kwargs):
            seen_cmds.append(list(cmd))
            self.stdout = io.BytesIO(b"".join(raw_frames))
            self.stderr = _DelayedStderr(pts_lines)
            self.returncode = 0

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    # If stream_frames passes any wall-clock timeout to pts_queue.get(), immediately fail it as
    # queue.Empty (simulating heavy CPU load exceeding the timeout), which would fabricate
    # vod_time = 2.0 for frame 0 and wrongly include a pre-start frame (pts_time=1.25 < start_s=2.0).
    orig_get = queue.Queue.get

    def _timeout_sensitive_get(self, block=True, timeout=None):
        if timeout is not None:
            raise queue.Empty()
        return orig_get(self, block=block, timeout=None)

    monkeypatch.setattr(video_mod.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(queue.Queue, "get", _timeout_sensitive_get)

    frames = list(stream_frames("fake.mp4", fps=1.0, start_s=2.0, duration_s=9.0, width=w, height=h))
    assert seen_cmds and "-hwaccel" not in seen_cmds[0]
    assert [f.vod_time_s for f in frames] == [5.75, 10.5]
    assert [int(f.image_bgr[0, 0, 0]) for f in frames] == [90, 180]

    # Opposite case: when stderr closes without showinfo lines, stream_frames unblocks cleanly via EOF sentinel.
    class _EmptyStderrProc(_FakeProc):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stderr = io.BytesIO(b"")

    monkeypatch.setattr(video_mod.subprocess, "Popen", _EmptyStderrProc)
    out: list = []
    err: list = []

    def _run():
        try:
            out.extend(stream_frames("fake.mp4", fps=2.0, start_s=0.0, width=w, height=h))
        except Exception as exc:  # pragma: no cover - surfaced below
            err.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=2.0)
    assert not th.is_alive(), "stream_frames hung when stderr closed without showinfo lines"
    assert not err
    assert [f.vod_time_s for f in out] == [0.0, 0.5, 1.0]


def test_t0204_stream_frames_is_bit_exact_across_runs(tmp_path: Path):
    """T-0204: repeated decodes of the same video return identical PTS and bit-exact frame bytes."""
    mp4 = tmp_path / "det.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
            "-i", "testsrc2=size=640x360:rate=30:d=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(mp4),
        ],
        check=True,
    )
    runs = [
        [(f.index, f.vod_time_s, f.image_bgr.tobytes()) for f in stream_frames(str(mp4), fps=2.0, width=320, height=180)]
        for _ in range(3)
    ]
    assert len(runs[0]) >= 5
    assert runs[0] == runs[1] == runs[2]


def test_t0204_analyze_match_rows_do_not_depend_on_wall_clock(tmp_path: Path, monkeypatch):
    """T-0204: analyze_match frame choice and stored rows are identical regardless of wall-clock jumps."""
    import json
    import sqlite3
    import numpy as np
    from draftvision import pipeline
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": []}))

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frames = [
        Frame(0, 0.0, blank),
        Frame(1, 5.0, blank),
        Frame(2, 10.0, blank),
        Frame(3, 15.0, blank),
        Frame(4, 20.0, blank),
    ]

    def _fake_observe(img, profile, clock_reader, *, frame_idx, vod_time_s, text_reader=None, replay_reader=None):
        if frame_idx <= 1:
            return SceneObservation(frame_idx=frame_idx, vod_time_s=vod_time_s, has_draft_ui=True)
        if frame_idx == 2:
            return SceneObservation(frame_idx=frame_idx, vod_time_s=vod_time_s, has_minimap=True, clock_s=60.0, clock_confidence=0.95)
        return SceneObservation(frame_idx=frame_idx, vod_time_s=vod_time_s, has_postgame_ui=True)

    draft_res = DraftResult(
        blue_picks=[DraftSlot(side="blue", slot=0, ign="V1PER", ign_confidence=0.97, hero=None, hero_confidence=0.0)],
        red_picks=[DraftSlot(side="red", slot=0, ign="Talen", ign_confidence=1.0, hero=None, hero_confidence=0.0)],
        blue_bans=[], red_bans=[], blue_team="ALPH", red_team="BETA",
        fp_picks=None, fp_full=None,
    )
    pg_res = PostGameResult(
        rows=[
            PostGamePlayerRow(side="blue", slot=0, ign="VIPER", kills=3, deaths=1, assists=4, gold=11000, confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow(side="red", slot=0, ign="TALEN", kills=1, deaths=3, assists=2, gold=9000, confidence=1.0, field_confidences={"ign": 1.0}),
        ],
        blue_kills=3, red_kills=1, blue_gold=11000, red_gold=9000,
        winner_side="blue", reconciled_with_hud=None,
    )

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _fake_observe)
    monkeypatch.setattr(pipeline, "parse_draft_frame", lambda *a, **kw: draft_res)
    monkeypatch.setattr(pipeline, "parse_postgame_frame", lambda *a, **kw: pg_res)

    def _run_once(db_file: Path, clock_step: float):
        tick = [100.0]

        def _fake_perf():
            tick[0] += clock_step
            return tick[0]

        monkeypatch.setattr(pipeline.time, "perf_counter", _fake_perf)
        summary = pipeline.analyze_match(
            "fake.mp4",
            profile_path=str(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml"),
            db_path=db_file,
            match_id="m_det",
            fps=0.2,
            catalog_path=cat,
            heroes_dir=tmp_path / "no_heroes",
            enable_spells=False,
            enable_items=False,
            enable_minimap=False,
            enable_draft=True,
            enable_postgame=True,
        )
        assert summary.error is None
        conn = sqlite3.connect(db_file)
        snap = {
            "players": conn.execute("SELECT side, slot, ign, ign_source, ign_confidence FROM vod_players ORDER BY side, slot").fetchall(),
            "postgame": conn.execute("SELECT side, slot, kills, deaths, assists, gold, confidence FROM vod_player_postgame ORDER BY side, slot").fetchall(),
            "hud": conn.execute("SELECT frame_idx, vod_time_s, scene, is_valid FROM vod_hud_frames ORDER BY frame_idx").fetchall(),
        }
        conn.close()
        return snap

    snap_fast = _run_once(tmp_path / "fast.db", clock_step=0.01)
    snap_slow = _run_once(tmp_path / "slow.db", clock_step=120.0)
    assert snap_fast == snap_slow
    named = [r for r in snap_fast["players"] if r[2] is not None]
    assert named == [("blue", 0, "V1PER", "draft", 0.97), ("red", 0, "Talen", "draft", 1.0)]
    assert len(snap_fast["postgame"]) == 2
