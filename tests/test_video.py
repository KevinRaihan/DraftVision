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
    """T-0204: frame timestamps and window frame choice wait on showinfo PTS with no wall-clock timeout."""
    import select
    import sys

    import draftvision.video as video_mod

    w, h = 16, 16
    frame_bytes = w * h * 3
    fake_ffmpeg_script = (
        "import sys, time\n"
        f"fb = {frame_bytes}\n"
        "items = [\n"
        "    (0, '1.250', 10),\n"
        "    (1, '5.750', 90),\n"
        "    (2, '10.500', 180),\n"
        "]\n"
        "for n, pts, val in items:\n"
        "    time.sleep(0.03)\n"
        "    sys.stderr.write(f'[Parsed_showinfo_3 @ 0x1] n:{n:4d} pts:0 pts_time:{pts}\\n')\n"
        "    sys.stderr.flush()\n"
        "    sys.stdout.buffer.write(bytes([val]) * fb)\n"
        "    sys.stdout.buffer.flush()\n"
    )

    seen_cmds: list = []
    orig_build = video_mod.build_ffmpeg_stream_cmd

    def _fake_build(*args, **kwargs):
        seen_cmds.append(orig_build(*args, **kwargs))
        return [sys.executable, "-c", fake_ffmpeg_script]

    # Fail immediately if the blocking select() wait ever passes a non-zero wall-clock timeout.
    orig_select = select.select

    def _no_wall_clock_select(rlist, wlist, xlist, *rest):
        if rest and rest[0] is not None and rest[0] != 0.0:
            raise AssertionError(f"wall-clock timeout passed to select: {rest[0]}")
        return orig_select(rlist, wlist, xlist, *rest)

    monkeypatch.setattr(video_mod, "build_ffmpeg_stream_cmd", _fake_build)
    monkeypatch.setattr(video_mod.select, "select", _no_wall_clock_select)

    frames = list(stream_frames("fake.mp4", fps=1.0, start_s=2.0, duration_s=9.0, width=w, height=h))
    assert seen_cmds and "-hwaccel" not in seen_cmds[0]
    assert [f.vod_time_s for f in frames] == [5.75, 10.5]
    assert [int(f.image_bgr[0, 0, 0]) for f in frames] == [90, 180]


def test_t0208_missing_or_out_of_step_showinfo_raises_without_computed_time_or_hang(monkeypatch, caplog):
    """T-0208: no frame ever gets a computed time, and missing/out-of-step showinfo ends with a logged error."""
    import logging
    import sys
    import threading

    import draftvision.video as video_mod

    w, h = 16, 16
    frame_bytes = w * h * 3

    def _run_fake(script: str, *, fps: float = 2.0, start_s: float = 0.0, width: int = w, height: int = h):
        monkeypatch.setattr(
            video_mod,
            "build_ffmpeg_stream_cmd",
            lambda *a, **kw: [sys.executable, "-c", script],
        )
        yielded: list = []
        caught: list = []

        def _worker():
            try:
                for f in stream_frames("fake.mp4", fps=fps, start_s=start_s, width=width, height=height):
                    yielded.append(f)
            except Exception as exc:
                caught.append(exc)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        th.join(timeout=3.0)
        assert not th.is_alive(), "stream_frames hung on missing/out-of-step showinfo timestamp"
        return yielded, caught

    caplog.set_level(logging.ERROR, logger="draftvision.video")

    # 1. stderr closes with 0 showinfo lines while stdout emits 3 frames -> error, 0 computed times.
    s_no_showinfo = (
        f"import sys\n"
        f"for _ in range(3): sys.stdout.buffer.write(b'\\x10' * {frame_bytes})\n"
        f"sys.stdout.buffer.flush()\n"
    )
    yielded, caught = _run_fake(s_no_showinfo)
    assert yielded == []
    assert len(caught) == 1 and isinstance(caught[0], VideoStreamError)
    assert "without a showinfo timestamp" in caplog.text

    # 2. stderr emits timestamps for frames 0 and 1 then closes before frame 2 -> frame 2 never gets computed time.
    s_short_stderr = (
        f"import os, sys\n"
        f"fb = {frame_bytes}\n"
        "for n, pts in ((0, '10.0'), (1, '10.5')):\n"
        "    os.write(2, f'[Parsed_showinfo_3 @ 0x1] n:{n} pts:0 pts_time:{pts}\\n'.encode())\n"
        "    sys.stdout.buffer.write(b'\\x20' * fb)\n"
        "    sys.stdout.buffer.flush()\n"
        "os.close(2)\n"
        "sys.stdout.buffer.write(b'\\x30' * fb)\n"
        "sys.stdout.buffer.flush()\n"
    )
    yielded, caught = _run_fake(s_short_stderr, start_s=10.0)
    assert [f.vod_time_s for f in yielded] == [10.0, 10.5]
    assert len(caught) == 1 and isinstance(caught[0], VideoStreamError)

    # 3. Missing timestamp while BOTH stdout and stderr stay open -> fails immediately, never hangs.
    s_open_hang = (
        f"import sys, time\n"
        f"fb = {frame_bytes}\n"
        "sys.stderr.write('[Parsed_showinfo_3 @ 0x1] n:0 pts:0 pts_time:0.0\\n')\n"
        "sys.stderr.flush()\n"
        "sys.stdout.buffer.write(b'\\x10' * fb)\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stdout.buffer.write(b'\\x20' * fb)\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(30)\n"
    )
    yielded, caught = _run_fake(s_open_hang)
    assert [f.vod_time_s for f in yielded] == [0.0]
    assert len(caught) == 1 and isinstance(caught[0], VideoStreamError)

    # 4. Large stdout burst (>64KB pipe buffer) with only 1 showinfo line -> never deadlocks on full pipe.
    big_w, big_h = 128, 64
    big_fb = big_w * big_h * 3
    s_pipe_fill = (
        f"import sys\n"
        f"fb = {big_fb}\n"
        "sys.stderr.write('[Parsed_showinfo_3 @ 0x1] n:0 pts:0 pts_time:0.0\\n')\n"
        "sys.stderr.flush()\n"
        "for _ in range(16):\n"
        "    sys.stdout.buffer.write(b'\\x40' * fb)\n"
        "    sys.stdout.buffer.flush()\n"
    )
    yielded, caught = _run_fake(s_pipe_fill, width=big_w, height=big_h)
    assert [f.vod_time_s for f in yielded] == [0.0]
    assert len(caught) == 1 and isinstance(caught[0], VideoStreamError)

    # 5. Out-of-step showinfo frame index (skips n:1, emits n:2 for frame 1) -> VideoStreamError.
    s_out_of_step = (
        f"import sys\n"
        f"fb = {frame_bytes}\n"
        "for n, pts in ((0, '0.0'), (2, '1.0')):\n"
        "    sys.stderr.write(f'[Parsed_showinfo_3 @ 0x1] n:{n} pts:0 pts_time:{pts}\\n')\n"
        "    sys.stderr.flush()\n"
        "    sys.stdout.buffer.write(b'\\x50' * fb)\n"
        "    sys.stdout.buffer.flush()\n"
    )
    yielded, caught = _run_fake(s_out_of_step)
    assert [f.vod_time_s for f in yielded] == [0.0]
    assert len(caught) == 1 and isinstance(caught[0], VideoStreamError)
    assert "out of step" in str(caught[0])

    # 6. Malformed showinfo frame line missing numeric pts_time (pts_time:N/A) -> VideoStreamError.
    s_na_pts = (
        f"import sys\n"
        f"fb = {frame_bytes}\n"
        "sys.stderr.write('[Parsed_showinfo_3 @ 0x1] n:0 pts:N/A pts_time:N/A\\n')\n"
        "sys.stderr.flush()\n"
        "sys.stdout.buffer.write(b'\\x60' * fb)\n"
        "sys.stdout.buffer.flush()\n"
    )
    yielded, caught = _run_fake(s_na_pts)
    assert yielded == []
    assert len(caught) == 1 and isinstance(caught[0], VideoStreamError)
    assert "missing pts_time" in str(caught[0])

    # 7. Opposite case: final showinfo line without trailing newline is still parsed when stderr reaches EOF.
    s_no_trailing_nl = (
        f"import os, sys\n"
        f"fb = {frame_bytes}\n"
        "os.write(2, b'[Parsed_showinfo_3 @ 0x1] n:0 pts:0 pts_time:3.25')\n"
        "os.close(2)\n"
        "sys.stdout.buffer.write(b'\\x70' * fb)\n"
        "sys.stdout.buffer.flush()\n"
    )
    yielded, caught = _run_fake(s_no_trailing_nl)
    assert caught == []
    assert [f.vod_time_s for f in yielded] == [3.25]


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
