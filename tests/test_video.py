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
