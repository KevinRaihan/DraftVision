import subprocess
from pathlib import Path

import pytest

from draftvision.video import build_ffmpeg_stream_cmd, probe_video, stream_frames


def test_build_ffmpeg_stream_cmd_validates_inputs():
    cmd = build_ffmpeg_stream_cmd("clip.mp4", fps=2.0, start_s=5.0, duration_s=10.0)
    assert "-vf" in cmd
    vf = cmd[cmd.index("-vf") + 1]
    # T-0106: scale preserves aspect ratio, pad restores the analysis size, showinfo carries real PTS.
    assert vf.startswith("fps=2.0,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080")
    assert vf.endswith("showinfo")
    assert "-copyts" in cmd and "-t" not in cmd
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
