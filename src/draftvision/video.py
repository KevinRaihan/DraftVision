"""Hardware-accelerated ffmpeg VideoToolbox raw frame streamer (zero temp JPEGs on disk)."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from draftvision.calibrate import is_remote_url, resolve_stream_url


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    duration_s: Optional[float]
    fps: Optional[float]


@dataclass(frozen=True)
class Frame:
    index: int
    vod_time_s: float
    image_bgr: np.ndarray


def _parse_rate(rate_str: Optional[str]) -> Optional[float]:
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else None
        except ValueError:
            return None
    try:
        return float(rate_str)
    except ValueError:
        return None


def probe_video(source: str) -> VideoInfo:
    """Inspect video dimensions, FPS, and duration via ffprobe."""
    resolved = resolve_stream_url(source) if is_remote_url(source) else source
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json",
        resolved,
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe found no video stream in {source}")
    stream = streams[0]
    dur_raw = (payload.get("format") or {}).get("duration")
    duration_s = float(dur_raw) if dur_raw is not None else None
    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        duration_s=duration_s,
        fps=_parse_rate(stream.get("r_frame_rate")),
    )


def _read_exact(stream, n_bytes: int) -> Optional[bytes]:
    chunks = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def build_ffmpeg_stream_cmd(
    resolved_source: str,
    *,
    fps: float = 2.0,
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
    width: int = 1920,
    height: int = 1080,
    hwaccel: Optional[str] = "videotoolbox",
) -> list[str]:
    """Build the ffmpeg command streaming raw bgr24 frames to stdout."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if start_s < 0:
        raise ValueError(f"start_s must be non-negative, got {start_s}")
    if duration_s is not None and duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")

    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if hwaccel and (hwaccel != "videotoolbox" or platform.system() == "Darwin"):
        cmd.extend(["-hwaccel", hwaccel])
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    cmd.extend(["-i", resolved_source])
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.3f}"])
    cmd.extend(
        [
            "-vf", f"fps={fps},scale={width}:{height}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]
    )
    return cmd


def stream_frames(
    source: str,
    *,
    fps: float = 2.0,
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
    width: int = 1920,
    height: int = 1080,
    hwaccel: Optional[str] = "videotoolbox",
    max_frames: Optional[int] = None,
) -> Iterator[Frame]:
    """Stream raw BGR frames from a local video or YouTube URL via ffmpeg pipe."""
    resolved = resolve_stream_url(source) if is_remote_url(source) else source
    cmd = build_ffmpeg_stream_cmd(
        resolved,
        fps=fps,
        start_s=start_s,
        duration_s=duration_s,
        width=width,
        height=height,
        hwaccel=hwaccel,
    )
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )
    assert proc.stdout is not None
    try:
        idx = 0
        while max_frames is None or idx < max_frames:
            raw = _read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break
            image = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield Frame(index=idx, vod_time_s=round(start_s + idx / fps, 3), image_bgr=image)
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        if proc.stderr:
            proc.stderr.close()
