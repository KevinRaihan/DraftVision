"""Deterministic ffmpeg raw frame streamer (zero temp JPEGs on disk)."""

from __future__ import annotations

import json
import platform
import queue
import re
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from draftvision.calibrate import is_remote_url, resolve_stream_url


class VideoStreamError(RuntimeError):
    """ffmpeg failed on the source: missing file, corrupt stream, or decoder error."""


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
    hwaccel: Optional[str] = None,
    pre_seek_s: Optional[float] = None,
) -> list[str]:
    """Build the ffmpeg command streaming raw bgr24 frames to stdout.

    Uses software decoding and single-threaded filtergraph by default so output
    pixels are bit-exact across runs and independent of hardware-decoder load
    (T-0204). The scale keeps the source aspect ratio and pads to the analysis
    size, so non-16:9 sources are letterboxed instead of stretched (T-0106).
    showinfo puts each output frame's real PTS on stderr for timestamping.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if start_s < 0:
        raise ValueError(f"start_s must be non-negative, got {start_s}")
    if duration_s is not None and duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")

    cmd = ["ffmpeg", "-v", "info", "-nostdin"]
    if hwaccel and (hwaccel != "videotoolbox" or platform.system() == "Darwin"):
        cmd.extend(["-hwaccel", hwaccel])
    # Seek slightly before start_s so unindexed containers (e.g. MPEG-TS) land on an
    # earlier keyframe, and use -start_at_zero so non-zero container start PTS shifts to 0 (T-0147).
    if pre_seek_s is None:
        pre_seek = max(0.0, start_s - 5.0) if start_s > 0 else 0.0
    else:
        pre_seek = max(0.0, pre_seek_s)
    if pre_seek > 0:
        cmd.extend(["-ss", f"{pre_seek:.3f}"])
    cmd.extend(["-copyts", "-start_at_zero", "-i", resolved_source])
    vf = (
        f"fps={fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        f"showinfo"
    )
    cmd.extend(["-filter_threads", "1", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])
    return cmd


_PTS_RE = re.compile(r"pts_time:(-?[0-9]+(?:\.[0-9]+)?)")
_STDERR_EOF = object()


def _drain_stderr(proc: subprocess.Popen, pts_queue: "queue.Queue[object]", tail: deque) -> None:
    assert proc.stderr is not None
    try:
        for line in proc.stderr:
            text = line.decode("utf-8", "replace").rstrip()
            tail.append(text)
            if "Parsed_showinfo" in text:
                m = _PTS_RE.search(text)
                if m:
                    pts_queue.put(float(m.group(1)))
    finally:
        pts_queue.put(_STDERR_EOF)


def stream_frames(
    source: str,
    *,
    fps: float = 2.0,
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
    width: int = 1920,
    height: int = 1080,
    hwaccel: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> Iterator[Frame]:
    """Stream raw BGR frames from a local video or YouTube URL via ffmpeg pipe."""
    resolved = resolve_stream_url(source) if is_remote_url(source) else source
    frame_bytes = width * height * 3
    end_s = None if duration_s is None else start_s + duration_s
    overshoot_tol_s = (0.5 / fps) + 1e-3 if fps > 0 else 0.5

    # Fast input seek first; if an unindexed long-GOP stream (e.g. MPEG-TS with 12s+
    # keyframes) jumps past start_s, retry with progressively wider pre-seek backoff (T-0161).
    pre_seek_candidates: list[Optional[float]] = [None]
    if start_s > 0:
        seen_seeks = {max(0.0, start_s - 5.0)}
        for backoff in (20.0, 60.0, None):
            cand = 0.0 if backoff is None else max(0.0, start_s - backoff)
            if cand not in seen_seeks:
                seen_seeks.add(cand)
                pre_seek_candidates.append(cand)

    for pre_seek_arg in pre_seek_candidates:
        effective_pre_seek = (
            (max(0.0, start_s - 5.0) if start_s > 0 else 0.0)
            if pre_seek_arg is None
            else max(0.0, pre_seek_arg)
        )
        cmd = build_ffmpeg_stream_cmd(
            resolved,
            fps=fps,
            start_s=start_s,
            duration_s=duration_s,
            width=width,
            height=height,
            hwaccel=hwaccel,
            pre_seek_s=pre_seek_arg,
        )
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=frame_bytes * 2,
        )
        assert proc.stdout is not None
        pts_queue: "queue.Queue[object]" = queue.Queue()
        tail: deque = deque(maxlen=40)
        reader = threading.Thread(target=_drain_stderr, args=(proc, pts_queue, tail), daemon=True)
        reader.start()
        exhausted = False
        overshot = False
        stderr_eof = False
        idx = 0
        try:
            while max_frames is None or idx < max_frames:
                raw = _read_exact(proc.stdout, frame_bytes)
                if raw is None:
                    exhausted = True
                    break
                # Wait for showinfo's real PTS (or stderr EOF) without a wall-clock timeout so CPU load
                # never fabricates timestamps or desynchronizes subsequent frames (T-0204).
                if not stderr_eof:
                    pts_item = pts_queue.get()
                    if pts_item is _STDERR_EOF:
                        stderr_eof = True
                        vod_time = start_s + idx / fps
                    else:
                        vod_time = float(pts_item)
                else:
                    vod_time = start_s + idx / fps
                if idx == 0 and effective_pre_seek > 0 and vod_time > start_s + overshoot_tol_s:
                    overshot = True
                    break
                if start_s > 0 and vod_time < start_s - 1e-3:
                    continue
                if end_s is not None and vod_time >= end_s - 1e-3:
                    break
                vod_time = max(0.0, vod_time)
                image = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                yield Frame(index=idx, vod_time_s=round(vod_time, 3), image_bgr=image)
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
            reader.join(timeout=3)
            if proc.stderr:
                proc.stderr.close()
            if exhausted:
                rc = proc.returncode if proc.returncode is not None else proc.wait(timeout=5)
                if rc != 0:
                    detail = "\n".join(list(tail)[-12:]) or "no stderr output"
                    raise VideoStreamError(f"ffmpeg exited {rc} on {source}: {detail}")

        if overshot or (exhausted and idx == 0 and effective_pre_seek > 0):
            continue
        return
