"""Deterministic ffmpeg raw frame streamer (zero temp JPEGs on disk)."""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import select
import subprocess
from collections import deque
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from draftvision.calibrate import is_remote_url, resolve_stream_url

logger = logging.getLogger(__name__)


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


_SHOWINFO_N_RE = re.compile(r"\bn:\s*([0-9]+)\b")
_PTS_RE = re.compile(r"pts_time:(-?[0-9]+(?:\.[0-9]+)?)")


def _consume_stderr_line(text: str, tail: deque, pts_deque: deque) -> None:
    tail.append(text)
    if "Parsed_showinfo" not in text:
        return
    nm = _SHOWINFO_N_RE.search(text)
    if nm:
        pm = _PTS_RE.search(text)
        pts_deque.append((int(nm.group(1)), float(pm.group(1)) if pm else None))


def _flush_stderr_lines(err_buf: bytearray, tail: deque, pts_deque: deque) -> None:
    while True:
        nl = err_buf.find(b"\n")
        if nl < 0:
            break
        line = bytes(err_buf[:nl]).decode("utf-8", "replace").rstrip("\r")
        del err_buf[: nl + 1]
        _consume_stderr_line(line, tail, pts_deque)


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
            bufsize=0,
        )
        assert proc.stdout is not None and proc.stderr is not None
        fd_out = proc.stdout.fileno()
        fd_err = proc.stderr.fileno()
        os.set_blocking(fd_err, False)
        err_buf = bytearray()
        pts_deque: deque[tuple[int, Optional[float]]] = deque()
        tail: deque[str] = deque(maxlen=40)
        stderr_eof_state = [False]
        exhausted = False
        overshot = False
        raw_idx = 0
        idx = 0

        def _drain_ready_stderr(
            _fd_err: int = fd_err,
            _err_buf: bytearray = err_buf,
            _tail: deque[str] = tail,
            _pts_deque: deque[tuple[int, Optional[float]]] = pts_deque,
            _eof: list[bool] = stderr_eof_state,
        ) -> None:
            while not _eof[0]:
                readable, _, _ = select.select([_fd_err], [], [], 0.0)
                if not readable:
                    break
                try:
                    chunk = os.read(_fd_err, 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    _eof[0] = True
                    if _err_buf:
                        _consume_stderr_line(
                            bytes(_err_buf).decode("utf-8", "replace").rstrip("\r\n"),
                            _tail,
                            _pts_deque,
                        )
                        _err_buf.clear()
                    break
                _err_buf.extend(chunk)
                _flush_stderr_lines(_err_buf, _tail, _pts_deque)

        def _read_raw_frame(
            _fd_out: int = fd_out,
            _fd_err: int = fd_err,
            _eof: list[bool] = stderr_eof_state,
        ) -> Optional[bytes]:
            chunks: list[bytes] = []
            remaining = frame_bytes
            while remaining > 0:
                watch = [_fd_out] if _eof[0] else [_fd_out, _fd_err]
                readable, _, _ = select.select(watch, [], [])
                if _fd_err in readable:
                    _drain_ready_stderr()
                if _fd_out in readable:
                    chunk = os.read(_fd_out, remaining)
                    if not chunk:
                        return None
                    chunks.append(chunk)
                    remaining -= len(chunk)
            return b"".join(chunks)

        try:
            while max_frames is None or idx < max_frames:
                raw = _read_raw_frame()
                if raw is None:
                    exhausted = True
                    break
                if not pts_deque:
                    msg = f"ffmpeg emitted frame {raw_idx} without a showinfo timestamp on {source}"
                    logger.error(msg)
                    raise VideoStreamError(msg)
                show_n, pts_val = pts_deque.popleft()
                if pts_val is None:
                    msg = f"ffmpeg showinfo frame {raw_idx} missing pts_time on {source}"
                    logger.error(msg)
                    raise VideoStreamError(msg)
                if show_n != raw_idx:
                    msg = (
                        f"ffmpeg showinfo timestamp out of step on {source}: "
                        f"expected frame {raw_idx}, got {show_n}"
                    )
                    logger.error(msg)
                    raise VideoStreamError(msg)
                raw_idx += 1
                vod_time = pts_val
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
            if exhausted:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                _drain_ready_stderr()
            elif proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
            if proc.stderr:
                proc.stderr.close()
            if exhausted:
                rc = proc.returncode
                if rc != 0:
                    detail = "\n".join(list(tail)[-12:]) or "no stderr output"
                    raise VideoStreamError(f"ffmpeg exited {rc} on {source}: {detail}")

        if overshot or (exhausted and idx == 0 and effective_pre_seek > 0):
            continue
        return
