"""Download only the part of a long online video that holds one game (T-0334).

YouTube slows down one long read to little more than playback speed, which is what yt-dlp's own
`--download-sections` does. Its MP4 files start with an index (`sidx` box) from time to byte ranges, so the bytes
of a slice can be fetched directly in small pieces, at full speed.
"""

from __future__ import annotations

import http.client
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Tuple

HEAD_BYTES = 1 << 20
PIECE_BYTES = 10_000_000
PIECE_TRIES = 4

ReadRange = Callable[[int, int], bytes]


class NoIndexError(RuntimeError):
    """The file does not start with an index this module can read."""


def _boxes(data: bytes) -> Dict[bytes, Tuple[int, int]]:
    """Map each complete top-level MP4 box in `data` to its `(from, to)` bytes."""
    found: Dict[bytes, Tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos : pos + 8])
        if size < 8 or pos + size > len(data):
            break
        found.setdefault(kind, (pos, pos + size))
        pos += size
    return found


def segment_index(head: bytes) -> Tuple[int, List[Tuple[float, int, int]], float]:
    """Return the file header's length, `(start second, from byte, to byte)` per segment, and the video's end."""
    boxes = _boxes(head)
    if b"moov" not in boxes or b"sidx" not in boxes:
        raise NoIndexError("no index at the start of the file")
    at, end = boxes[b"sidx"]
    version = head[at + 8]
    timescale = struct.unpack(">I", head[at + 16 : at + 20])[0]
    layout = ">QQ" if version else ">II"
    first_time, first_offset = struct.unpack_from(layout, head, at + 20)
    pos = at + 20 + struct.calcsize(layout)
    count = struct.unpack(">H", head[pos + 2 : pos + 4])[0]
    pos += 4
    ticks, byte = first_time, end + first_offset
    segments: List[Tuple[float, int, int]] = []
    for _ in range(count):
        size, length, _sap = struct.unpack(">III", head[pos : pos + 12])
        if size >> 31:
            raise NoIndexError("the index points to further indexes")
        segments.append((ticks / timescale, byte, byte + size))
        ticks, byte, pos = ticks + length, byte + size, pos + 12
    return boxes[b"moov"][1], segments, ticks / timescale


def fetch_slice(read: ReadRange, window: Tuple[float, float], out: Path) -> float:
    """Write the header and the segments covering `window` to `out`; return the second the slice starts at."""
    head = read(0, HEAD_BYTES)
    header_len, segments, end_s = segment_index(head)
    if window[0] >= end_s:
        raise ValueError(f"the video ends before the game starts ({window[0]:.0f} s)")
    first = max((i for i, s in enumerate(segments) if s[0] <= window[0]), default=0)
    wanted = [s for s in segments[first:] if s[0] < window[1]]
    pos, stop = wanted[0][1], wanted[-1][2]
    with out.open("wb") as fh:
        fh.write(head[:header_len])
        while pos < stop:
            piece = read(pos, min(pos + PIECE_BYTES, stop))
            fh.write(piece)
            pos += len(piece)
    return wanted[0][0]


def http_reader(
    url: str, headers: Dict[str, str], *, wait: Callable[[float], None] = time.sleep, timeout_s: float = 60.0
) -> ReadRange:
    """Read byte ranges of `url`, retrying a broken connection a few times."""

    def _read(start: int, stop: int) -> bytes:
        for attempt in range(PIECE_TRIES):
            try:
                request = urllib.request.Request(url, headers={**headers, "Range": f"bytes={start}-{stop - 1}"})
                with urllib.request.urlopen(request, timeout=timeout_s) as reply:
                    if reply.status != 206:
                        raise NoIndexError("the server does not serve byte ranges")
                    data = bytes(reply.read())
                if data:
                    return data
            except (urllib.error.HTTPError, NoIndexError):
                raise
            except (OSError, http.client.HTTPException):
                if attempt == PIECE_TRIES - 1:
                    raise
            wait(2.0**attempt)
        raise OSError(f"connection reset: no data for bytes {start}-{stop}")

    return _read


def remux(raw: Path, out: Path) -> None:
    """Rewrite the joined pieces as a normal MP4 that starts at 0 and knows its own length."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(raw), "-c", "copy"]
    cmd += ["-avoid_negative_ts", "make_zero", "-f", "mp4", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg could not rewrite the slice: {done.stderr.strip()[-300:]}")
