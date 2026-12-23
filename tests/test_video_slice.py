"""T-0334: fetching only the bytes of one game out of a long video."""

from __future__ import annotations

import http.client
import json
import struct
import subprocess
import urllib.error
from types import SimpleNamespace

import pytest

from draftvision import batch, video_slice
from draftvision.batch import download_slice, is_rate_limit_error, is_transient_download_error
from draftvision.video_slice import NoIndexError, fetch_slice, http_reader

SEGMENT_S = 5
SEGMENTS = 40  # 200 s


def _box(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _video(version=0, nested=False, gap=0, first_s=0) -> bytes:
    """A made-up MP4: header, index, then 40 segments of 5 s whose bytes are their own number."""
    header = _box(b"ftyp", b"test") + _box(b"moov", b"m" * 50)
    times = struct.pack(">QQ" if version else ">II", first_s * 1000, gap)
    refs = b"".join(
        struct.pack(">III", (100 + i) | (0x80000000 if nested else 0), SEGMENT_S * 1000, 0) for i in range(SEGMENTS)
    )
    index = _box(b"sidx", struct.pack(">B3xII", version, 1, 1000) + times + struct.pack(">HH", 0, SEGMENTS) + refs)
    return header + index + b"g" * gap + b"".join(bytes([i]) * (100 + i) for i in range(SEGMENTS))


def _reader(video, asked=None):
    def _read(start, stop):
        if asked is not None:
            asked.append((start, stop))
        return video[start:stop]

    return _read


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize("gap", [0, 7])
def test_only_the_segments_of_the_window_are_written(tmp_path, monkeypatch, version, gap):
    monkeypatch.setattr(video_slice, "PIECE_BYTES", 64)
    monkeypatch.setattr(video_slice, "HEAD_BYTES", 700)
    out = tmp_path / "g.mp4"
    asked = []
    start = fetch_slice(_reader(_video(version, gap=gap), asked), (52.0, 71.0), out)
    assert start == 50.0
    body = b"".join(bytes([i]) * (100 + i) for i in range(10, 15))
    assert out.read_bytes() == _box(b"ftyp", b"test") + _box(b"moov", b"m" * 50) + body
    assert all(b - a <= 64 for a, b in asked[1:])


def test_a_video_whose_clock_starts_late_is_cut_by_its_own_clock(tmp_path):
    out = tmp_path / "g.mp4"
    assert fetch_slice(_reader(_video(first_s=30)), (52.0, 71.0), out) == 50.0
    assert out.read_bytes().endswith(b"m" + b"".join(bytes([i]) * (100 + i) for i in range(4, 9)))


def test_an_answer_shorter_than_asked_is_continued_where_it_stopped(tmp_path):
    video, out = _video(), tmp_path / "g.mp4"
    whole = _reader(video)
    fetch_slice(lambda a, b: whole(a, b) if a == 0 else whole(a, min(b, a + 9)), (52.0, 71.0), out)
    assert out.read_bytes().endswith(b"".join(bytes([i]) * (100 + i) for i in range(10, 15)))


def test_an_index_longer_than_the_first_read_is_refused():
    with pytest.raises(NoIndexError):
        video_slice.segment_index(_video()[:200])


def test_a_window_past_the_end_stops_at_the_end_or_fails_when_nothing_is_left(tmp_path):
    out = tmp_path / "g.mp4"
    assert fetch_slice(_reader(_video()), (190.0, 900.0), out) == 190.0
    assert out.read_bytes().endswith(bytes([39]) * 139)
    with pytest.raises(ValueError, match="ends before the game starts"):
        fetch_slice(_reader(_video()), (200.0, 900.0), out)


@pytest.mark.parametrize("video", [b"\x1aE\xdf\xa3webm", _box(b"ftyp", b"x") + _box(b"moov", b"y"), _video(nested=True)])
def test_files_without_a_plain_index_are_refused(tmp_path, video):
    with pytest.raises(NoIndexError):
        fetch_slice(_reader(video), (10.0, 20.0), tmp_path / "g.mp4")


class _Reply:
    def __init__(self, data=b"abc", status=206):
        self.data, self.status = data, status

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def read(self):
        return self.data


def _urlopen(monkeypatch, outcomes):
    seen = []

    def _open(request, timeout):
        seen.append(request.get_header("Range"))
        got = outcomes.pop(0)
        if isinstance(got, Exception):
            raise got
        return got

    monkeypatch.setattr(video_slice.urllib.request, "urlopen", _open)
    return seen


def test_a_broken_connection_is_retried_and_a_refusal_is_not(monkeypatch):
    waits = []
    seen = _urlopen(monkeypatch, [ConnectionResetError("reset"), _Reply(b""), _Reply()])
    assert http_reader("https://example.invalid/v", {}, wait=waits.append)(10, 13) == b"abc"
    assert seen == ["bytes=10-12"] * 3 and waits == [1.0, 2.0]

    refusal = urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
    seen = _urlopen(monkeypatch, [refusal])
    with pytest.raises(urllib.error.HTTPError) as err:
        http_reader("https://example.invalid/v", {}, wait=waits.append)(10, 13)
    assert len(seen) == 1 and is_rate_limit_error(err.value)


def test_an_answer_cut_off_midway_is_retried_and_the_last_error_is_kept(monkeypatch):
    _urlopen(monkeypatch, [http.client.IncompleteRead(b"a"), _Reply()])
    assert http_reader("https://example.invalid/v", {}, wait=lambda _s: None)(10, 13) == b"abc"
    _urlopen(monkeypatch, [TimeoutError("first")] * 3 + [TimeoutError("the last one")])
    with pytest.raises(TimeoutError, match="the last one"):
        http_reader("https://example.invalid/v", {}, wait=lambda _s: None)(10, 13)


def test_a_connection_that_stays_down_ends_as_an_error_the_batch_retries(monkeypatch):
    _urlopen(monkeypatch, [_Reply(b"")] * 4)
    with pytest.raises(OSError) as err:
        http_reader("https://example.invalid/v", {}, wait=lambda _s: None)(0, 9)
    assert is_transient_download_error(err.value)


def test_a_server_that_ignores_ranges_is_refused(monkeypatch):
    _urlopen(monkeypatch, [_Reply(status=200)])
    with pytest.raises(NoIndexError):
        http_reader("https://example.invalid/v", {})(0, 9)


def _describe(monkeypatch, **more):
    info = json.dumps({"url": "https://example.invalid/file", "http_headers": {"A": "b"}, **more})
    monkeypatch.setattr(
        batch.subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=info, stderr="")
    )


def test_slice_download_returns_the_real_start_and_leaves_no_parts(tmp_path, monkeypatch):
    _describe(monkeypatch)
    monkeypatch.setattr(batch, "http_reader", lambda url, headers: _reader(_video()))
    monkeypatch.setattr(batch, "remux", lambda raw, out: out.write_bytes(raw.read_bytes()))
    path, start = download_slice("https://example.invalid/v", tmp_path, "g", (52.0, 71.0), yt_dlp_bin="yt-dlp")
    assert (path.name, start) == ("g.mp4", 50.0)
    assert [p.name for p in tmp_path.iterdir()] == ["g.mp4"]


@pytest.mark.parametrize(("available_at", "waited"), [(1006, 6.0), (990, 0.0), (None, 0.0)])
def test_the_wait_the_site_asks_for_is_kept(tmp_path, monkeypatch, available_at, waited):
    _describe(monkeypatch, available_at=available_at)
    calls = []

    def _open(url, headers):
        calls.append("read")
        return _reader(_video())

    monkeypatch.setattr(batch, "time", SimpleNamespace(time=lambda: 1000.0, sleep=calls.append))
    monkeypatch.setattr(batch, "http_reader", _open)
    monkeypatch.setattr(batch, "remux", lambda raw, out: out.write_bytes(raw.read_bytes()))
    download_slice("https://example.invalid/v", tmp_path, "g", (52.0, 71.0), yt_dlp_bin="yt-dlp")
    assert calls == [waited, "read"]


def test_a_video_without_an_index_takes_the_slow_route(tmp_path, monkeypatch):
    _describe(monkeypatch)
    monkeypatch.setattr(batch, "http_reader", lambda url, headers: _reader(b"\x1aE\xdf\xa3webm"))
    asked = []

    def _slow(url, folder, mid, *, window, **_kw):
        asked.append(window)
        return folder / f"{mid}.webm"

    monkeypatch.setattr(batch, "download_video_yt_dlp", _slow)
    path, start = download_slice("https://example.invalid/v", tmp_path, "g", (52.0, 71.0), yt_dlp_bin="yt-dlp")
    assert (path.name, start, asked) == ("g.webm", 52.0, [(52.0, 71.0)])


def test_remux_reports_what_ffmpeg_said(tmp_path, monkeypatch):
    monkeypatch.setattr(
        video_slice.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=1, stderr="moov atom not found")
    )
    with pytest.raises(RuntimeError, match="moov atom not found"):
        video_slice.remux(tmp_path / "a", tmp_path / "b")
