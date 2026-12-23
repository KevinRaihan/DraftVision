"""T-0179: a broadcast whose top bar no profile can read is named, and nothing of it is stored."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from draftvision import pipeline
from draftvision.batch import run_batch
from tests.test_stream_slice import _live, _run


@pytest.mark.parametrize(("live_frames", "unknown"), [(12, True), (3, False)])
def test_live_play_that_no_profile_matches_is_an_unknown_layout(tmp_path, monkeypatch, live_frames, unknown):
    seen = iter([True] * live_frames + [False] * 50)
    monkeypatch.setattr(
        pipeline, "detect_profile_from_frame", lambda *_a, **_kw: (None, [SimpleNamespace(has_minimap=next(seen))])
    )
    summary, _ = _run(tmp_path, monkeypatch, _live(5, 20), profile_path="auto")
    assert summary.error is not None and summary.unknown_layout is unknown


def test_a_profile_that_cannot_read_live_play_is_an_unknown_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_hud_reading_fits_layout", lambda _h: False)
    summary, _ = _run(tmp_path, monkeypatch, _live(5, 20))
    assert summary.unknown_layout is True


def test_a_video_without_live_play_is_not_an_unknown_layout(tmp_path, monkeypatch):
    summary, _ = _run(tmp_path, monkeypatch, [("desk",)] * 20)
    assert summary.error is not None and summary.unknown_layout is False


def test_batch_lists_unknown_layouts_by_stage_and_stores_nothing(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    rows = [{"match_id": m, "source": str(video), "tournament": s} for m, s in (("a", "Cup/1"), ("b", "Cup/1"), ("c", "Cup/2"))]
    (tmp_path / "list.json").write_text(json.dumps(rows))
    said = []

    def analyze(_path, *, match_id, db_path, **_kw):
        db_path.write_bytes(b"half a database")
        return SimpleNamespace(error="cannot read", incomplete=False, profile=None, unknown_layout=match_id != "c")

    result = run_batch(
        tmp_path / "list.json", tmp_path / "out", runner_fn=analyze, min_free_gb=0.0, on_progress=said.append
    )
    assert result.unknown_layouts == {"Cup/1": ["a", "b"]} and result.failed == 3
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["unknown_layouts"] == {"Cup/1": ["a", "b"]}
    assert [line.split("] ")[1] for line in said if "cannot read" in line] == [
        "UNKNOWN LAYOUT a: cannot read", "UNKNOWN LAYOUT b: cannot read", "FAILED c: cannot read",
    ]  # fmt: skip
    assert not [p for p in (tmp_path / "out" / "dbs").iterdir()]
