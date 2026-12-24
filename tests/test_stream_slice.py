"""T-0334: one game read out of a long broadcast must never pick up its neighbours."""

from __future__ import annotations

import subprocess
from dataclasses import MISSING, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from draftvision import pipeline
from draftvision.batch import download_video_yt_dlp, run_batch
from draftvision.ocr.hud import HUDFrameReading
from draftvision.ocr.postgame_screens import scan_postgame_frames
from draftvision.pipeline import MatchAnalysisSummary
from draftvision.scene import SceneObservation, SceneStateMachine
from draftvision.schema import open_db
from draftvision.video import Frame

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP = 10.0


class _Vision:
    total_reads = 0
    empty_reads = 0

    def read_boxes(self, *_a, **_kw):
        return []

    def read_crops_parallel(self, crops, **_kw):
        return {k: [] for k in crops}


class _Reader:
    def __init__(self, *_a, **_kw):
        pass

    def read_clock(self, *_a, **_kw):
        return (None, 0.0)

    def read_frame(self, _img, dec):
        return HUDFrameReading(
            frame_idx=dec.frame_idx,
            vod_time_s=dec.vod_time_s,
            scene=dec.scene,
            is_valid=dec.is_valid,
            game_index=dec.game_index,
            game_clock_s=dec.game_clock_s,
            clock_confidence=dec.clock_confidence,
            kills_confidence=0.95,
            gold_confidence=0.95,
            **({"blue_gold": 10_000, "red_gold": 9_000, "blue_kills": 1, "red_kills": 0} if dec.is_valid else {}),
        )


def _run(tmp_path, monkeypatch, script, spells=False, draft=False, **kwargs):
    """Analyse a made-up broadcast. `script` holds one `("live", clock)`, `("draft",)` or `("results",)` per frame."""
    vod = tmp_path / "stream.mp4"
    vod.write_bytes(b"not a video")
    catalog = tmp_path / "catalog.json"
    catalog.write_text('{"heroes": [], "items": []}', encoding="utf-8")

    def _observe(_img, *_a, frame_idx, vod_time_s, **_kw):
        kind, *clock = script[frame_idx]
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=clock[0] if clock else None,
            clock_confidence=0.95 if clock else 0.0,
            has_minimap=kind == "live",
            has_draft_ui=kind == "draft",
            has_postgame_ui=kind == "results",
        )

    def _scan(_vod, profile, *, scan_fps, max_end_s, **kw):
        return scan_postgame_frames(iter(frames), profile, **kw)

    frames = [Frame(i, i * STEP, np.zeros((1080, 1920, 3), np.uint8)) for i in range(len(script))]
    monkeypatch.setattr(pipeline, "stream_frames", lambda *_a, **_kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _observe)
    monkeypatch.setattr(pipeline, "HUDReader", _Reader)
    monkeypatch.setattr(pipeline, "scan_postgame_window", _scan)
    monkeypatch.setattr(pipeline, "classify_postgame_frame", lambda *_a, **_kw: SimpleNamespace(screen_type="other"))
    db = tmp_path / "out.db"
    summary = pipeline.analyze_match(
        str(vod),
        db_path=db,
        match_id="cup_m1",
        fps=1 / STEP,
        catalog_path=catalog,
        heroes_dir=tmp_path,
        spells_dir=tmp_path,
        items_dir=tmp_path,
        enable_spells=spells,
        enable_items=False,
        enable_minimap=False,
        enable_draft=draft,
        vision_engine=_Vision(),
        **{"profile_path": str(REPO_ROOT / "profiles" / "m6_world.yaml"), **kwargs},
    )
    if summary.error is not None:
        return summary, []
    conn = open_db(db)
    row = conn.execute("SELECT * FROM vod_matches").fetchone()
    live = [
        tuple(r)
        for r in conn.execute(
            "SELECT vod_time_s, game_index FROM vod_hud_frames WHERE is_valid = 1 ORDER BY vod_time_s"
        )
    ]
    conn.close()
    return row, live


def _live(first_clock, n):
    return [("live", first_clock + i * STEP) for i in range(n)]


@pytest.mark.parametrize("between", [[("results",)] * 4 + [("draft",)] * 6, [("draft",)] * 10])
def test_the_end_of_the_previous_game_is_dropped(tmp_path, monkeypatch, between):
    script = _live(700, 8) + between + _live(5, 12)  # linked during the draft, at frame 14
    _, live = _run(tmp_path, monkeypatch, script, linked_at_s=140.0)
    assert live and all(t >= 180.0 and game == 0 for t, game in live)


def test_spell_casts_are_numbered_as_in_a_single_video(tmp_path, monkeypatch):
    """Casts are joined to HUD frames by game number, so the game after a dropped one must count as the first."""
    numbers = []

    class _Spells:
        def __init__(self, *_a, **_kw):
            self.game = 0

        def reset_game(self, *, game_index):
            self.game = game_index

        def process_frame(self, _img, *, scene, **_kw):
            if scene == "IN_GAME":
                numbers.append(self.game)
            return [], []

        def count_unresolved_cooldowns(self):
            return 0

    monkeypatch.setattr(pipeline, "MatchSpellTracker", _Spells)
    monkeypatch.setattr(pipeline, "SpellTemplateMatcher", lambda *_a: None)
    script = _live(700, 8) + [("draft",)] * 10 + _live(5, 12)
    _run(tmp_path, monkeypatch, script, spells=True, linked_at_s=140.0)
    assert set(numbers) == {0}


def test_play_that_carries_on_past_the_link_is_kept(tmp_path, monkeypatch):
    script = _live(5, 20) + [("results",)] * 4
    _, live = _run(tmp_path, monkeypatch, script, linked_at_s=60.0)
    assert min(t for t, _ in live) < 60.0 and max(t for t, _ in live) == 190.0


def test_results_shown_before_play_are_not_this_games(tmp_path, monkeypatch):
    def _parse(*_a, **_kw):
        return SimpleNamespace(marker="earlier game")

    saved = []
    monkeypatch.setattr(pipeline, "parse_postgame_frame", _parse)
    monkeypatch.setattr(pipeline, "count_postgame_core_values", lambda _r: 40)
    monkeypatch.setattr(pipeline, "save_postgame_to_db", lambda _c, _m, res, **_kw: saved.append(res))
    _run(tmp_path, monkeypatch, [("results",)] * 4 + [("draft",)] * 4 + _live(5, 12))
    assert saved == []


def test_match_row_names_the_published_video_and_where_the_slice_starts(tmp_path, monkeypatch):
    row, _ = _run(
        tmp_path, monkeypatch, _live(5, 12), source_url="https://example.invalid/stream", source_start_s=4700.0
    )
    assert (row["source_url"], row["source_start_s"]) == ("https://example.invalid/stream", 4700.0)


@pytest.mark.parametrize(("source_start_s", "state"), [(None, "not_shown"), (4700.0, None)])
def test_a_slice_never_claims_to_have_seen_the_end_of_the_broadcast(
    tmp_path, monkeypatch, source_start_s, state
):
    row, _ = _run(tmp_path, monkeypatch, _live(5, 12), source_start_s=source_start_s)
    assert row["pg_mvp_state"] == state


def _finished(db_path, match_id):
    conn = open_db(db_path)
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES (?, 'p')", (match_id,))
    conn.commit()
    conn.close()
    counts = {f.name: 0 for f in fields(MatchAnalysisSummary) if f.default is MISSING}
    return MatchAnalysisSummary(**{**counts, "match_id": match_id, "profile": "p"})


@pytest.mark.parametrize("prefetch", [False, True])
def test_batch_downloads_only_the_slice_of_a_streamed_game(tmp_path, prefetch):
    listed = tmp_path / "games.csv"
    listed.write_text(
        "match_id,source,start_s,next_start_s,duration_s\n"
        "a,https://example.invalid/one,,,\n"
        "b,https://example.invalid/two,5000,,900\n",
        encoding="utf-8",
    )
    asked, runs = [], {}

    def _save(folder, mid, window):
        asked.append((mid, window))
        out = Path(folder) / f"{mid}.mp4"
        out.write_bytes(b"v")
        return out

    def _analyze(vod, *, db_path, match_id, **kw):
        runs[match_id] = {k: kw.get(k) for k in ("source_url", "source_start_s", "linked_at_s", "start_s", "published_length_s")}
        return _finished(db_path, match_id)

    done = run_batch(listed, tmp_path / "out", runner_fn=_analyze, prefetch=prefetch,
                     downloader_fn=lambda _u, d, m: _save(d, m, None),
                     slice_downloader_fn=lambda _u, d, m, w: (_save(d, m, w), w[0] - 4.0),  # starts on a key frame
                     free_bytes_fn=lambda _p: 10**12)
    assert done.ok == 2
    assert asked == [("a", None), ("b", (4700.0, 8300.0))]
    assert runs["a"] == {
        "source_url": "https://example.invalid/one", "source_start_s": None, "linked_at_s": None, "start_s": None,
        "published_length_s": None,
    }
    assert runs["b"] == {
        "source_url": "https://example.invalid/two", "source_start_s": 4696.0, "linked_at_s": 304.0, "start_s": None,
        "published_length_s": 900.0,
    }


def test_batch_reads_only_the_window_of_a_local_broadcast(tmp_path):
    stream = tmp_path / "day.mp4"
    stream.write_bytes(b"v")
    listed = tmp_path / "games.csv"
    listed.write_text(f"match_id,source,start_s,duration_s\nb,{stream},5000,900\n", encoding="utf-8")
    runs = []

    def _analyze(vod, *, db_path, match_id, **kw):
        runs.append((vod, kw["start_s"], kw["duration_s"], kw["linked_at_s"], kw.get("source_start_s")))
        return _finished(db_path, match_id)

    run_batch(listed, tmp_path / "out", runner_fn=_analyze, free_bytes_fn=lambda _p: 10**12)
    assert runs == [(str(stream), 4700.0, 3600.0, 5000.0, None)]


def test_yt_dlp_is_asked_for_the_window_only_when_there_is_one(tmp_path, monkeypatch):
    seen = []

    def _fake(cmd, **_kw):
        seen.append(list(cmd))
        (tmp_path / "g.mp4").write_bytes(b"v")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake)
    download_video_yt_dlp("https://example.invalid/v", tmp_path, "g", yt_dlp_bin="yt-dlp", window=(4700.0, 6680.0))
    download_video_yt_dlp("https://example.invalid/v", tmp_path, "g", yt_dlp_bin="yt-dlp")
    assert seen[0][seen[0].index("--download-sections") + 1] == "*4700-6680"
    assert "--download-sections" not in seen[1]


@pytest.mark.parametrize("known", [{"linked_at_s": 10.0}, {"published_length_s": 200.0}])
def test_a_clip_shown_right_before_the_game_costs_only_a_few_frames(tmp_path, monkeypatch, known):
    """T-0322: three frames of an earlier game anchor the clock, and the opening of this one looks like a replay."""
    script = [("cut",)] * 3 + _live(617, 3) + [("cut",)] + _live(5, 20)
    _, live = _run(tmp_path, monkeypatch, script, **known)
    assert [t for t, _ in live] == [100.0 + i * STEP for i in range(17)]
    assert {game for _, game in live} == {0}


def test_a_long_look_at_another_game_is_not_taken_for_a_clip(tmp_path, monkeypatch):
    script = _live(600, 9) + [("draft",)] * 6 + _live(5, 12)
    _, live = _run(tmp_path, monkeypatch, script, published_length_s=200.0)
    assert {game for _, game in live} == {0, 1}


def test_a_single_video_of_unknown_length_keeps_both_games(tmp_path, monkeypatch):
    script = _live(617, 3) + [("cut",)] + _live(5, 20)
    _, live = _run(tmp_path, monkeypatch, script)
    assert {game for _, game in live} == {0, 1}


@pytest.mark.parametrize("clip,opening", [((200, 3), (5, 6)), ((617, 3), (200, 6)), ((617, 6), (5, 4)), ((617, 8), (5, 9))])
def test_a_few_earlier_frames_are_a_replay_unless_a_new_game_opens(clip, opening):
    """The clip must come from late in a game, and the opening from early in one and last longer than the clip."""
    fsm = SceneStateMachine()
    frames = [clip[0] + 4.0 * i for i in range(clip[1])] + [opening[0] + 4.0 * i for i in range(opening[1])]
    for i, clock in enumerate(frames):
        seen = SceneObservation(i, 4.0 * i, clock_s=float(clock), clock_confidence=0.95, has_minimap=True)
        last = fsm.step(seen)
    assert last.game_index == 0 and not last.is_valid


def test_a_new_game_needs_ten_seconds_of_opening():
    fsm = SceneStateMachine()
    for i, clock in enumerate([617, 618, 619, 5, 6, 7, 8, 9]):
        seen = SceneObservation(i, float(i), clock_s=float(clock), clock_confidence=0.95, has_minimap=True)
        last = fsm.step(seen)
    assert last.game_index == 0 and not last.is_valid
