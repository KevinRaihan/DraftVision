"""T-0335: cut footage shown after a game must never be stored as part of it."""

from __future__ import annotations

from dataclasses import replace

import pytest

from draftvision.ocr.hud import HUDFrameReading
from draftvision.ocr.smoother import footage_after_game_s

AWAY = [("away",)]


def _live(first_clock, n):
    return [("live", first_clock + i * 10.0) for i in range(n)]


def _frames(script):
    """One reading per entry: `("live", clock)` or anything else for a second without play."""
    return [
        HUDFrameReading(
            frame_idx=i, vod_time_s=i * 10.0, scene="IN_GAME" if e[0] == "live" else "REPLAY",
            is_valid=e[0] == "live", game_clock_s=e[1] if e[0] == "live" else None,
        )
        for i, e in enumerate(script)
    ]


def _cut(script, **kw):
    return footage_after_game_s(_frames(script), **kw)


GAME = _live(10, 40)  # play from 0:10 to 6:40, frames 0-39


def test_a_reel_that_skips_most_of_its_clock_is_cut_off():
    reel = _live(700, 2) + _live(900, 2) + _live(1300, 2)
    assert _cut(GAME + AWAY * 60 + reel) == 1000.0


def test_a_reel_with_its_own_breaks_is_cut_off_at_its_first_clip():
    assert _cut(GAME + AWAY * 60 + _live(900, 2) + AWAY * 60 + _live(700, 2) + _live(1200, 2)) == 1000.0


def test_one_clip_past_the_published_end_is_cut_off():
    script = GAME + AWAY * 60 + _live(700, 3)
    assert _cut(script, published_length_s=404.0) == 1000.0
    assert _cut(script) is None  # nothing in the clip itself gives it away


def test_a_clip_from_before_play_stopped_is_cut_off():
    assert _cut(GAME + AWAY * 60 + _live(200, 3), published_length_s=404.0) == 1000.0


@pytest.mark.parametrize("published", [None, 700.0])
def test_play_after_a_pause_is_kept(published):
    """The broadcast leaves a paused game for ten minutes and comes back a little further on."""
    assert _cut(GAME + AWAY * 60 + _live(430, 25), published_length_s=published) is None


def test_play_that_never_stopped_outlives_a_wrong_published_length():
    assert _cut(GAME + AWAY * 3 + _live(440, 10), published_length_s=405.0) is None


def test_play_without_a_break_is_never_cut():
    """The clock slows down on screen as the base falls; that is not a second piece of footage."""
    end = [("live", c) for c in (400, 402, 404, 405, 405)]
    assert _cut(GAME + end, published_length_s=400.0) is None


def test_the_last_seconds_seen_after_a_break_is_kept():
    """Half a second of video can turn the clock by a whole one; that is rounding, not a cut."""
    readings = [("live", 413), ("away",), *(("live", 414 + i // 2) for i in range(6))]
    seconds = (403.996, 404.0, 404.496, 404.996, 405.497, 405.997, 406.498, 406.998)
    end = [replace(f, vod_time_s=s) for f, s in zip(_frames(readings), seconds, strict=True)]
    assert footage_after_game_s([*_frames(GAME), *end]) is None


def test_one_misread_clock_does_not_end_the_game():
    rest = _live(430, 25)
    rest[12] = ("live", 5000)
    assert _cut(GAME + AWAY * 60 + rest) is None


def test_a_clip_too_far_ahead_for_the_time_that_passed_is_cut_off():
    assert _cut(GAME + AWAY * 2 + _live(600, 3), published_length_s=1000.0) == 420.0


def test_a_short_dropout_after_a_pause_does_not_end_the_game():
    assert _cut(GAME + AWAY * 60 + _live(430, 10) + _live(560, 10)) is None


def test_a_clip_shown_before_the_game_does_not_end_it():
    assert _cut(_live(405, 3) + AWAY * 20 + _live(10, 40), published_length_s=420.0) is None


def test_the_next_game_of_a_whole_broadcast_is_kept():
    frames = _frames(GAME + AWAY * 30 + _live(10, 30))
    for f in frames[70:]:
        object.__setattr__(f, "game_index", 1)
    assert footage_after_game_s(frames) is None
