"""T-0319: official games are matched to their broadcast links offline (made-up leagues, teams and video ids)."""

from __future__ import annotations

import json
import sqlite3

import pytest

from draftvision.batch import load_match_list, slice_window
from draftvision.game_list import build_game_list, page_links, parse_video_link, summarize_game_list, write_game_list

A, B, C, D, E, F = ("aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc", "ddddddddddd", "eeeeeeeeeee", "f-f_fffffff")


def _map(vod: str = "", extra: str = "") -> str:
    return "{{Map|vod=" + vod + "|t1h1=x " + extra + "}}"


def _match(*maps: str, vod: str = "") -> str:
    body = "".join(f"|map{i}={m}" for i, m in enumerate(maps, start=1))
    return "{{Match|opponent1={{TeamOpponent|Zorvex}}" + (f"|vod={vod}" if vod else "") + body + "}}"


def _setup(tmp_path, content, games, *, page_rev=5):
    """`games`: (match number, game number, tier, duration) rows of one page."""
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "p.json").write_text(json.dumps({"title": "Krell Cup/2", "revid": page_rev, "content": content}))
    db = tmp_path / "official.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE game (game_key, source_page, source_revid, series_id, game_number, tournament, tier, date, "
        "duration_seconds, team1, team2)"
    )
    for match_no, game_no, tier, duration in games:
        series = f"Krell Cup/2#M{match_no}"
        conn.execute(
            "INSERT INTO game VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (f"{series}#G{game_no}", "Krell Cup/2", 5, series, game_no, "Krell Cup/2", tier, "2031-01-01", duration, "Zorvex", None),
        )
    conn.commit()
    conn.close()
    return db, pages


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (f"https://youtu.be/{A}?si=xYz", (A, None)),
        (f"https://youtu.be//{A}&t=90", (A, 90)),
        (f"https://www.youtube.com/watch?v={F}&t=1h2m3s", (F, 3723)),
        (f"https://www.youtube.com/watch?app=desktop&v={A}&t=75s", (A, 75)),
        (f"https://www.youtube.com/live/{A}?si=t&t=12m", (A, 720)),
        (f"https://youtu.be/{A}?t=28x", (A, None)),
        (f"https://youtu.be/{A}zz", (None, None)),
        ("https://video.example/watch/123?t=5", (None, None)),
    ],
)
def test_parse_video_link(url, expected):
    assert parse_video_link(url) == expected


def test_page_links_count_matches_and_games_like_the_database():
    """Look-alike template names don't shift the numbering, and a commented-out link is not a link."""
    content = (
        "{{MatchSection|Day 1}}{{Matchlist|id=1}}"
        + _match(_map(f"https://youtu.be/{A}"), f"{{{{Map|t1h1=x<!--|vod=https://youtu.be/{D}-->}}}}")
        + _match(_map(), _map(f"https://youtu.be/{B}"), vod=f"https://youtu.be/{C}")
    )
    assert page_links(content) == {
        (1, 1): (f"https://youtu.be/{A}", False),
        (1, 2): ("", False),
        (2, 1): (f"https://youtu.be/{C}", True),
        (2, 2): (f"https://youtu.be/{B}", False),
    }


def test_every_game_gets_one_status(tmp_path):
    yt = "https://youtu.be/"
    content = (
        _match(_map(yt + A), _map(), _map("https://video.example/9"))
        + _match(_map(f"{yt}{B}?t=100"), _map(f"{yt}{B}?t=2000"), _map(f"{yt}{B}?t=2500"))
        + _match(_map(yt + C), _map(yt + C), vod="")
        + _match(_map(f"{yt}{D}?t=50"), _map(f"{yt}{D}?t=50"))
        + _match(_map(), vod=yt + E)
    )
    games = [(1, 1, 1, 900), (1, 2, 1, 900), (1, 3, 1, 900), (2, 1, 1, 900), (2, 2, 1, 900), (2, 3, 1, 900)]
    games += [(3, 1, 1, None), (3, 2, 1, None), (4, 1, 1, None), (4, 2, 1, None), (5, 1, 1, None), (6, 1, 1, None)]
    db, pages = _setup(tmp_path, content, games)
    got = build_game_list(db, pages)
    assert [(g.game_key.split("#", 1)[1], g.status) for g in got] == [
        ("M1#G1", "single_video"),
        ("M1#G2", "no_link"),
        ("M1#G3", "other_site"),
        ("M2#G1", "timed_stream"),
        ("M2#G2", "time_conflict"),  # 500 s until the next game, but this one lasted 900 s
        ("M2#G3", "timed_stream"),
        ("M3#G1", "shared_no_time"),
        ("M3#G2", "shared_no_time"),
        ("M4#G1", "shared_no_time"),
        ("M4#G2", "shared_no_time"),
        ("M5#G1", "match_link_only"),
        ("M6#G1", "page_missing_or_changed"),
    ]
    assert [(g.start_s, g.next_start_s) for g in got[3:6]] == [(100, 2000), (2000, 2500), (2500, None)]
    summary = summarize_game_list(got)
    assert (summary["games"], summary["playable"], summary["duplicate_match_ids"]) == (12, 3, 0)


def test_changed_page_is_never_joined_by_position(tmp_path):
    db, pages = _setup(tmp_path, _match(_map(f"https://youtu.be/{A}")), [(1, 1, 1, None)], page_rev=6)
    (game,) = build_game_list(db, pages)
    assert (game.status, game.source) == ("page_missing_or_changed", None)


def test_other_tiers_are_left_out_but_still_count_as_sharing_a_video(tmp_path):
    link = f"https://youtu.be/{A}"
    db, pages = _setup(tmp_path, _match(_map(link)) + _match(_map(link)), [(1, 1, 2, None), (2, 1, 4, None)])
    (game,) = build_game_list(db, pages, tiers=(2,))
    assert (game.tier, game.status) == (2, "shared_no_time")


def test_batch_reads_single_videos_whole_and_streamed_games_as_a_slice(tmp_path):
    content = _match(_map(f"https://youtu.be/{A}")) + _match(
        _map(f"https://youtu.be/{B}?t=700"), _map(f"https://youtu.be/{B}?t=2500")
    )
    db, pages = _setup(tmp_path, content, [(1, 1, 1, 900), (2, 1, 1, 900), (2, 2, 1, None)])
    listed = write_game_list(build_game_list(db, pages), tmp_path / "out" / "games.csv")
    single, first, last = load_match_list(listed)
    assert (single.match_id, single.source, single.profile, single.window) == (
        "Krell_Cup_2_M1_G1", f"https://www.youtube.com/watch?v={A}", "auto", None,
    )
    assert first.window == (400.0, 2500.0)  # 5 min of lead, a 15 min game, and slack up to the next start
    assert last.window == (2200.0, 7300.0)  # length unknown: room for the longest games


@pytest.mark.parametrize(
    ("start", "following", "length", "expected"),
    [
        (100.0, None, 900.0, (0.0, 3400.0)),  # never before the video starts
        (5000.0, 6200.0, 900.0, (4700.0, 6200.0)),  # never past the next game's start time
        (5000.0, 9000.0, 900.0, (4700.0, 8300.0)),
    ],
)
def test_slice_window_stays_inside_its_game(start, following, length, expected):
    assert slice_window(start, following, length) == expected
