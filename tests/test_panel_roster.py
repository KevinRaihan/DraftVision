"""T-0331: players, heroes and teams of a video that shows neither draft nor end screens."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.test_stream_slice import _live, _run

from draftvision import pipeline
from draftvision.detectors import minimap
from draftvision.hud_slots import PanelRoster
from draftvision.ocr.draft import team_from_top_bar_alone
from draftvision.profiles import load_profile
from draftvision.schema import open_db

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml")
FRAME = np.zeros((1080, 1920, 3), np.uint8)
NOBODY: dict = {}


class _Matcher:
    """Answers each panel in turn with the scores it was given."""

    def __init__(self, scores):
        self.scores = scores
        self.asked = 0

    def score_hud_portrait(self, _crop):
        self.asked += 1
        return self.scores[(self.asked - 1) % len(self.scores)]


@pytest.fixture(autouse=True)
def _everyone_alive(monkeypatch):
    monkeypatch.setattr(minimap, "inspect_hud_portraits", lambda *_a: (set(), {}))


def _look(roster, *, names=NOBODY, scores=None):
    roster.observe(FRAME, PROFILE, names=names, portrait_matcher=_Matcher(scores) if scores else None)


def _one(roster, side="blue", slot=0):
    return next(p for p in roster.players() if (p.side, p.slot) == (side, slot))


def test_a_name_needs_two_votes_and_more_than_half():
    roster = PanelRoster()
    _look(roster, names={("blue", 0): [("Quillo", 1.0), ("Lv 4", 1.0)], ("red", 3): [("Tamsin", 0.5)]})
    assert _one(roster).ign is None
    _look(roster, names={("blue", 0): [("Quillo", 0.5)], ("red", 3): [("Tamsln", 0.5)]})
    assert (_one(roster).ign, _one(roster).ign_confidence) == ("Quillo", 0.75)
    assert _one(roster, "red", 3).ign is None
    for text in ("Quilla", "Quilla"):
        _look(roster, names={("blue", 0): [(text, 1.0)]})
    assert _one(roster).ign is None  # two against two


@pytest.mark.parametrize(
    ("scores", "hero"),
    [
        ({"Morva": 0.90, "Sel": 0.70}, "Morva"),
        ({"Morva": 0.79, "Sel": 0.30}, None),  # looks like nobody in particular
        ({"Morva": 0.90, "Sel": 0.86}, None),  # looks like two heroes
        ({}, None),
    ],
)
def test_a_hero_needs_a_clear_match_in_two_frames(scores, hero):
    roster = PanelRoster()
    others = [{f"Hero{i}": 0.95} for i in range(1, 10)]
    _look(roster, scores=[scores, *others])
    assert all(p.hero is None for p in roster.players())
    _look(roster, scores=[scores, *others])
    assert _one(roster).hero == hero and _one(roster).hero_confidence == (0.9 if hero else None)
    assert _one(roster, "red", 4).hero == "Hero9"


def test_a_hero_claimed_by_two_panels_goes_to_neither():
    roster = PanelRoster()
    scores = [{"Morva": 0.9}, {"Morva": 0.95}, *({f"Hero{i}": 0.95} for i in range(8))]
    for _ in range(2):
        _look(roster, scores=scores)
    assert [p.hero for p in roster.players()][:3] == [None, None, "Hero0"]


def test_dead_and_settled_panels_are_not_matched_again(monkeypatch):
    monkeypatch.setattr(minimap, "inspect_hud_portraits", lambda *_a: ({("blue", 0)}, {}))
    roster, matcher = PanelRoster(), _Matcher([{f"Hero{i}": 0.95} for i in range(9)])
    for expected in (9, 18, 18):
        roster.observe(FRAME, PROFILE, names={}, portrait_matcher=matcher)
        assert matcher.asked == expected


def test_the_pipeline_stores_panel_players_when_there_is_no_draft(tmp_path, monkeypatch):
    names = {(s, i): [(f"{s}{'abcde'[i]}", 1.0)] for s in ("blue", "red") for i in range(5) if (s, i) != ("red", 2)}
    monkeypatch.setattr(pipeline, "extract_hud_card_igns", lambda *_a, **_kw: names)
    monkeypatch.setattr(pipeline, "read_top_bar_team_tags", lambda *_a, **_kw: (("KRL", 1.0), None))
    row, _ = _run(tmp_path, monkeypatch, _live(5, 20), draft=True)
    conn = open_db(tmp_path / "out.db")
    stored = [tuple(r) for r in conn.execute("SELECT side, slot, hud_slot, ign, ign_source FROM vod_players")]
    conn.close()
    assert sorted(stored) == sorted((s, i, i, v[0][0], "hud") for (s, i), v in names.items())
    assert (row["blue_team"], row["red_team"]) == ("KRL", None)


def test_players_already_known_from_a_draft_are_left_alone(tmp_path, monkeypatch):
    conn = open_db(tmp_path / "out.db")
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('cup_m1')")
    conn.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence) VALUES ('cup_m1', 'blue', 4, 'Quillo', 1)"
    )
    conn.commit()
    names = {("blue", 0): [("Quillo", 1.0)], ("blue", 1): [("Tamsin", 1.0)]}
    roster = PanelRoster()
    for _ in range(2):
        _look(roster, names=names)
    assert roster.save_to_db(conn, "cup_m1") == 0
    conn.close()
    monkeypatch.setattr(pipeline, "extract_hud_card_igns", lambda *_a, **_kw: names)
    monkeypatch.setattr(pipeline.PanelRoster, "observe", lambda *_a, **_kw: pytest.fail("the draft is known"))
    _run(tmp_path, monkeypatch, _live(5, 20), draft=True)


@pytest.mark.parametrize(
    ("reads", "team"),
    [
        (["KRL", "KRL", "Krl"], ("KRL", None, 0.9)),
        (["Team Krell"] * 3, (None, "Team Krell", 0.9)),
        (["KRL", "KRL"], (None, None, None)),
        (["KRL", "KRL", "KRL", "TMS", "TMS", "TMS"], (None, None, None)),
        ([], (None, None, None)),
    ],
)
def test_a_team_needs_three_agreeing_top_bars(reads, team):
    assert team_from_top_bar_alone([(r, 0.9) for r in reads]) == team
