"""T-0331: players, heroes and teams of a video that shows neither draft nor end screens."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from tests.test_stream_slice import _live, _run

from draftvision import pipeline
from draftvision.detectors import minimap
from draftvision.detectors.spells import extract_slot_boxes
from draftvision.hud_slots import PanelRoster, _filter_ign_candidates
from draftvision.ocr.draft import team_from_top_bar_alone
from draftvision.ocr.engines import OCRBox
from draftvision.profiles import load_profile
from draftvision.schema import open_db

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "profiles" / "m6_world.yaml")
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


def test_capitals_do_not_split_the_name_vote():
    roster = PanelRoster()
    for name in ("RAVEN", "Raven", "raven", "Raven", "other", "other"):
        _look(roster, names={("blue", 0): [(name, 0.9 if name == "RAVEN" else 0.5)]})
    player = _one(roster)
    assert (player.ign, player.ign_confidence) == ("Raven", 0.6)  # the spelling seen most, all four votes counted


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


def test_a_level_label_is_never_a_name():
    texts = ["LV.4", "LV 13", "LY 11", "L.V. 13", "Lv.7.", "4/0/2", "Livia", "LV4X", "Lyn"]
    assert [t for t, _ in _filter_ign_candidates([OCRBox(t, 0.9, (0, 0, 1, 1)) for t in texts])] == ["Livia", "LV4X", "Lyn"]


@pytest.mark.parametrize("path", sorted((ROOT / "profiles").rglob("[!_]*.yaml")), ids=lambda p: p.stem)
def test_no_profile_cuts_the_player_names(path):
    """The client prints names from 6 px off the left edge and up to 6 px off the right edge of the picture.

    Until 2019 it printed them beside the faces, up to 185 px wide with the tag of the team.
    """
    profile = load_profile(str(path))
    blue = profile.get("hud_cards", "blue_strip").to_pixels(1920, 1080)
    red = profile.get("hud_cards", "red_strip").to_pixels(1920, 1080)
    border = profile.get("spatial", "minimap").to_pixels(1920, 1080)[0]  # a shrunken picture starts further in
    if path.stem in ("client_bar_2018_2019", "m1_world_championship_playoffs"):
        assert blue[0] <= 72 and blue[2] >= 255 and red[0] <= 1662 and red[2] >= 1848
        return
    assert blue[0] - border <= 6 and red[2] + border >= 1914


OLDEST, RED_SMALLER, TODAY = ((369, 82), (369, 82)), ((377, 89.5), (377, 82)), ((377, 89.5), (377, 89.5))


@pytest.mark.parametrize(
    ("name", "sides"),
    [
        ("client_bar_2018_2019", OLDEST),
        ("m1_world_championship_playoffs", OLDEST),
        ("client_bar_2020_2022", RED_SMALLER),
        ("m2_world_championship_group_stage", RED_SMALLER),
        ("mpl_philippines_season_9_playoffs", RED_SMALLER),
        ("mpl_malaysia_season_9_regular_season", RED_SMALLER),
        ("client_bar_2022_2024", TODAY),
        ("mpl_cambodia_season_11_playoffs", ((379, 91), (379, 91))),
    ],
)
def test_the_panel_rows_follow_the_game_client_of_the_time(name, sides):
    """The rows are where the ult pips of saved games are, given as the first row and the distance between rows."""
    cards = load_profile(str(ROOT / "profiles" / "broadcasts" / f"{name}.yaml")).groups["hud_cards"]
    for side, (first, apart) in zip(("blue", "red"), sides, strict=True):
        pips = extract_slot_boxes(cards[f"{side}_ult_pips"], 1920, 1080)
        faces = extract_slot_boxes(cards[f"{side}_portraits"], 1920, 1080)
        _, top, _, bottom = cards[f"{side}_strip"].to_pixels(1920, 1080)
        for row in range(5):
            pip = first + row * apart
            assert abs((pips[row][1] + pips[row][3]) / 2 - pip) <= 3
            assert 8 <= (faces[row][1] + faces[row][3]) / 2 - pip <= 26  # a face is a little below its pip
            name = pip if sides is OLDEST else pip - 19  # beside the face at first, above it later
            assert int((name - top) / ((bottom - top) / 5)) == row


def test_no_stage_is_given_two_game_clients():
    """These templates print the same bar, so a run couldn't tell which of them fits."""
    stages = [
        stage
        for path in (ROOT / "profiles" / "broadcasts").glob("client_bar_20[12][0-9]_*.yaml")
        for stage in yaml.safe_load(path.read_text())["stages"]
    ]
    assert len(stages) == len(set(stages)) == 47


def test_the_panels_are_watched_longer_only_while_someone_is_unsettled():
    names = {(s, i): [(f"{s}{'abcde'[i]}", 1.0)] for s in ("blue", "red") for i in range(5)}
    heroes = [{f"Hero{i}": 0.95} for i in range(10)]
    settled, no_hero, no_name = PanelRoster(), PanelRoster(), PanelRoster()
    for frame in range(1, PanelRoster.MAX_FRAMES_UNSETTLED + 1):
        assert settled.wants_more() is (frame <= PanelRoster.MAX_FRAMES)
        assert no_hero.wants_more() and no_name.wants_more()
        if frame <= PanelRoster.MAX_FRAMES:
            _look(settled, names=names, scores=heroes if frame <= 2 else [{}])
        _look(no_hero, names=names, scores=[*heroes[:9], {}] if frame <= 2 else [{}])
        _look(no_name, names={k: v for k, v in names.items() if k != ("red", 4)}, scores=heroes if frame <= 2 else [{}])
    assert not no_hero.wants_more() and not no_name.wants_more()


def test_the_pipeline_keeps_watching_an_unsettled_panel(tmp_path, monkeypatch):
    late = PanelRoster.MAX_FRAMES + 3
    seen = []

    def names(*_a, **_kw):
        seen.append(1)
        return {("blue", 0): [("Quillo", 1.0)]} if len(seen) > late else {}

    monkeypatch.setattr(pipeline, "extract_hud_card_igns", names)
    monkeypatch.setattr(pipeline, "read_top_bar_team_tags", lambda *_a, **_kw: (None, None))
    _run(tmp_path, monkeypatch, _live(5, 60), draft=True)
    conn = open_db(tmp_path / "out.db")
    assert [r[0] for r in conn.execute("SELECT ign FROM vod_players")] == ["Quillo"]
    conn.close()
