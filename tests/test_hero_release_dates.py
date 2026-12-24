"""T-0338: a hero that came out after the game is never matched, and the older clients need a surer match."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from tests.test_panel_roster import FRAME, PROFILE, _Matcher, _one

from draftvision import batch
from draftvision.catalog import releases
from draftvision.detectors import minimap
from draftvision.hud_slots import PanelRoster
from draftvision.ocr.draft import HeroResolver, PortraitTemplateMatcher
from draftvision.profiles import load_profile

BROADCASTS = Path(__file__).resolve().parents[1] / "profiles" / "broadcasts"


def test_a_hero_is_ruled_out_only_well_before_its_first_game(monkeypatch):
    monkeypatch.setattr(releases, "FIRST_OFFICIAL_GAME", {"Morva": "2024-07-18"})
    assert releases.heroes_not_out_yet("2021-05-02 18:00") == {"Morva"}
    assert releases.heroes_not_out_yet("2024-04-18") == {"Morva"}
    assert releases.heroes_not_out_yet("2024-04-19") == releases.heroes_not_out_yet(None) == frozenset()


def test_a_ruled_out_hero_is_never_matched(tmp_path):
    rng = np.random.default_rng(1)
    for folder in ("heroes", "heroes_square", "heroes_chead"):
        (tmp_path / folder).mkdir()
        for name in ("morva", "sel"):
            art = cv2.resize(rng.integers(0, 255, (8, 8, 3), np.uint8), (96, 96), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(tmp_path / folder / f"{name}.png"), art)
    face = cv2.imread(str(tmp_path / "heroes" / "morva.png"))
    resolver = HeroResolver(["Morva", "Sel"])
    assert "Morva" in PortraitTemplateMatcher(tmp_path / "heroes", resolver).score_hud_portrait(face)
    without = PortraitTemplateMatcher(tmp_path / "heroes", resolver, without={"Morva"})
    assert "Morva" not in without.score_hud_portrait(face)
    assert without.match(face, min_score=-1, min_margin=-2)[0] != "Morva"


def test_the_batch_passes_on_the_date_of_the_game(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    listed = tmp_path / "list.csv"
    listed.write_text(f"match_id,source,date\na,{tmp_path / 'a.mp4'},2021-05-02 18:00\n", encoding="utf-8")
    seen = []

    def analyze(_vod, **kw):
        seen.append(kw["played_on"])
        raise RuntimeError("enough")

    batch.run_batch(listed, out_dir=tmp_path / "out", runner_fn=analyze)
    assert seen == ["2021-05-02 18:00"]


@pytest.mark.parametrize(("name", "hero"), [("_live_2018_2019", None), ("_live_2020_2022", None), ("_live", "Morva")])
def test_the_older_clients_need_a_surer_match(monkeypatch, name, hero):
    monkeypatch.setattr(minimap, "inspect_hud_portraits", lambda *_a: (set(), {}))
    client, roster = load_profile(BROADCASTS / f"{name}.yaml"), PanelRoster()
    for score in (0.83, 0.83):
        roster.observe(FRAME, client, names={}, portrait_matcher=_Matcher([{"Morva": score}, *[{}] * 9]))
    assert PROFILE.panel_hero_min_score is None
    assert _one(roster).hero == hero
