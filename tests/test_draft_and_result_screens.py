"""Draft screens found by their fixed colours, and the winner read off the result screen (T-0342)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.ocr.draft import (
    DraftResult,
    DraftSlot,
    aggregate_draft_sequence,
    drop_unconfirmed_names,
    names_enough_players,
    parse_draft_frame,
)
from draftvision.ocr.engines import OCRBox
from draftvision.ocr.result_screen import winner_after_play, winner_side_from_boxes
from draftvision.profiles import LayoutProfile, load_profile
from draftvision.scene import detect_draft_banner_heuristic

PROFILE = """
name: made_up_cup
draft_layout: bottom_dock
draft_card_style: vertical_hero
draft_red_label: right
draft_pick_min_score: 0.88
draft_ban_min_score: 0.62
draft_marks:
  - [0.02, 0.96, 10, 90, 240]
  - [0.95, 0.96, 230, 30, 40]
rois:
  spatial:
    minimap: [0.0, 0.0, 0.15, 0.27]
  draft:
    blue_team_name: [0.40, 0.90, 0.08, 0.08]
    red_team_name: [0.52, 0.90, 0.08, 0.08]
    blue_bans: [0.10, 0.65, 0.30, 0.08]
    red_bans: [0.60, 0.65, 0.30, 0.08]
    blue_picks: [0.00, 0.75, 0.40, 0.25]
    red_picks: [0.60, 0.75, 0.40, 0.25]
"""


@pytest.fixture()
def profile(tmp_path: Path) -> LayoutProfile:
    path = tmp_path / "made_up_cup.yaml"
    path.write_text(PROFILE, encoding="utf-8")
    return load_profile(path)


def _draft_frame() -> np.ndarray:
    frame = np.full((1080, 1920, 3), 120, np.uint8)
    frame[1020:, :768] = (240, 90, 10)
    frame[1020:, 1152:] = (40, 30, 230)
    return frame


def test_a_draft_screen_needs_every_fixed_colour(profile: LayoutProfile) -> None:
    frame = _draft_frame()
    assert detect_draft_banner_heuristic(frame, profile)
    frame[1020:, 1152:] = (240, 90, 10)
    assert not detect_draft_banner_heuristic(frame, profile)


class _Labels:
    """Reads a name only from a crop that holds white ink."""

    def read_crops_parallel(self, crops, *, max_workers=4, upscale=1.0):
        return {
            key: [OCRBox("Heroine", 0.9, (0, 0, 10, 10))] if "vhero" in key and (crop > 250).all(axis=2).any() else []
            for key, crop in crops.items()
        }


class _Resolver:
    def resolve_with_kind(self, text, **_):
        return ("Heroine", "exact", 1.0) if text == "Heroine" else (None, None, 0.0)

    def resolve(self, text, **_):
        return text


class _Matcher:
    """Every ban cell looks faintly like somebody; the first blue one surely does. So does the first pick."""

    def __init__(self) -> None:
        self.calls = self.picks = 0

    def match_ban(self, crop):
        self.calls += 1
        return (f"Hero{self.calls}", 0.9 if self.calls == 1 else 0.58)

    def match_splash(self, crop, **_):
        self.picks += 1
        return ("Splash", 0.95 if self.picks == 1 else 0.87)


def test_red_label_on_the_right_edge_and_faint_heroes_left_empty(profile: LayoutProfile) -> None:
    frame = _draft_frame()
    card_right = 1152 + round(768 / 5)
    cv2.rectangle(frame, (card_right - 20, 830), (card_right - 8, 900), (255, 255, 255), -1)
    draft = parse_draft_frame(frame, profile, _Resolver(), vision_engine=_Labels(), matcher=_Matcher())  # type: ignore[arg-type]
    assert [s.hero for s in draft.red_picks] == ["Heroine", None, None, None, None]
    assert [s.hero for s in draft.blue_picks] == ["Splash", None, None, None, None]
    assert list(draft.blue_bans) == ["Hero1", None, None, None, None]
    assert list(draft.red_bans) == [None] * 5


def _frame_with_names(names: list[str]) -> DraftResult:
    def slots(side: str, igns: list[str]) -> list[DraftSlot]:
        return [
            DraftSlot(side=side, slot=i, ign=n, hero=None, ign_confidence=0.9, hero_confidence=None)
            for i, n in enumerate(igns)
        ]

    return DraftResult(
        blue_team=None,
        red_team=None,
        blue_picks=slots("blue", names),
        red_picks=slots("red", ["Quill", "Rowan", "Sable", "Thorn", "Umber"]),
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
        fp_unordered=None,
    )


def test_names_that_change_cards_are_taken_from_the_last_order() -> None:
    before = _frame_with_names(["Alder", "Birch", "Cedar", "Dogwood", "Elmtree"])
    after = _frame_with_names(["Alder", "Elmtree", "Cedar", "Dogwood", "Birch"])
    merged = aggregate_draft_sequence([(1.0, before), (5.0, before), (9.0, before), (13.0, after)])
    assert [s.ign for s in merged.blue_picks] == ["Alder", "Elmtree", "Cedar", "Dogwood", "Birch"]


def test_a_screen_without_player_names_is_no_draft() -> None:
    draft = _frame_with_names(["Alder", "Birch", "Cedar", "Dogwood", "Elmtree"])
    assert names_enough_players(draft)
    wipe = replace(draft, blue_picks=[replace(s, ign=None) for s in draft.blue_picks],
                   red_picks=[replace(s, ign=None) for s in draft.red_picks])  # fmt: skip
    assert not names_enough_players(wipe)


def test_an_unsure_name_needs_a_second_reader() -> None:
    draft = _frame_with_names(["WMOIS", "Birch", "Cedar", "Dogwood", "Elmtree"])
    unsure = [replace(s, ign_confidence=0.5) if s.slot < 2 else s for s in draft.blue_picks]
    second = iter(["STOWM", "Birch"])
    crops = [np.zeros((20, 90, 3), np.uint8)] * 10
    kept = drop_unconfirmed_names(replace(draft, blue_picks=unsure), crops, lambda _crop: (next(second), 0.9))
    assert [s.ign for s in kept.blue_picks] == [None, "Birch", "Cedar", "Dogwood", "Elmtree"]
    assert [s.ign for s in kept.red_picks] == [s.ign for s in draft.red_picks]


def test_winner_needs_both_words_on_opposite_halves_after_play() -> None:
    won = OCRBox("16 VICTORY", 0.9, (200, 10, 200, 30))
    lost = OCRBox("DEFEAT", 0.9, (1500, 10, 120, 30))
    assert winner_side_from_boxes([won, lost], 1920) == "blue"
    assert winner_side_from_boxes([won], 1920) is None
    assert winner_side_from_boxes([won, OCRBox("DEFEAT", 0.9, (500, 10, 120, 30))], 1920) is None
    assert winner_after_play([(90.0, "red"), (120.0, "blue"), (126.0, "blue")], 100.0) == "blue"
    assert winner_after_play([(120.0, "blue"), (126.0, "red")], 100.0) is None
    assert winner_after_play([(900.0, "blue")], 100.0) is None
