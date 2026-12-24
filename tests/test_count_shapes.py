"""T-0322: a 0, and a 7 read as a 1, are told by their shape, and nothing else may pass for them."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision import autolayout
from draftvision.ocr import engines
from draftvision.ocr.engines import FixedFontDigitMatcher, read_double_one, read_lone_bar, read_lone_seven, read_lone_zero
from draftvision.ocr.hud import HUDReader
from draftvision.profiles import load_profile

ROOT = Path(__file__).resolve().parents[1]
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def _printed(text, width=60, x=16):
    """Digits as cv2 prints them, except the 0: its own is slashed, most broadcasts draw an open one."""
    crop = np.zeros((60, width, 3), np.uint8)
    for digit in text:
        if digit == "0":
            cv2.ellipse(crop, (x + 14, 31), (11, 16), 0, 0, 360, WHITE, 5, cv2.LINE_AA)
        else:
            cv2.putText(crop, digit, (x, 46), cv2.FONT_HERSHEY_DUPLEX, 1.4, WHITE, 4, cv2.LINE_AA)
        x += 30
    return crop


def _slot(crop=None, x=20):
    """The tall zero of many broadcasts: a block with a narrow slit."""
    crop = np.zeros((60, 60, 3), np.uint8) if crop is None else crop
    cv2.rectangle(crop, (x, 8), (x + 18, 52), WHITE, -1)
    cv2.rectangle(crop, (x + 8, 18), (x + 10, 42), BLACK, -1)
    return crop


def _blurred_slot():
    """The same zero on a small broadcast bar, where the slit is only a little darker than the digit."""
    crop = _slot()
    cv2.rectangle(crop, (28, 18), (30, 42), (170, 170, 170), -1)
    return crop


def _crossed_zero(foot=58):
    """The brushed zero of two broadcasts: a filled ring under a cross whose four ends stick out (T-0343)."""
    crop = np.zeros((60, 60, 3), np.uint8)
    cv2.ellipse(crop, (30, 30), (15, 16), 0, 0, 360, WHITE, -1, cv2.LINE_AA)
    cv2.line(crop, (13, foot), (47, 3), WHITE, 5, cv2.LINE_AA)
    cv2.line(crop, (15, 5), (45, foot), WHITE, 5, cv2.LINE_AA)
    for x in (25, 35):
        cv2.line(crop, (x - 2, 34), (x + 2, 27), BLACK, 2, cv2.LINE_AA)
    return crop


def _is_zero(crop):
    return read_lone_zero(crop)[0] == "0"


@pytest.mark.parametrize("dark_on_light", [False, True])
def test_only_a_zero_is_told_by_its_shape(dark_on_light):
    seen = [d for d in "0123456789" if _is_zero(255 - _printed(d) if dark_on_light else _printed(d))]
    assert seen == ["0"]
    for crop in (_slot(), _blurred_slot()):
        assert _is_zero(255 - crop if dark_on_light else crop)


def test_a_crossed_zero_is_a_zero_and_no_other_digit_is():
    assert _is_zero(_crossed_zero()) and _is_zero(_crossed_zero(foot=64))
    assert [d for d in "123456789" if engines._read_crossed_zero(_printed(d))[0] is not None] == []
    assert engines._read_crossed_zero(_crossed_zero() // 12 + 40)[0] is None


@pytest.mark.parametrize("number", ["10", "20", "30"])
def test_the_zero_of_a_larger_number_is_left_to_the_reader(number):
    assert not _is_zero(_printed(number, width=90))
    assert not _is_zero(_printed(number, width=90, x=-6))  # its first digit runs over the edge


def test_scraps_and_stripes_beside_a_zero_do_not_hide_it():
    crop = _slot()
    cv2.rectangle(crop, (50, 20), (59, 34), WHITE, -1)  # part of an icon
    cv2.line(crop, (8, 0), (8, 59), WHITE, 2)  # the frame of the box
    assert _is_zero(crop)


def test_a_zero_cut_off_by_the_box_is_not_told():
    assert not _is_zero(_slot(x=0)[:, 0:])
    assert not _is_zero(_slot()[:50])


def test_other_closed_shapes_are_not_zeros():
    wide = np.zeros((60, 90, 3), np.uint8)
    cv2.rectangle(wide, (10, 15), (80, 45), WHITE, 6)
    small = np.zeros((60, 60, 3), np.uint8)
    cv2.circle(small, (30, 30), 7, WHITE, 3)
    pinhole = np.zeros((60, 60, 3), np.uint8)
    cv2.rectangle(pinhole, (15, 10), (45, 50), WHITE, -1)
    cv2.rectangle(pinhole, (27, 27), (33, 33), BLACK, -1)
    lopsided = np.zeros((60, 60, 3), np.uint8)
    cv2.fillPoly(lopsided, [np.array([[30, 6], [54, 54], [6, 54]])], WHITE)
    cv2.rectangle(lopsided, (26, 20), (34, 42), BLACK, -1)
    aside, below, high, low = (np.zeros((60, 60, 3), np.uint8) for _ in range(4))
    for crop, holes in ((aside, [(24, 32)]), (below, [(29, 38)]), (high, [(21, 30), (29, 28), (37, 30)]),
                        (low, [(21, 28), (29, 30), (37, 28)])):
        cv2.rectangle(crop, (15, 8), (45, 52), WHITE, -1)
        for x, y in holes:
            cv2.rectangle(crop, (x - 1, y - 7), (x + 3, y + 7), BLACK, -1)
    assert [_is_zero(c) for c in (wide, small, pinhole, lopsided, aside, below, high, low)] == [False] * 8


def test_a_zero_wider_than_it_is_tall_is_told():
    crop = np.zeros((60, 80, 3), np.uint8)
    cv2.rectangle(crop, (18, 14), (62, 44), WHITE, 7)
    assert _is_zero(255 - crop)


def test_an_empty_crop_is_not_a_zero():
    assert read_lone_zero(np.zeros((0, 0, 3), np.uint8)) == (None, 0.0)


def test_likeness_is_the_confidence():
    even, leaning = _slot(), _slot()
    cv2.rectangle(leaning, (20, 8), (24, 13), BLACK, -1)
    assert 0.8 <= read_lone_zero(leaning)[1] < read_lone_zero(even)[1] <= 1.0


def _outline(*points):
    crop = np.zeros((60, 60, 3), np.uint8)
    cv2.fillPoly(crop, [np.array(points)], WHITE)
    return crop


SEVEN = _outline((18, 8), (42, 8), (42, 16), (30, 52), (21, 52), (32, 16), (18, 16))
SLANTED_SEVEN = _outline((27, 8), (44, 8), (42, 16), (25, 52), (18, 52), (33, 16), (25, 16))
ONES = {
    "with a flag": _outline((22, 8), (38, 8), (38, 52), (30, 52), (30, 16), (22, 16)),
    "with a flag and a base": _outline(
        (20, 8), (34, 8), (34, 46), (40, 46), (40, 52), (20, 52), (20, 46), (26, 46), (26, 14), (20, 14)
    ),
    "plain": _outline((26, 8), (34, 8), (34, 52), (26, 52)),
    "leaning, with a small flag": _outline((30, 8), (38, 8), (28, 52), (20, 52), (27, 18), (20, 18)),
}


def test_a_seven_is_told_from_every_kind_of_one():
    assert read_lone_seven(SEVEN) == ("7", pytest.approx(1.0, abs=0.1))
    assert read_lone_seven(SLANTED_SEVEN) == ("7", pytest.approx(1.0, abs=0.15))
    assert {name: read_lone_seven(one)[0] for name, one in ONES.items()} == dict.fromkeys(ONES)


class _Misreads:
    """A line reader that is sure every count is the same digit."""

    def __init__(self, digit="4"):
        self.digit = digit

    def read_line(self, _crop):
        return (self.digit, 0.99)


def _reader(digit="4"):
    profile = load_profile(str(ROOT / "profiles" / "broadcasts" / "m4_world_championship_knockout_stage.yaml"))
    return HUDReader(profile, rapid_engine=_Misreads(digit))


def _on_screen(reader, key, crop):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x1, y1, x2, y2 = reader.profile.groups["top_bar"][key].to_pixels(1920, 1080)
    frame[y1:y2, x1:x2] = cv2.resize(crop, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    return frame


def test_only_a_one_is_corrected_to_a_seven():
    one, other = _reader("1"), _reader("4")
    seven = _on_screen(one, "red_kills", SEVEN)
    assert one._read_text(seven, "red_kills")[0] == "7"
    assert other._read_text(seven, "red_kills")[0] == "4"
    assert one._read_text(_on_screen(one, "red_kills", ONES["with a flag"]), "red_kills")[0] == "1"


def test_a_remembered_one_does_not_pass_for_a_seven():
    reader = _reader("1")
    reader.tier1.read = lambda *_a: ("1", 0.99)
    assert reader._read_text(_on_screen(reader, "red_kills", SEVEN), "red_kills")[0] == "7"


def test_the_shape_overrules_the_reader_for_counts_only():
    reader = _reader()
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for key in ("blue_kills", "red_turret", "blue_gold"):
        x1, y1, x2, y2 = reader.profile.groups["top_bar"][key].to_pixels(1920, 1080)
        cv2.ellipse(frame, ((x1 + x2) // 2, (y1 + y2) // 2), ((y2 - y1) // 5, (y2 - y1) // 3), 0, 0, 360, WHITE, 3)
    assert [reader._read_text(frame, k)[0] for k in ("blue_kills", "red_turret", "blue_gold")] == ["0", "0", "4"]


def test_layout_search_counts_a_zero_the_reader_misses():
    frame = _slot()
    box = (0, 0, 60, 60)
    assert autolayout._count(frame, box, lambda _c: (None, 0.0)) == 0
    assert autolayout._reads("red_kills", frame, box, lambda _c: (None, 0.0))
    assert not autolayout._reads("red_gold", frame, box, lambda _c: (None, 0.0))


NAVY, TEAL = (70, 45, 20), (120, 115, 40)


def _light_bar(color, beside=False, cut=False):
    """A 3 as broadcasts print it in color on a small light bar, maybe with an icon beside it."""
    crop = np.full((30, 28, 3), 245, np.uint8)
    cv2.putText(crop, "3", (6, 23), cv2.FONT_HERSHEY_DUPLEX, 0.75, color, 2, cv2.LINE_AA)
    if beside:
        cv2.rectangle(crop, (25, 4), (27, 26), (60, 60, 60), -1)
    if cut:
        crop = crop[:, 8:]
    return crop


@pytest.mark.parametrize("color", [BLACK, NAVY, TEAL])
@pytest.mark.parametrize("beside", [False, True])
def test_a_digit_keeps_its_ink_whatever_its_color_and_the_icon_beside_it_goes(color, beside):
    cleaned = HUDReader._clean_light_counter_crop(_light_bar(color, beside))
    alone = cv2.cvtColor(_light_bar(color), cv2.COLOR_BGR2GRAY)
    ink = alone < 160
    assert (cleaned[:, :, 0][ink] == alone[ink]).all()
    assert (cleaned[:, 25:] == 245).all()


def test_colored_ink_is_still_dropped_when_no_digit_stands_alone():
    """Then it may be an icon as well as a digit."""
    assert (HUDReader._clean_light_counter_crop(_light_bar(TEAL, cut=True)) == 245).all()


def test_both_digits_of_a_larger_count_are_kept():
    crop = np.full((30, 44, 3), 245, np.uint8)
    cv2.putText(crop, "12", (6, 23), cv2.FONT_HERSHEY_DUPLEX, 0.75, BLACK, 1)
    cleaned = HUDReader._clean_light_counter_crop(crop)
    assert (cleaned[crop < 130] == crop[crop < 130]).all()


class _TwoViews:
    """A line reader that reads the enlarged crop and the crop as it is on its own terms."""

    def __init__(self, enlarged, as_is):
        self.views = (enlarged, as_is)

    def read_line(self, crop):
        return self.views[crop.shape[0] <= 64]


@pytest.mark.parametrize(
    "enlarged,as_is,expected",
    [
        (("3", 0.95), ("3", 0.95), "3"),
        (("3", 0.95), ("8", 0.95), None),
        (("3", 0.95), ("3", 0.80), None),
        (("3", 0.80), ("3", 0.95), None),
    ],
)
@pytest.mark.parametrize("light", [True, False])
def test_two_sure_views_that_agree_overrule_the_learned_digit(light, enlarged, as_is, expected):
    reader = _reader()
    reader.rapid = _TwoViews(enlarged, as_is)
    reader.tier1.verify = lambda *_a: False
    crop = _light_bar(BLACK)
    frame = _on_screen(reader, "red_turret", crop if light else 255 - crop)
    assert reader._read_text(frame, "red_turret")[0] == expected
    assert not reader.tier1._pending  # and nothing is learned from it


@pytest.mark.parametrize("dark_on_light", [False, True])
def test_only_a_plain_bar_is_told_as_a_one(dark_on_light):
    def told(crop):
        return read_lone_bar(255 - crop if dark_on_light else crop)[0]

    assert told(ONES["plain"]) == "1"
    assert [d for d in "0123456789" if told(_printed(d))] == []
    assert told(SEVEN) is None and told(SLANTED_SEVEN) is None
    assert told(_slot()) is None and told(_slot(x=2)) is None  # the slit of a tall zero is a bar too
    assert told(_outline((28, 8), (30, 8), (36, 52), (22, 52))) is None  # narrow, but no bar
    assert read_lone_bar(np.zeros((0, 0, 3), np.uint8)) == (None, 0.0)


@pytest.mark.parametrize(("unsure", "expected"), [(("I", 0.4), "1"), (("1", 0.4), "1"), (("4", 0.99), "4")])
def test_a_plain_bar_is_used_only_when_the_reader_is_unsure(unsure, expected):
    reader = _reader()
    reader.rapid = _TwoViews(unsure, unsure)
    assert reader._read_text(_on_screen(reader, "red_turret", ONES["plain"]), "red_turret")[0] == expected
    assert reader._read_text(_on_screen(reader, "blue_gold", ONES["plain"]), "blue_gold")[0] == unsure[0]


def _serif_ones(*, second=(20, 36), left=16, apart=20, touching=False):
    """Two 1s with a flag and a foot, the way serif numerals are printed."""
    crop = np.zeros((60, 60, 3), np.uint8)
    for x, (flag, stem) in ((left, (20, 36)), (left + apart, second)):
        cv2.rectangle(crop, (x, 14), (x + 6, 17), WHITE, -1)
        cv2.rectangle(crop, (x + 4, 14), (x + 8, flag + stem - 9), WHITE, -1)
        cv2.rectangle(crop, (x, flag + stem - 9), (x + 12, flag + stem - 6), WHITE, -1)
    if touching:
        crop[47:51, left + 13 : left + apart] = 150  # a grey seam is all that parts the feet
    return crop


@pytest.mark.parametrize("dark_on_light", [False, True])
def test_two_matching_ones_are_told_as_eleven(dark_on_light):
    def told(crop, text="II"):
        return read_double_one(255 - crop if dark_on_light else crop, text)[0]

    assert [told(_serif_ones(), text) for text in ("II", "I1", "l1", "||", "\u2161", "1 1", "11", "1")] == ["11"] * 8
    assert [told(_serif_ones(), text) for text in (None, "", "7", "111", "17", "O1", "\u2162")] == [None] * 7
    assert told(_serif_ones(touching=True)) == "11"
    assert told(_serif_ones(second=(20, 25))) is None  # one is shorter
    assert told(_serif_ones(left=0)) is None and told(_serif_ones(left=28)) is None  # cut by the edge
    assert told(_printed("77", width=90)) is None and told(_printed("17", width=90)) is None
    assert told(_printed("1")) is None and told(_printed("111", width=120)) is None
    sevens, unlike = np.zeros((60, 60, 3), np.uint8), np.zeros((60, 60, 3), np.uint8)
    for x in (12, 34):
        cv2.fillPoly(sevens, [np.array([(x, 12), (x + 15, 12), (x + 7, 46), (x + 2, 46), (x + 9, 17), (x, 17)])], WHITE)
    cv2.rectangle(unlike, (14, 14), (18, 46), WHITE, -1)
    cv2.rectangle(unlike, (30, 14), (46, 46), WHITE, -1)
    assert told(sevens) is None and told(unlike) is None
    half = _serif_ones()
    cv2.rectangle(half, (36, 14), (48, 50), WHITE, -1)  # as wide and tall as the 1 next to it, but no 1
    assert told(half) is None
    assert told(_printed("00", width=90)) is None
    assert read_double_one(np.zeros((0, 0, 3), np.uint8), "11") == (None, 0.0)


@pytest.mark.parametrize(("unsure", "expected"), [(("II", 0.4), "11"), (("11", 0.4), "11"), (("14", 0.99), "14"), (("4", 0.4), None)])
def test_two_ones_are_used_only_when_the_reader_is_unsure(unsure, expected):
    reader = _reader()
    reader.rapid = _TwoViews(unsure, unsure)
    crop = _serif_ones()
    assert reader._read_text(_on_screen(reader, "red_kills", crop), "red_kills")[0] == expected
    assert reader._read_text(_on_screen(reader, "blue_gold", crop), "blue_gold")[0] == unsure[0]


def test_two_ones_are_not_turned_down_by_the_learned_digits():
    """The memory takes two 1s whose feet touch for one digit."""
    reader = _reader()
    reader.rapid = _TwoViews(("II", 0.4), ("II", 0.4))
    reader.tier1.verify = lambda *_a: False
    frame = _on_screen(reader, "red_kills", _serif_ones())
    assert reader._read_text(frame, "red_kills")[0] == "11"
    assert not reader.tier1._pending


def test_each_counter_remembers_only_its_own_digits():
    """The same digit in another color or place looks different, and must not be turned down for that."""
    reader = _reader()
    keys = [f"{side}_{what}" for side in ("blue", "red") for what in ("kills", "turret", "turtle", "lord")]
    assert len({reader._font_bank_key(key) for key in keys}) == 8
    assert reader._font_bank_key("blue_gold") is None and reader._font_bank_key("game_clock") is None


def test_a_learned_plain_bar_is_known_again_when_its_edge_differs():
    """A filled box has no pattern, so comparing patterns turned down right reads of 1, 12 and 13."""

    def bar(width=5, height=24, *, soft=0, shape=None):
        crop = np.zeros((36, 40, 3), np.uint8)
        cv2.rectangle(crop, (12, 6), (11 + width, 5 + height), WHITE, -1)
        crop[6 : 6 + soft, 12] = 0  # a corner that the video blurs away
        if shape is not None:
            cv2.fillPoly(crop, [np.array(shape)], BLACK)
        return crop

    learned = FixedFontDigitMatcher()
    for t in (0.0, 4.0, 8.0):
        learned.learn("count", bar(soft=2), "1", confidence=0.99, field_key="count", vod_time_s=t)
    assert learned.has_template("count", "1")
    assert learned.verify("count", bar(), "1") and learned.verify("count", bar(soft=5), "1")
    assert not learned.verify("count", bar(width=14), "1")  # a filled block is no bar
    assert not learned.verify("count", bar(width=8, shape=[(12, 12), (16, 12), (16, 30), (12, 30)]), "1")  # nor is a 7

    flagged = FixedFontDigitMatcher()
    for t in (0.0, 4.0, 8.0):
        flagged.learn("count", _printed("7"), "7", confidence=0.99, field_key="count", vod_time_s=t)
    assert flagged.has_template("count", "7")
    assert not flagged.verify("count", bar(), "7")  # only a digit learned as a bar may come back as one
