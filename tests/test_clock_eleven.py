"""T-0322: line readers take the two bars of an 11 for a single 1, so 11:25 came back as 1:25."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.ocr.engines import digits_before_colon
from draftvision.ocr.hud import HUDReader
from draftvision.profiles import load_profile

PROFILE = load_profile(str(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml"))


def _clock(minutes, *, touching=False, dots=(12, 21), dark_on_light=False, seconds=("bar", "block")):
    """A drawn clock: every 1 is a bar, every other digit a block, as only the shapes matter."""
    crop = np.zeros((34, 100, 3), np.uint8)
    x = 12
    for digit in minutes:
        width = 5 if digit == "1" else 13
        cv2.rectangle(crop, (x, 7), (x + width - 1, 27), (255, 255, 255), -1)
        x += width + (0 if touching else 3)
    if touching:
        cv2.rectangle(crop, (16, 7), (17, 27), (150, 150, 150), -1)  # a grey seam is all that parts them
    x += 3
    for y in dots:
        cv2.rectangle(crop, (x, y), (x + 3, y + 3), (255, 255, 255), -1)
    x += 8
    for kind in seconds:
        width = 5 if kind == "bar" else 13
        cv2.rectangle(crop, (x, 7), (x + width - 1, 27), (255, 255, 255), -1)
        x += width + 3
    return 255 - crop if dark_on_light else crop


@pytest.mark.parametrize("dark_on_light", [False, True])
def test_the_digits_left_of_the_colon_are_counted(dark_on_light):
    def count(minutes, **kw):
        return digits_before_colon(_clock(minutes, dark_on_light=dark_on_light, **kw))

    assert (count("11"), count("1"), count("12"), count("5")) == (2, 1, 2, 1)
    assert count("11", touching=True) == 2
    assert count("11", dots=()) is None and count("11", dots=(21,)) is None
    assert count("11", seconds=("bar",)) is None  # a clock always has two digits for the seconds
    assert digits_before_colon(np.zeros((0, 0, 3), np.uint8)) is None


class _Reader:
    """A line reader that sees one text in the clock as it is and another in the stretched clock."""

    def __init__(self, as_is, stretched=None):
        self.texts = (as_is, stretched)

    def read_line(self, crop):
        return (self.texts[crop.shape[1] > 100], 0.9)


@pytest.mark.parametrize(
    ("crop", "as_is", "stretched", "seconds"),
    [
        (_clock("11"), "1:25", None, 685.0),
        (_clock("11"), "I:25", None, 685.0),
        (_clock("1"), "1:25", "1:25", 85.0),  # some broadcasts print no leading zero
        (_clock("1"), "1:25", "11:25", 685.0),  # bars that touch
        (_clock("1"), "1:25", "11:35", 85.0),  # the two readings contradict each other
        (_clock("11"), "11:25", None, 685.0),
        (_clock("11"), "01:25", None, 85.0),
        (_clock("11"), "2:25", None, 145.0),
        (_clock("11"), "1:75", None, None),
    ],
)
def test_a_lost_bar_is_put_back(crop, as_is, stretched, seconds):
    reader = HUDReader(PROFILE, rapid_engine=_Reader(as_is, stretched))
    assert reader.read_clock(crop) == (seconds, 0.9 if seconds is not None else 0.0)
