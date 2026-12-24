"""T-0322: finding a broadcast's top bar on live frames, and picking a profile by tournament stage."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from draftvision import autolayout, scene
from draftvision.autolayout import Proposal, _centred, find_layout, propose_top_bar, template_yaml
from draftvision.batch import run_batch
from draftvision.ocr import engines
from draftvision.ocr.engines import OCRBox, read_lone_digit
from draftvision.ocr.hud import HUDReader
from draftvision.profiles import load_profile, profiles_for_stage

ROOT = Path(__file__).resolve().parents[1]

# Where each number of a made-up bar is painted: centre x, centre y, width, height.
BAR = {
    "game_clock": (960, 30, 60, 22), "blue_gold": (760, 60, 60, 20), "red_gold": (1160, 60, 60, 20),
    "blue_kills": (880, 40, 34, 36), "red_kills": (1040, 40, 34, 36),
    "blue_turret": (690, 60, 10, 18), "blue_lord": (630, 60, 10, 18), "blue_turtle": (570, 60, 10, 18),
    "red_turret": (1230, 60, 10, 18), "red_lord": (1290, 60, 10, 18), "red_turtle": (1350, 60, 10, 18),
}  # fmt: skip
GAME = [
    {"game_clock": f"{2 + 2 * i:02d}:10", "blue_gold": f"{5 + 6 * i}.4k", "red_gold": f"{4 + 5 * i}.1k",
     "blue_kills": str(3 * i), "red_kills": str(2 * i), "blue_turret": str(i), "blue_lord": "0", "blue_turtle": "1",
     "red_turret": str(i // 2), "red_lord": str(i // 3), "red_turtle": "2"}
    for i in range(6)
]  # fmt: skip


class Painted:
    """Frames whose numbers are rectangles of a unique colour, and readers that know what each colour says."""

    def __init__(self, bar=BAR, games=(GAME,), unseen=()):
        self.texts: list[str] = []
        self.unseen = unseen
        self.frames = []
        for reading in (r for game in games for r in game):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            for name, text in reading.items():
                if name not in bar:
                    continue
                cx, cy, w, h = bar[name]
                self.texts.append(text)
                code = len(self.texts)
                frame[cy - h // 2 : cy + h // 2, cx - w // 2 : cx + w // 2] = (code % 256, code // 256, 1 + list(BAR).index(name))
            self.frames.append(frame)

    def _parts(self, crop):
        for code in np.unique(crop[crop[:, :, 2] > 0].reshape(-1, 3), axis=0):
            ys, xs = np.nonzero((crop == code).all(axis=2))
            yield self.texts[int(code[0]) + 256 * int(code[1]) - 1], list(BAR)[int(code[2]) - 1], xs, ys

    def read_boxes(self, crop, *, upscale=1.0):
        return [
            OCRBox(text, 1.0, (float(xs.min()), float(ys.min()), float(np.ptp(xs) + 1), float(np.ptp(ys) + 1)))
            for text, name, xs, ys in self._parts(crop)
            if name not in self.unseen
        ]

    def read_line(self, crop):
        """Reads a crop that holds whole numbers of one kind; a lone small digit is skipped, as real readers do."""
        parts = list(self._parts(crop))
        if len(parts) != 1:
            return (None, 0.0)
        text, name, xs, _ = parts[0]
        _, _, w, h = BAR[name]
        copies = len(xs) / (w * h)
        if copies not in (1.0, 3.0) or (copies == 1.0 and w <= 10):
            return (None, 0.0)
        return (text * int(copies), 1.0)


def _find(painted):
    return propose_top_bar(painted.frames, painted, painted.read_line)


def _off(found, bar=BAR):
    return {n: abs(x + w / 2 - bar[n][0]) for n, (x, _, w, _) in found.boxes.items()}


def test_every_number_of_the_bar_is_found():
    found = _find(Painted())
    assert found.missing == [] and found.frames == 6
    assert max(_off(found).values()) <= 8
    assert min(found.read_rate.values()) == 1.0


def test_a_second_game_may_start_from_zero_again():
    found = _find(Painted(games=(GAME[3:],) * 6))
    assert found.missing == [] and max(_off(found).values()) <= 8


def test_a_clock_printed_with_spaces_is_a_clock():
    spaced = [{**r, "game_clock": r["game_clock"].replace(":", " : ")} for r in GAME]
    found = _find(Painted(games=(spaced,)))
    assert found.missing == [] and _off(found)["game_clock"] <= 8


def test_a_number_that_goes_down_is_not_a_counter():
    wild = [{**r, "blue_turret": str(9 - i), "red_turret": str(9 - i)} for i, r in enumerate(GAME)]
    assert {"blue_turtle", "red_turtle"} <= set(_find(Painted(games=(wild,))).missing)


def test_a_bar_with_two_counters_gives_two():
    bar = {k: v for k, v in BAR.items() if not k.endswith("turtle")}
    found = _find(Painted(bar))
    assert found.missing == ["blue_turtle", "red_turtle"] and max(_off(found, bar).values()) <= 8


def test_kills_the_text_search_misses_are_found_by_scanning():
    found = _find(Painted(unseen=("blue_kills", "red_kills")))
    assert found.missing == [] and max(_off(found).values()) <= 8


def _printed(text, left):
    frame = np.full((1080, 1920, 3), 20, np.uint8)
    cv2.rectangle(frame, (729, 11), (737, 26), (255, 255, 255), -1)  # a small ornament above the number
    cv2.putText(frame, text, (left, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    return frame


@pytest.mark.parametrize(
    ("shown", "middle"),
    [
        ([("3", 740)] * 4, 754),  # one digit at the right edge of the box
        ([("3", 740)] * 4 + [("12", 712)] * 2, 740),  # two digits tell where the number's place is
        ([("3", 764)] * 4, 733),  # what stands outside the box is another number
        ([("3", 740)] * 2, 733),  # two frames are too few to move anything
    ],
)
def test_a_count_box_is_moved_onto_the_printed_digits(shown, middle):
    texts = iter([t for t, _ in shown])
    box = _centred((708, 10, 50, 60), [_printed(*s) for s in shown], lambda _crop: (next(texts), 0.99))
    assert abs(box[0] + box[2] / 2 - middle) <= 3 and box[1:] == (10, 50, 60)


def test_a_digit_that_only_reads_as_three_copies_moves_the_box_too():
    def read(crop):
        return ("333", 0.99) if crop.shape[1] == 150 else (None, 0.0)

    box = _centred((708, 10, 50, 60), [_printed("3", 740)] * 4, read)
    assert abs(box[0] + 25 - 754) <= 3


def test_only_the_kills_are_moved_onto_their_digits(monkeypatch):
    moved = []
    monkeypatch.setattr(autolayout, "_centred", lambda box, _frames, _read: moved.append(box) or box)
    found = _find(Painted())
    assert moved == [found.boxes["blue_kills"], found.boxes["red_kills"]]


def test_too_few_live_frames_propose_nothing():
    found = _find(Painted(games=(GAME[:2],)))
    assert found.boxes == {} and len(found.missing) == 11


@pytest.mark.parametrize(
    ("answer", "digit"), [("777", "7"), ("7 7 7", "7"), ("7", None), ("77", None), ("771", None), ("7777", None), (None, None)]
)
def test_a_lone_digit_needs_three_equal_copies(answer, digit):
    assert read_lone_digit(lambda _c: (answer, 0.9), np.zeros((20, 20, 3), np.uint8))[0] == digit


class _SkipsLoneDigits:
    """Reads a crop shown once as `once`, and three copies side by side as `thrice`."""

    def __init__(self, once, thrice, width):
        self.once, self.thrice, self.width = once, thrice, width

    def read_line(self, crop):
        return self.thrice if crop.shape[1] == 3 * self.width else self.once


@pytest.mark.parametrize(
    ("key", "once", "expected"),
    [
        ("blue_turret", (None, 0.0), "4"),  # skipped: read again as three copies
        ("blue_turret", ("4", 0.2), "4"),  # too unsure to use
        ("blue_turret", ("A", 0.9), "4"),  # not a number
        ("blue_turret", ("10", 0.9), "10"),  # a good reading is kept
        ("red_kills", (None, 0.0), "4"),
        ("game_clock", (None, 0.0), None),  # never a single digit
    ],
)
def test_only_an_unread_count_is_read_as_three_copies(key, once, expected):
    profile = load_profile(ROOT / "profiles" / "m6_world.yaml")
    x1, _, x2, _ = profile.get("top_bar", key).to_pixels(1920, 1080)
    reader = HUDReader(profile, rapid_engine=_SkipsLoneDigits(once, ("444", 0.9), x2 - x1))
    assert reader._read_text(np.zeros((1080, 1920, 3), np.uint8), key)[0] == expected


def test_only_live_frames_are_searched_and_the_text_reader_is_closed(tmp_path, monkeypatch):
    for i, light in enumerate((10, 200, 20, 210)):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.full((90, 160, 3), light, np.uint8))
    used = []

    class Reader:
        def __init__(self, **_kw):
            pass

        def read_boxes(self, crop, *, upscale=1.0):
            used.append(int(crop.mean()))
            return []

        def close(self):
            used.append("closed")

    monkeypatch.setattr(engines, "AppleVisionEngine", Reader)
    monkeypatch.setattr(engines, "RapidOCREngine", lambda: _SkipsLoneDigits((None, 0.0), (None, 0.0), 1))
    monkeypatch.setattr(scene, "detect_minimap_present", lambda frame, _p: frame.mean() < 100)
    assert find_layout([tmp_path]).boxes == {}
    assert used == [10, 20, "closed"]


def test_a_template_can_inherit_a_broadcast_with_measured_draft_screens(tmp_path):
    parent = {"name": "full", "rois": {"draft": {"blue_picks": [0.1, 0.1, 0.2, 0.2]}, "top_bar": {"game_clock": [0.1, 0.1, 0.1, 0.1]}}}
    (tmp_path / "full.yaml").write_text(yaml.safe_dump(parent))
    (tmp_path / "cup.yaml").write_text(template_yaml("cup", [], Proposal({"game_clock": (960, 0, 96, 54)}), parent="full.yaml"))
    profile = load_profile(tmp_path / "cup.yaml")
    assert "blue_picks" in profile.groups["draft"] and profile.get("top_bar", "game_clock").x == 0.5


def test_a_template_inherits_the_game_view_and_names_the_counters_as_told(tmp_path):
    (tmp_path / "_live.yaml").write_text((ROOT / "profiles/broadcasts/_live.yaml").read_text())
    boxes = {f"{s}_{c}": (100 * i, 10, 20, 20) for i, c in enumerate(("turret", "lord", "turtle"), 1) for s in ("blue", "red")}
    text = template_yaml("cup", ["Cup/Season 1"], Proposal(boxes), ("turtle", "lord", "turret"))
    (tmp_path / "cup.yaml").write_text(text)
    profile = load_profile(tmp_path / "cup.yaml")
    assert round(profile.get("top_bar", "blue_turtle").x * 1920) == 100
    assert round(profile.get("top_bar", "blue_turret").x * 1920) == 300
    assert round(profile.get("top_bar", "red_turtle").x * 1920) == 100
    text = template_yaml("cup", [], Proposal(boxes), ("turtle", "lord", "turret"), ("turret", "lord", "turtle"))
    (tmp_path / "left_to_right.yaml").write_text(text)
    other = load_profile(tmp_path / "left_to_right.yaml")
    assert round(other.get("top_bar", "blue_turtle").x * 1920) == 100
    assert round(other.get("top_bar", "red_turtle").x * 1920) == 300
    assert "minimap" in profile.groups["spatial"] and "blue_strip" in profile.groups["hud_cards"]
    assert "draft" not in profile.groups and "postgame" not in profile.groups
    for order in (("turret", "turret", "lord"), ("turret", "kills")):
        with pytest.raises(ValueError, match="order"):
            template_yaml("cup", [], Proposal(boxes), order)


def _profiles(root, **stages):
    (root / "broadcasts").mkdir(parents=True)
    for name, listed in stages.items():
        (root / "broadcasts" / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, "stages": listed}))
    return root


def test_a_stage_picks_its_profiles_exactly(tmp_path):
    root = _profiles(tmp_path / "p", one=["Cup/Season 1"], ten=["Cup/Season 10"])
    assert profiles_for_stage(root, "Cup/Season 1") == [root / "broadcasts" / "one.yaml"]
    assert profiles_for_stage(root, "Cup/Season 2") == []
    (root / "again.yaml").write_text(yaml.safe_dump({"name": "again", "stages": ["Cup/Season 1"]}))
    assert profiles_for_stage(root, "Cup/Season 1") == [root / "again.yaml", root / "broadcasts" / "one.yaml"]


def test_batch_reads_each_game_with_the_profile_of_its_stage(tmp_path):
    root = _profiles(tmp_path / "p", one=["Cup/Season 1", "Cup/Season 3"], two=["Cup/Season 3"])
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    rows = [
        {"match_id": "known", "source": str(video), "tournament": "Cup/Season 1"},
        {"match_id": "unknown", "source": str(video), "tournament": "Cup/Season 7"},
        {"match_id": "two_bars", "source": str(video), "tournament": "Cup/Season 3"},
        {"match_id": "told", "source": str(video), "tournament": "Cup/Season 1", "profile": "mine.yaml"},
    ]
    (tmp_path / "list.json").write_text(json.dumps(rows))
    used = {}

    def analyze(_path, *, profile_path, match_id, auto_profiles=(), **_kw):
        used[match_id] = (profile_path, *auto_profiles)
        raise RuntimeError("only the choice matters here")

    run_batch(tmp_path / "list.json", tmp_path / "out", profiles_dir=root, runner_fn=analyze, min_free_gb=0.0)
    one, two = (str(root / "broadcasts" / f"{name}.yaml") for name in ("one", "two"))
    assert used == {"known": (one,), "unknown": ("auto",), "two_bars": ("auto", one, two), "told": ("mine.yaml",)}


@pytest.mark.parametrize("path", sorted((ROOT / "profiles" / "broadcasts").glob("[!_]*.yaml")), ids=lambda p: p.stem)
def test_every_shipped_template_can_read_a_game(path):
    stages = yaml.safe_load(path.read_text())["stages"]
    assert stages and all(path in profiles_for_stage(ROOT / "profiles", stage) for stage in stages)
    bar = load_profile(path).groups["top_bar"]
    assert {"game_clock", "blue_gold", "red_gold", "blue_kills", "red_kills"} <= set(bar)
    for what in ("turret", "lord", "turtle"):
        assert (f"blue_{what}" in bar) == (f"red_{what}" in bar)
    for name, box in bar.items():
        centre = box.x + box.w / 2
        assert name == "game_clock" or (centre < 0.5) == name.startswith("blue_"), name
    numbers = [box for name, box in bar.items() if not name.endswith("team_tag")]
    for i, a in enumerate(numbers):
        for b in numbers[i + 1 :]:
            wide = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
            high = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
            assert wide <= 0 or high <= 0 or wide * high < 0.5 * min(a.w * a.h, b.w * b.h), "two numbers share a place"
