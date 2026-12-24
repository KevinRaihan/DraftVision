"""T-0344: when a broadcast drops its own top bar for the client's plain one, the counters are read from that one."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from draftvision.ocr.hud import HUDReader
from draftvision.profiles import load_profile
from draftvision.scene import SceneDecision

LIVE = Path(__file__).resolve().parents[1] / "profiles" / "broadcasts" / "mpl_philippines_season_13_playoffs.yaml"
PLAIN = {"blue_kills": "14", "red_kills": "5", "blue_gold": "15.7k", "red_gold": "19.4k",
         "blue_turret": "2", "red_turret": "1", "blue_lord": "1", "red_lord": "0"}  # fmt: skip
OWN = {**PLAIN, "blue_turret": "3", "red_turret": "4", "blue_turtle": "2", "red_turtle": "1"}


def _read(monkeypatch, own, plain):
    reader = HUDReader(load_profile(LIVE), rapid_engine=object(), digit_matcher=object())
    shown = {"top_bar": own, "client_bar": plain}
    monkeypatch.setattr(reader, "_read_text", lambda _f, key, **_: (shown.get(reader._bar, {}).get(key), 0.99))
    decision = SceneDecision(
        frame_idx=0, vod_time_s=1.0, scene="live", is_valid=True, game_clock_s=392.0, clock_confidence=0.99,
        high_water_clock_s=392.0, reason="live",
    )  # fmt: skip
    r = reader.read_frame(np.zeros((1080, 1920, 3), np.uint8), decision)
    return (r.blue_kills, r.red_kills, r.blue_gold, r.red_gold), (r.blue_turrets, r.red_turrets), r.blue_turtles


@pytest.mark.parametrize(
    ("own", "plain", "counts", "turrets", "turtles"),
    [
        # The plain bar is on screen; the broadcast's own boxes catch only a cut 14.
        ({"blue_kills": "4"}, PLAIN, (14, 5, 15700, 19400), (2, 1), None),
        # One number of the plain bar is missing, or is itself the cut one: nothing is taken from it.
        ({"blue_kills": "14"}, {**PLAIN, "red_gold": None}, (14, None, None, None), (None, None), None),
        ({"blue_kills": "14"}, {**PLAIN, "blue_kills": "1"}, (14, None, None, None), (None, None), None),
        # The broadcast's own bar is on screen and only its gold wasn't read: its own towers and turtles count.
        ({**OWN, "red_gold": None}, PLAIN, (14, 5, 15700, 19400), (3, 4), 2),
    ],
)
def test_counters_come_from_the_bar_on_screen(monkeypatch, own, plain, counts, turrets, turtles):
    assert _read(monkeypatch, own, plain) == (counts, turrets, turtles)
