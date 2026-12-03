from pathlib import Path

import numpy as np
import pytest

from draftvision.calibrate import render_roi_overlay, render_topbar_strip
from draftvision.profiles import ROI, load_profile

PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"


def test_mpl_profiles_load_and_convert_to_1080p_pixels():
    for fname in ("mpl_id_s15.yaml", "mpl_id_s16.yaml", "m6_world.yaml"):
        profile = load_profile(PROFILES_DIR / fname)
        assert profile.reference_resolution == (1920, 1080)
        x1, y1, x2, y2 = profile.get("top_bar", "game_clock").to_pixels(1920, 1080)
        assert (x1, y1, x2 - x1, y2 - y1) == (921, 7, 80, 40)
        mx1, my1, mx2, my2 = profile.get("spatial", "minimap").to_pixels(1920, 1080)
        assert (mx1, my1, mx2, my2) == (0, 0, 280, 280)


def test_roi_rejects_out_of_bounds_values():
    with pytest.raises(ValueError):
        ROI(0.9, 0.1, 0.2, 0.2)
    with pytest.raises(ValueError):
        ROI(-0.01, 0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        ROI(0.1, 0.1, 0.0, 0.1)


def test_overlay_and_topbar_strip_render_cleanly():
    profile = load_profile(PROFILES_DIR / "mpl_id_s16.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay = render_roi_overlay(frame, profile)
    assert overlay.shape == frame.shape
    assert int(overlay.sum()) > 0

    strip = render_topbar_strip(frame, profile, scale=2)
    assert strip.ndim == 3 and strip.shape[0] > 40 and strip.shape[1] > 500
