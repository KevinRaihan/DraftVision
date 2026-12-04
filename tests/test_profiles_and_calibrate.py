from pathlib import Path

import numpy as np
import pytest

from draftvision.calibrate import render_roi_overlay, render_topbar_strip
from draftvision.profiles import (
    ROI,
    load_profile,
    load_profile_registry,
    select_profile_by_metadata,
)

PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"


def test_mpl_profiles_load_and_convert_to_1080p_pixels():
    for fname in ("mpl_id_s15.yaml", "mpl_id_s16.yaml", "mpl_ph_s15.yaml", "m6_world.yaml"):
        profile = load_profile(PROFILES_DIR / fname)
        assert profile.reference_resolution == (1920, 1080)
        x1, y1, x2, y2 = profile.get("top_bar", "game_clock").to_pixels(1920, 1080)
        # T-0100: geometry is verified per broadcast, not pinned identical across profiles.
        assert 880 <= x1 <= 960 and 0 <= y1 <= 30 and 60 <= (x2 - x1) <= 100 and 30 <= (y2 - y1) <= 50
        mx1, my1, mx2, my2 = profile.get("spatial", "minimap").to_pixels(1920, 1080)
        assert (mx1, my1) == (0, 0) and 300 <= (mx2 - mx1) <= 360 and 300 <= (my2 - my1) <= 360
    # Overlays proving each ROI against a real 1080p frame of the right scene (T-0100).
    frame_evidence = {
        "m6_world": ("in_game", "roi_verify_m6_world_in_game.png"),
        "m6_world_draft": ("draft", "roi_verify_m6_world_draft.png"),
        "mpl_id_s16": ("in_game", "roi_verify_mpl_id_s16_in_game.png"),
        "mpl_id_s16_gf": ("in_game", "roi_verify_mpl_id_s16_gf_in_game.png"),
        "mpl_id_s16_gf_draft": ("draft", "roi_verify_mpl_id_s16_gf_draft.png"),
        "mpl_id_s16_gf_postgame": ("postgame", "roi_verify_mpl_id_s16_gf_postgame.png"),
    }
    out_dir = PROFILES_DIR.parent / "outputs"
    for key in ("m6_world", "mpl_id_s16", "mpl_id_s16_gf"):
        assert (out_dir / frame_evidence[key][1]).exists(), f"missing overlay {frame_evidence[key][1]}"


def test_profile_inheritance_and_metadata_selection(tmp_path: Path):
    registry = load_profile_registry(PROFILES_DIR)
    assert {"mpl_id_s16", "mpl_id_s15", "mpl_ph_s15", "m6_world"} <= set(registry)
    assert registry["mpl_id_s15"].inherits == "mpl_id_s16.yaml"
    assert registry["m6_world"].draft_layout == "bottom_dock"
    assert registry["mpl_id_s16"].draft_layout == "side_columns"

    assert select_profile_by_metadata(registry, competition="MPL", region="PH", season="S15").name == "mpl_ph_s15"
    assert select_profile_by_metadata(registry, title="M6 World Championship Grand Final Game 5").name == "m6_world"
    assert select_profile_by_metadata(registry, title="MPL ID Season 16 Grand Finals").name == "mpl_id_s16_gf"
    assert select_profile_by_metadata(registry, title="MPL ID Season 16 Regular Season").name == "mpl_id_s16"
    # Ambiguous competition without region/season returns None rather than guessing.
    assert select_profile_by_metadata(registry, competition="MPL") is None

    # Cyclic inheritance must be rejected at the boundary.
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("name: a\ninherits: b.yaml\n", encoding="utf-8")
    b.write_text("name: b\ninherits: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic"):
        load_profile(a)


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
