"""Layout auto-detection tests (T-0105): wrong broadcast must not match."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from draftvision.profiles import (
    detect_profile_from_frame,
    load_profile,
    load_profile_registry,
    region_season_undetermined,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MPL_FRAME = REPO_ROOT / "outputs" / "calibrate_mpl_s16" / "frame_2700s.png"
M6_FRAME = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_720s.png"


@pytest.mark.skipif(not MPL_FRAME.exists(), reason="MPL calibration frame not present")
def test_m6_only_registry_rejects_real_mpl_frame(tmp_path):
    m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    (tmp_path / "m6_world.yaml").write_text((REPO_ROOT / "profiles" / "m6_world.yaml").read_text())
    registry = load_profile_registry(tmp_path)
    frame = cv2.imread(str(MPL_FRAME))
    matched, scores = detect_profile_from_frame(frame, registry)
    assert matched is None
    assert scores and scores[0].profile_name == m6.name
    assert scores[0].score < 0.65


@pytest.mark.skipif(not MPL_FRAME.exists() or not M6_FRAME.exists(), reason="calibration frames not present")
def test_full_registry_picks_right_layout_per_frame():
    registry = load_profile_registry(REPO_ROOT / "profiles")
    mpl_frame = cv2.imread(str(MPL_FRAME))
    matched_mpl, _ = detect_profile_from_frame(mpl_frame, registry)
    assert matched_mpl is not None and matched_mpl.name.startswith("mpl_id_s16")
    m6_frame = cv2.imread(str(M6_FRAME))
    matched_m6, _ = detect_profile_from_frame(m6_frame, registry)
    assert matched_m6 is not None and matched_m6.name == "m6_world"


def test_duplicate_profile_names_raise(tmp_path):
    src = (REPO_ROOT / "profiles" / "m6_world.yaml").read_text()
    (tmp_path / "a.yaml").write_text(src)
    (tmp_path / "b.yaml").write_text(src)
    with pytest.raises(ValueError, match="Duplicate profile name"):
        load_profile_registry(tmp_path)


def test_identical_geometry_reports_region_season_undetermined():
    registry = load_profile_registry(REPO_ROOT / "profiles")
    s16 = registry["mpl_id_s16"]
    clone = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    object.__setattr__(clone, "name", "mpl_ph_s15")
    object.__setattr__(clone, "region", "PH")
    object.__setattr__(clone, "season", "S15")
    dup = {"mpl_id_s16": s16, "mpl_ph_s15": clone}
    assert region_season_undetermined(dup, s16) is True
    single = {"m6_world": registry["m6_world"]}
    assert region_season_undetermined(single, registry["m6_world"]) is False
