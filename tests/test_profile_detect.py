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


@pytest.mark.local
def test_m6_only_registry_rejects_real_mpl_frame(tmp_path):
    from tests._local import require_local_paths

    require_local_paths(MPL_FRAME)
    m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    (tmp_path / "m6_world.yaml").write_text((REPO_ROOT / "profiles" / "m6_world.yaml").read_text())
    registry = load_profile_registry(tmp_path)
    frame = cv2.imread(str(MPL_FRAME))
    matched, scores = detect_profile_from_frame(frame, registry)
    assert matched is None
    assert scores and scores[0].profile_name == m6.name
    assert scores[0].score < 0.65


@pytest.mark.local
def test_full_registry_picks_right_layout_per_frame():
    from tests._local import require_local_paths

    require_local_paths(MPL_FRAME, M6_FRAME)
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


def test_t0147_shipped_profiles_report_region_season_undetermined_for_tied_layouts():
    """Shipped profiles that inherit identical top-bar geometry must flag region/season undetermined (T-0147)."""
    registry = load_profile_registry(REPO_ROOT / "profiles")
    # mpl_id_s15 and mpl_ph_s15 inherit mpl_id_s16's identical top_bar geometry.
    assert region_season_undetermined(registry, registry["mpl_id_s16"]) is True
    assert region_season_undetermined(registry, registry["mpl_id_s15"]) is True
    assert region_season_undetermined(registry, registry["mpl_ph_s15"]) is True
    # Explicit metadata disambiguates the tie.
    assert region_season_undetermined(registry, registry["mpl_id_s16"], region="ID", season="S16") is False
    # Unique geometries stay determined.
    assert region_season_undetermined(registry, registry["mpl_id_s16_gf"]) is False
    assert region_season_undetermined(registry, registry["m6_world"]) is False


@pytest.mark.local
def test_t0147_detect_profile_cli_reports_undetermined_on_shipped_profiles():
    """detect-profile CLI on real S16 frame returns null region/season and undetermined=True with shipped profiles."""
    import json
    import subprocess
    import sys
    from tests._local import require_local_paths

    require_local_paths(MPL_FRAME)

    proc = subprocess.run(
        [
            sys.executable, "-m", "draftvision.cli", "detect-profile",
            "--image", str(MPL_FRAME),
            "--profiles-dir", str(REPO_ROOT / "profiles"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["matched_profile"] == "mpl_id_s16"
    assert payload["region"] is None
    assert payload["season"] is None
    assert payload["region_season_undetermined"] is True
