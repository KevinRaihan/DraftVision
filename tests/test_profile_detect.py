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


def test_t0166_regular_season_title_ambiguous_without_picture():
    """Regular Season MPL ID S16 title cannot choose layout without the picture; GF title still matches (T-0166)."""
    from draftvision.profiles import select_profile_by_metadata

    registry = load_profile_registry(REPO_ROOT / "profiles")
    assert select_profile_by_metadata(registry, title="ONIC vs RRQ | Regular Season Week 6 | #MPLIDS16") is None
    assert select_profile_by_metadata(registry, title="MPL ID Season 16 Regular Season") is None
    assert select_profile_by_metadata(registry, title="MPL ID Season 16 Grand Finals").name == "mpl_id_s16_gf"

    # Once the picture narrows candidates to the older S16 geometry, title still resolves ID/S16.
    s16_sig = registry["mpl_id_s16"].top_bar_signature()
    same_sig = {p.name: p for p in registry.values() if p.top_bar_signature() == s16_sig}
    assert select_profile_by_metadata(same_sig, title="MPL ID Season 16 Regular Season").name == "mpl_id_s16"
    assert region_season_undetermined(registry, registry["mpl_id_s16"], title="MPL ID Season 16 Regular Season") is False


@pytest.mark.local
def test_t0166_picture_beats_regular_season_title_on_gf_layout_and_keeps_s16_on_s16_frame():
    """A GF-layout frame with a Regular Season title picks mpl_id_s16_gf; opposite S16 frame picks mpl_id_s16 (T-0166)."""
    from tests._local import require_local_paths

    gf_frame_path = REPO_ROOT / "outputs" / "mpl_s16_gf" / "gf_10200.png"
    require_local_paths(gf_frame_path, MPL_FRAME)
    registry = load_profile_registry(REPO_ROOT / "profiles")
    rs_title = "ONIC vs RRQ HOSHI | Regular Season Week 6 Day 3 | Game 1 | #MPLIDS16"

    gf_img = cv2.imread(str(gf_frame_path), cv2.IMREAD_COLOR)
    matched_gf, scores_gf = detect_profile_from_frame(gf_img, registry, title=rs_title)
    assert matched_gf is not None and matched_gf.name == "mpl_id_s16_gf"
    s16_score = next(s for s in scores_gf if s.profile_name == "mpl_id_s16")
    assert s16_score.clock_s is None and s16_score.score <= 0.40

    # Opposite case: older S16 layout frame with RS title still picks mpl_id_s16.
    mpl_img = cv2.imread(str(MPL_FRAME), cv2.IMREAD_COLOR)
    matched_s16, _ = detect_profile_from_frame(mpl_img, registry, title=rs_title)
    assert matched_s16 is not None and matched_s16.name == "mpl_id_s16"


@pytest.mark.local
def test_t0166_wrong_layout_on_known_clips_returns_error_and_stores_no_events(tmp_path):
    """Passing a wrong layout profile to analyze-match stops with a clear error and writes zero events (T-0166)."""
    import json
    import subprocess
    import sys
    from tests._local import require_local_paths

    m6_clip = REPO_ROOT / "outputs" / "clips" / "m6_g5_700_790.mp4"
    gf_clip = REPO_ROOT / "outputs" / "clips" / "mpl_s16_gf_10190_10250.mp4"
    require_local_paths(m6_clip, gf_clip)

    for label, clip, wrong_prof in (
        ("s16_on_m6", m6_clip, REPO_ROOT / "profiles" / "mpl_id_s16.yaml"),
        ("s16_on_gf", gf_clip, REPO_ROOT / "profiles" / "mpl_id_s16.yaml"),
    ):
        db = tmp_path / f"{label}.db"
        proc = subprocess.run(
            [
                sys.executable, "-m", "draftvision.cli", "analyze-match",
                "--vod", str(clip),
                "--profile", str(wrong_prof),
                "--db", str(db),
                "--match-id", label,
                "--fps", "1",
                "--duration", "20",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0, f"{label} should fail with wrong layout, got exit 0: {proc.stdout}"
        payload = json.loads(proc.stdout)
        assert payload["error"], f"{label} missing clear error message"
        assert payload["core_events"] == 0
        assert payload["spell_events"] == 0
        assert payload["item_purchases"] == 0
        assert payload["turret_events"] == 0
        assert not db.exists(), f"{label} should not write DB rows on layout mismatch"
