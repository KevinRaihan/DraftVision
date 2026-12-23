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


def _make_score_stub(profile_name: str, score: float):
    from draftvision.profiles import ProfileMatchScore

    return ProfileMatchScore(
        profile_name=profile_name,
        competition="TEST",
        region="ZZ",
        season="S1",
        score=score,
        has_minimap=True,
        clock_s=120.0 if score >= 0.65 else None,
        blue_gold=15000 if score >= 0.65 else None,
        red_gold=14800 if score >= 0.65 else None,
        blue_kills=3 if score >= 0.65 else None,
        red_kills=2 if score >= 0.65 else None,
    )


def test_t0212_rank_profiles_rejects_single_frame_fluke_and_supports_unique_metadata(monkeypatch):
    """Multi-frame ranking rejects a 1-frame fluke, skips excluded geometries, and uses unique metadata only (T-0212)."""
    import numpy as np
    from draftvision.profiles import rank_profiles_on_frames

    registry = load_profile_registry(REPO_ROOT / "profiles")
    # Encode frame index in pixel (0, 0, 0) so the stub can score each frame deterministically.
    frames = []
    for idx in range(5):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[0, 0, 0] = idx
        frames.append(img)

    # mpl_id_s16 fluke-passes on frame 0 only; mpl_id_s16_gf passes 4/5 frames.
    per_frame_scores = {
        "mpl_id_s16": [0.85, 0.10, 0.10, 0.10, 0.10],
        "mpl_id_s16_gf": [0.90, 0.88, 0.91, 0.86, 0.20],
        "m6_world": [0.10, 0.10, 0.10, 0.10, 0.10],
    }

    def fake_score(frame_bgr, prof, rapid_engine=None):
        idx = int(frame_bgr[0, 0, 0])
        sc = per_frame_scores.get(prof.name, [0.0] * 5)[idx]
        return _make_score_stub(prof.name, sc)

    monkeypatch.setattr("draftvision.profiles.score_profile_on_frame", fake_score)

    ranked = rank_profiles_on_frames(frames, registry, exclude_names=("m6_world",))
    assert [p.name for p in ranked] == ["mpl_id_s16_gf"]

    # Excluding mpl_id_s16 also excludes profiles sharing its identical top-bar geometry (mpl_id_s15, mpl_ph_s15).
    per_frame_scores["mpl_id_s16_gf"] = [0.10] * 5
    per_frame_scores["mpl_id_s15"] = [0.95] * 5
    per_frame_scores["mpl_ph_s15"] = [0.95] * 5
    assert rank_profiles_on_frames(frames, registry, exclude_names=("m6_world", "mpl_id_s16")) == []

    # Ambiguous title ("MPL ID Season 16 Regular Season") matches 2 profiles -> returns empty.
    assert (
        rank_profiles_on_frames(
            frames,
            registry,
            exclude_names=("m6_world",),
            title="Alpha vs Beta | MPL ID Season 16 Regular Season",
        )
        == []
    )

    # Unique title or competition tag names exactly 1 untried profile -> returned as fallback candidate.
    by_title = rank_profiles_on_frames(
        frames,
        registry,
        exclude_names=("m6_world",),
        title="Alpha vs Beta | MPL ID Season 16 Grand Finals",
    )
    assert [p.name for p in by_title] == ["mpl_id_s16_gf"]

    by_comp = rank_profiles_on_frames(
        frames,
        registry,
        exclude_names=("mpl_id_s16_gf",),
        competition="M-Series",
    )
    assert [p.name for p in by_comp] == ["m6_world"]


def _run_synthetic_auto_pipeline(
    tmp_path,
    monkeypatch,
    *,
    num_frames: int,
    initial_pick_name: str,
    fitting_profile_name: str | None,
    visual_scores_by_name: dict[str, float],
    title: str | None = None,
    competition: str | None = None,
    auto_profiles=(),
):
    import types
    import numpy as np
    from draftvision.ocr.hud import HUDFrameReading
    from draftvision.pipeline import analyze_match
    from draftvision.scene import SceneObservation

    stream_counts: list[int] = []

    def fake_stream(vod, fps=1.0, start_s=0.0, duration_s=None):
        count = 0
        for i in range(num_frames):
            count += 1
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            img[0, 0, 0] = i % 250
            yield types.SimpleNamespace(index=i, vod_time_s=float(i), image_bgr=img)
        stream_counts.append(count)

    class _TrackedStream:
        def __call__(self, vod, fps=1.0, start_s=0.0, duration_s=None):
            count = 0
            try:
                for i in range(num_frames):
                    count += 1
                    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    img[0, 0, 0] = i % 250
                    yield types.SimpleNamespace(index=i, vod_time_s=float(i), image_bgr=img)
            finally:
                stream_counts.append(count)

    class _FakeRapid:
        def read_line(self, crop):
            return (None, 0.0)

        def detect_and_read(self, crop):
            return []

    def fake_detect(img, reg, **kw):
        return (reg[initial_pick_name], [])

    def fake_score(frame_bgr, prof, rapid_engine=None):
        return _make_score_stub(prof.name, visual_scores_by_name.get(prof.name, 0.0))

    def fake_observe(img, prof, read_clock, frame_idx=0, vod_time_s=0.0, text_reader=None):
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=100.0 + vod_time_s,
            clock_confidence=0.95,
            has_minimap=True,
            has_replay_badge=False,
            has_draft_ui=False,
            has_lineup_ui=False,
            has_postgame_ui=False,
            has_scoreboard=False,
            has_pause_ui=False,
        )

    def fake_read_frame(self, img_bgr, dec):
        fits = bool(
            dec.is_valid
            and fitting_profile_name is not None
            and self.profile.name == fitting_profile_name
        )
        return HUDFrameReading(
            frame_idx=dec.frame_idx,
            vod_time_s=dec.vod_time_s,
            scene=dec.scene,
            is_valid=dec.is_valid,
            game_index=dec.game_index,
            game_clock_s=dec.game_clock_s if dec.is_valid else None,
            clock_confidence=0.95 if dec.is_valid else None,
            blue_kills=2 if fits else None,
            red_kills=1 if fits else None,
            kills_confidence=0.92 if fits else None,
            blue_gold=12000 if fits else None,
            red_gold=11500 if fits else None,
            gold_confidence=0.91 if fits else None,
            blue_turrets=1 if fits else None,
            red_turrets=0 if fits else None,
            turrets_confidence=0.90 if fits else None,
            blue_lords=0 if fits else None,
            red_lords=0 if fits else None,
            lords_confidence=0.90 if fits else None,
            blue_turtles=1 if fits else None,
            red_turtles=0 if fits else None,
            turtles_confidence=0.90 if fits else None,
        )

    monkeypatch.setattr("draftvision.pipeline.stream_frames", _TrackedStream())
    monkeypatch.setattr("draftvision.pipeline.detect_profile_from_frame", fake_detect)
    monkeypatch.setattr("draftvision.profiles.score_profile_on_frame", fake_score)
    monkeypatch.setattr("draftvision.pipeline.observe_frame", fake_observe)
    monkeypatch.setattr("draftvision.ocr.hud.HUDReader.read_frame", fake_read_frame)

    tmp_path.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "syn.db"
    summary = analyze_match(
        "synthetic_match.mp4",
        profile_path="auto",
        profiles_dir=REPO_ROOT / "profiles",
        db_path=db,
        match_id="syn_match",
        fps=1.0,
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=False,
        enable_postgame=False,
        title=title,
        competition=competition,
        auto_profiles=auto_profiles,
        rapid_engine=_FakeRapid(),
    )
    return summary, db, stream_counts


def test_t0212_auto_mode_falls_through_from_bad_first_pick_and_stores_rows(tmp_path, monkeypatch):
    """When pick 1 fits 0 live frames, auto mode scores candidates across live frames and recovers (T-0212)."""
    import sqlite3

    summary, db, _ = _run_synthetic_auto_pipeline(
        tmp_path,
        monkeypatch,
        num_frames=8,
        initial_pick_name="m6_world",
        fitting_profile_name="mpl_id_s16_gf",
        visual_scores_by_name={"m6_world": 0.15, "mpl_id_s16": 0.20, "mpl_id_s16_gf": 0.90},
    )
    assert summary.error is None
    assert summary.profile == "mpl_id_s16_gf"
    assert db.exists()
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT COUNT(*) FROM vod_hud_frames WHERE match_id = 'syn_match'").fetchone()[0]
    conn.close()
    assert rows == 8


def test_a_stage_with_two_top_bars_is_read_with_the_one_that_fits(tmp_path, monkeypatch):
    """Only the profiles of the stage compete, wherever their files are and whatever else would score (T-0322)."""
    other_bar = tmp_path / "other_bar.yaml"
    parent = REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml"
    top_bar = "{game_clock: [0.47, 0.09, 0.06, 0.03]}"
    other_bar.write_text(f"name: other_bar\ninherits: {parent}\nrois: {{top_bar: {top_bar}}}\n")
    summary, _db, _ = _run_synthetic_auto_pipeline(
        tmp_path,
        monkeypatch,
        num_frames=8,
        initial_pick_name="m6_world",
        fitting_profile_name="other_bar",
        visual_scores_by_name={"mpl_id_s16_gf": 0.95, "other_bar": 0.90},
        auto_profiles=[REPO_ROOT / "profiles" / "m6_world.yaml", other_bar],
    )
    assert (summary.error, summary.profile) == (None, "other_bar")


def test_t0212_auto_mode_recovers_via_unique_title_when_visual_scores_low(tmp_path, monkeypatch):
    """When visual scores miss the bar after pick 1 fails, a title naming 1 profile rescues the run (T-0212)."""
    summary, db, _ = _run_synthetic_auto_pipeline(
        tmp_path,
        monkeypatch,
        num_frames=8,
        initial_pick_name="m6_world",
        fitting_profile_name="mpl_id_s16_gf",
        visual_scores_by_name={"m6_world": 0.10, "mpl_id_s16": 0.10, "mpl_id_s16_gf": 0.45},
        title="Alpha vs Beta | MPL ID Season 16 Grand Finals",
    )
    assert summary.error is None
    assert summary.profile == "mpl_id_s16_gf"
    assert db.exists()


def test_t0212_auto_mode_stores_zero_rows_when_nothing_fits(tmp_path, monkeypatch):
    """When neither visual candidates nor a unique title profile fit live frames, stop and store 0 rows (ADR-0007)."""
    summary_no_meta, db_no_meta, _ = _run_synthetic_auto_pipeline(
        tmp_path / "a",
        monkeypatch,
        num_frames=8,
        initial_pick_name="m6_world",
        fitting_profile_name=None,
        visual_scores_by_name={"m6_world": 0.10, "mpl_id_s16": 0.15, "mpl_id_s16_gf": 0.20},
    )
    assert summary_no_meta.error is not None
    assert summary_no_meta.core_events == 0
    assert not db_no_meta.exists()

    # Even with a title naming one profile, if that profile ALSO fails live frames, store 0 rows.
    summary_bad_title, db_bad_title, _ = _run_synthetic_auto_pipeline(
        tmp_path / "b",
        monkeypatch,
        num_frames=8,
        initial_pick_name="m6_world",
        fitting_profile_name=None,
        visual_scores_by_name={"m6_world": 0.10, "mpl_id_s16": 0.15, "mpl_id_s16_gf": 0.20},
        title="Alpha vs Beta | MPL ID Season 16 Grand Finals",
    )
    assert summary_bad_title.error is not None
    assert summary_bad_title.core_events == 0
    assert not db_bad_title.exists()


def test_t0212_early_abort_switches_before_decoding_full_wrong_stream(tmp_path, monkeypatch):
    """On long streams where pick 1 fits 0 of 30 live frames and another candidate clears the bar, switch early (T-0212)."""
    summary, db, stream_counts = _run_synthetic_auto_pipeline(
        tmp_path,
        monkeypatch,
        num_frames=80,
        initial_pick_name="m6_world",
        fitting_profile_name="mpl_id_s16_gf",
        visual_scores_by_name={"m6_world": 0.10, "mpl_id_s16": 0.10, "mpl_id_s16_gf": 0.90},
    )
    assert summary.error is None
    assert summary.profile == "mpl_id_s16_gf"
    assert db.exists()
    assert len(stream_counts) == 2
    assert stream_counts[0] < 80, f"Pass 1 should have aborted early at ~30 frames, decoded {stream_counts[0]}"
    assert stream_counts[1] == 80


def test_t0212_probe_profile_from_video_samples_multiple_live_frames(tmp_path, monkeypatch):
    """Pre-probe extracts multiple timestamps from a local VOD, filters to live minimap frames, and ranks them (T-0212)."""
    import numpy as np
    from draftvision.pipeline import _probe_profile_from_video

    fake_vod = tmp_path / "match.mp4"
    fake_vod.write_bytes(b"fake")
    registry = load_profile_registry(REPO_ROOT / "profiles")

    png_bytes = cv2.imencode(".png", np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()
    seen_ss: list[float] = []

    def fake_check_output(cmd, **kw):
        if cmd[0] == "ffprobe":
            return "1000.0\n"
        if cmd[0] == "ffmpeg":
            ss_idx = cmd.index("-ss") + 1
            seen_ss.append(float(cmd[ss_idx]))
            return png_bytes
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr("draftvision.pipeline.subprocess.check_output", fake_check_output)
    monkeypatch.setattr("draftvision.pipeline.detect_minimap_present", lambda img, prof: True)
    captured_n: list[int] = []

    def fake_rank(frames, reg, **kw):
        captured_n.append(len(frames))
        return [reg["mpl_id_s16_gf"]]

    monkeypatch.setattr("draftvision.pipeline.rank_profiles_on_frames", fake_rank)

    class _DummyRapid:
        pass

    picked = _probe_profile_from_video(str(fake_vod), registry, rapid_engine=_DummyRapid())
    assert picked is not None and picked.name == "mpl_id_s16_gf"
    assert len(seen_ss) == 8
    assert captured_n == [8]
    # Non-existent file returns None cleanly without calling ffprobe.
    assert _probe_profile_from_video(str(tmp_path / "missing.mp4"), registry, rapid_engine=_DummyRapid()) is None


def test_t0177_pre_probed_auto_mode_never_wipes_draft_on_pre_overlay_frames(tmp_path, monkeypatch):
    """When multi-frame pre-probe picks the layout, 2 pre-overlay live frames must NOT wipe parsed draft rows (T-0177)."""
    import sqlite3
    import types
    import numpy as np
    from draftvision.ocr.draft import DraftResult, DraftSlot
    from draftvision.ocr.hud import HUDFrameReading
    from draftvision.pipeline import analyze_match
    from draftvision.scene import SceneObservation

    registry = load_profile_registry(REPO_ROOT / "profiles")

    class _FakeRapid:
        def read_line(self, crop):
            return (None, 0.0)

        def detect_and_read(self, crop):
            return []

    def fake_stream(vod, fps=1.0, start_s=0.0, duration_s=None):
        # 0..1: draft frames; 2..3: pre-overlay minimap frames (no clock yet); 4..10: real live gameplay.
        for i in range(11):
            yield types.SimpleNamespace(
                index=i,
                vod_time_s=float(i * 5),
                image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
            )

    def fake_observe(img, prof, read_clock, frame_idx=0, vod_time_s=0.0, text_reader=None):
        if frame_idx < 2:
            return SceneObservation(
                frame_idx=frame_idx, vod_time_s=vod_time_s,
                clock_s=None, clock_confidence=0.0,
                has_minimap=False, has_replay_badge=False, has_draft_ui=True,
                has_lineup_ui=False, has_postgame_ui=False, has_scoreboard=False, has_pause_ui=False,
            )
        if frame_idx < 4:
            # Pre-overlay live minimap with unreadable clock -> dec.is_valid=False
            return SceneObservation(
                frame_idx=frame_idx, vod_time_s=vod_time_s,
                clock_s=None, clock_confidence=0.0,
                has_minimap=True, has_replay_badge=False, has_draft_ui=False,
                has_lineup_ui=False, has_postgame_ui=False, has_scoreboard=False, has_pause_ui=False,
            )
        return SceneObservation(
            frame_idx=frame_idx, vod_time_s=vod_time_s,
            clock_s=100.0 + vod_time_s, clock_confidence=0.95,
            has_minimap=True, has_replay_badge=False, has_draft_ui=False,
            has_lineup_ui=False, has_postgame_ui=False, has_scoreboard=False, has_pause_ui=False,
        )

    def fake_parse_draft(img, prof, resolver, **kw):
        b_picks = [DraftSlot("blue", i, f"Blu{i}", "Fanny" if i == 0 else None, 0.95, 0.95 if i == 0 else None) for i in range(5)]
        r_picks = [DraftSlot("red", i, f"Red{i}", "Hylos" if i == 0 else None, 0.95, 0.95 if i == 0 else None) for i in range(5)]
        return DraftResult(
            blue_team="ALP", red_team="BET",
            blue_picks=b_picks, red_picks=r_picks,
            blue_bans=[None] * 5, red_bans=[None] * 5,
            fp_picks=None, fp_full=None,
            blue_team_confidence=0.95, red_team_confidence=0.95,
        )

    def fake_read_frame(self, img_bgr, dec):
        fits = bool(dec.is_valid and self.profile.name == "mpl_id_s16_gf")
        return HUDFrameReading(
            frame_idx=dec.frame_idx, vod_time_s=dec.vod_time_s,
            scene=dec.scene, is_valid=dec.is_valid, game_index=dec.game_index,
            game_clock_s=dec.game_clock_s if dec.is_valid else None,
            clock_confidence=0.95 if dec.is_valid else None,
            blue_kills=2 if fits else None, red_kills=1 if fits else None, kills_confidence=0.92 if fits else None,
            blue_gold=12000 if fits else None, red_gold=11500 if fits else None, gold_confidence=0.91 if fits else None,
            blue_turrets=1 if fits else None, red_turrets=0 if fits else None, turrets_confidence=0.90 if fits else None,
            blue_lords=0 if fits else None, red_lords=0 if fits else None, lords_confidence=0.90 if fits else None,
            blue_turtles=1 if fits else None, red_turtles=0 if fits else None, turtles_confidence=0.90 if fits else None,
        )

    monkeypatch.setattr("draftvision.pipeline._probe_profile_from_video", lambda *a, **k: registry["mpl_id_s16_gf"])
    # Simulate 2 pre-overlay frames briefly matching mpl_id_s16 via 1-frame detector
    monkeypatch.setattr("draftvision.pipeline.detect_profile_from_frame", lambda *a, **k: (registry["mpl_id_s16"], []))
    monkeypatch.setattr("draftvision.pipeline.stream_frames", fake_stream)
    monkeypatch.setattr("draftvision.pipeline.observe_frame", fake_observe)
    monkeypatch.setattr("draftvision.pipeline.parse_draft_frame", fake_parse_draft)
    monkeypatch.setattr("draftvision.ocr.hud.HUDReader.read_frame", fake_read_frame)

    import json

    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": [{"name": "Fanny"}, {"name": "Hylos"}], "items": []}))

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            from draftvision.ocr.engines import OCRBox

            out = {}
            for k in crops:
                if k == "blue_team_tag":
                    out[k] = [OCRBox("ALP", 0.95, (2.0, 2.0, 30.0, 12.0))]
                elif k == "red_team_tag":
                    out[k] = [OCRBox("BET", 0.95, (2.0, 2.0, 30.0, 12.0))]
                else:
                    out[k] = []
            return out

    db = tmp_path / "po.db"
    summary = analyze_match(
        "synthetic_po.mp4",
        profile_path="auto",
        profiles_dir=REPO_ROOT / "profiles",
        db_path=db,
        match_id="po_test",
        fps=0.2,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=False,
        rapid_engine=_FakeRapid(),
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    assert summary.profile == "mpl_id_s16_gf"
    assert summary.draft_frames_parsed >= 1
    conn = sqlite3.connect(str(db))
    teams = conn.execute("SELECT blue_team, red_team FROM vod_matches WHERE match_id = 'po_test'").fetchone()
    picks = conn.execute("SELECT COUNT(*) FROM vod_events WHERE match_id = 'po_test' AND event_type = 'DRAFT_PICK'").fetchone()[0]
    conn.close()
    assert teams == ("ALP", "BET")
    assert picks == 2


def test_t0253_minimap_rejects_studio_blue_interview_and_accepts_land_of_dawn():
    """T-0253: detect_minimap_present rejects pure-blue studio/interview backdrops (no red top-right base)
    and accepts synthetic Land of Dawn minimaps with green-teal terrain, edges, red top-right, and blue bottom-left."""
    import numpy as np
    from draftvision.scene import detect_minimap_present

    prof = load_profile_registry(REPO_ROOT / "profiles")["mpl_id_s16_gf"]
    x1, y1, x2, y2 = prof.get("spatial", "minimap").to_pixels(1920, 1080)

    # 1. Pure blue studio LED wall with textured lines (previously fooled H <= 115) -> False!
    interview = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # BGR (180, 90, 20) -> HSV H ≈ 108 (pure blue), S ≈ 226, V ≈ 180
    interview[y1:y2, x1:x2] = (180, 90, 20)
    for k in range(y1, y2, 12):
        cv2.line(interview, (x1, k), (x2, k + 15), (220, 140, 60), 2)
    assert detect_minimap_present(interview, prof) is False

    # 2. Synthetic Land of Dawn minimap: dark green-teal terrain (BGR 100, 110, 40 -> HSV H ≈ 86),
    # diagonal lanes/edges, crimson red base in top-right quadrant, cyan-blue base in bottom-left quadrant -> True!
    live = np.zeros((1080, 1920, 3), dtype=np.uint8)
    live[y1:y2, x1:x2] = (100, 110, 40)
    mh, mw = y2 - y1, x2 - x1
    for step in range(0, mw, 16):
        cv2.line(live, (x1 + step, y1), (x1, y1 + step), (55, 75, 30), 2)
        cv2.line(live, (x1 + step, y2 - 1), (x2 - 1, y1 + step), (55, 75, 30), 2)
    # Red top-right base + turrets
    cv2.rectangle(live, (x1 + int(mw * 0.70), y1 + int(mh * 0.05)), (x1 + int(mw * 0.94), y1 + int(mh * 0.30)), (30, 30, 220), -1)
    # Blue bottom-left base + turrets
    cv2.rectangle(live, (x1 + int(mw * 0.06), y1 + int(mh * 0.70)), (x1 + int(mw * 0.30), y1 + int(mh * 0.94)), (230, 150, 20), -1)
    assert detect_minimap_present(live, prof) is True


def test_t0253_rank_profiles_single_pass_median_and_exclude_guards(monkeypatch):
    """T-0253 / T-0212 mutation guards:
    1) 1 passing frame out of 2 is rejected (fails if required_passes drops to 1);
    2) 2 passing of 4 with median < min_score is rejected (fails if median bar is dropped);
    3) prof.name in exclude_names is excluded even when registry key differs (fails if excluded check removed)."""
    import numpy as np
    from draftvision.profiles import ProfileMatchScore, rank_profiles_on_frames

    reg = load_profile_registry(REPO_ROOT / "profiles")
    prof_gf = reg["mpl_id_s16_gf"]
    prof_m6 = reg["m6_world"]
    small_reg = {"mpl_id_s16_gf": prof_gf, "m6_world": prof_m6}

    def _mk_frame(tag: int) -> np.ndarray:
        im = np.zeros((16, 16, 3), dtype=np.uint8)
        im[0, 0, 0] = tag
        return im

    class _DummyRapid:
        pass

    # Guard 1: 2 frames [0.95, 0.10] -> passing=1 < required_passes=2 -> must NOT rank.
    scores_g1 = {0: 0.95, 1: 0.10}
    monkeypatch.setattr(
        "draftvision.profiles.score_profile_on_frame",
        lambda frame, prof, rapid_engine=None: ProfileMatchScore(
            prof.name, prof.competition, prof.region, prof.season,
            scores_g1[int(frame[0, 0, 0])] if prof.name == "mpl_id_s16_gf" else 0.10,
            True, 100.0, 5000, 5000, 1, 1,
        ),
    )
    assert rank_profiles_on_frames([_mk_frame(0), _mk_frame(1)], small_reg, rapid_engine=_DummyRapid()) == []

    # Guard 2: 4 frames [0.70, 0.70, 0.10, 0.10] -> passing=2 >= required_passes=2,
    # BUT true median = (0.10 + 0.70)/2 = 0.40 < 0.65 -> must NOT rank!
    scores_g2 = {0: 0.70, 1: 0.70, 2: 0.10, 3: 0.10}
    monkeypatch.setattr(
        "draftvision.profiles.score_profile_on_frame",
        lambda frame, prof, rapid_engine=None: ProfileMatchScore(
            prof.name, prof.competition, prof.region, prof.season,
            scores_g2[int(frame[0, 0, 0])] if prof.name == "mpl_id_s16_gf" else 0.10,
            True, 100.0, 5000, 5000, 1, 1,
        ),
    )
    assert (
        rank_profiles_on_frames(
            [_mk_frame(0), _mk_frame(1), _mk_frame(2), _mk_frame(3)],
            small_reg,
            rapid_engine=_DummyRapid(),
        )
        == []
    )
    # Control: when median >= 0.65 ([0.75, 0.75, 0.60, 0.60], median=0.675), it ranks!
    scores_g2_ok = {0: 0.75, 1: 0.75, 2: 0.60, 3: 0.60}
    monkeypatch.setattr(
        "draftvision.profiles.score_profile_on_frame",
        lambda frame, prof, rapid_engine=None: ProfileMatchScore(
            prof.name, prof.competition, prof.region, prof.season,
            scores_g2_ok[int(frame[0, 0, 0])] if prof.name == "mpl_id_s16_gf" else 0.10,
            True, 100.0, 5000, 5000, 1, 1,
        ),
    )
    ranked_ok = rank_profiles_on_frames(
        [_mk_frame(0), _mk_frame(1), _mk_frame(2), _mk_frame(3)],
        small_reg,
        rapid_engine=_DummyRapid(),
    )
    assert [p.name for p in ranked_ok] == ["mpl_id_s16_gf"]

    # Guard 3: prof.name in exclude_names is skipped even when stored under an alias key in registry.
    alias_reg = {"alias_gf": prof_gf, "m6_world": prof_m6}
    monkeypatch.setattr(
        "draftvision.profiles.score_profile_on_frame",
        lambda frame, prof, rapid_engine=None: ProfileMatchScore(
            prof.name, prof.competition, prof.region, prof.season,
            0.95 if prof.name == "mpl_id_s16_gf" else 0.10,
            True, 100.0, 5000, 5000, 1, 1,
        ),
    )
    assert (
        rank_profiles_on_frames(
            [_mk_frame(0), _mk_frame(1)],
            alias_reg,
            rapid_engine=_DummyRapid(),
            exclude_names=["mpl_id_s16_gf"],
        )
        == []
    )


def test_t0253_early_fallback_does_not_fire_when_hud_already_fits(tmp_path, monkeypatch):
    """T-0253 / T-0212 mutation guard: when pick 1 already fits live HUD frames (hud_fit_frames > 0),
    early fallback must NOT abort and re-run the stream even if another untried profile scores high."""
    summary, db, stream_counts = _run_synthetic_auto_pipeline(
        tmp_path,
        monkeypatch,
        num_frames=40,
        initial_pick_name="mpl_id_s16_gf",
        fitting_profile_name="mpl_id_s16_gf",
        visual_scores_by_name={"mpl_id_s16_gf": 0.90, "m6_world": 0.95},
    )
    assert summary.error is None
    assert summary.profile == "mpl_id_s16_gf"
    assert len(stream_counts) == 1
    assert stream_counts[0] == 40
    assert db.exists()


def test_t0253_fallback_never_scores_non_live_frames(tmp_path, monkeypatch):
    """T-0253: when a run fails with 0 live minimap frames, fallback passes 0 non-live frames to rank_profiles_on_frames."""
    import types
    import numpy as np
    from draftvision.ocr.hud import HUDFrameReading
    from draftvision.pipeline import analyze_match
    from draftvision.scene import SceneObservation

    reg = load_profile_registry(REPO_ROOT / "profiles")
    seen_frame_counts: list[int] = []

    def fake_rank(frames, registry, **kw):
        seen_frame_counts.append(len(frames))
        return []

    class _FakeRapid:
        def read_line(self, crop):
            return (None, 0.0)

        def detect_and_read(self, crop):
            return []

    def fake_stream(vod, fps=1.0, start_s=0.0, duration_s=None):
        for i in range(6):
            yield types.SimpleNamespace(
                index=i,
                vod_time_s=float(i * 10),
                image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
            )

    monkeypatch.setattr("draftvision.pipeline._probe_profile_from_video", lambda *a, **k: reg["m6_world"])
    monkeypatch.setattr("draftvision.pipeline.rank_profiles_on_frames", fake_rank)
    monkeypatch.setattr("draftvision.pipeline.stream_frames", fake_stream)
    monkeypatch.setattr(
        "draftvision.pipeline.observe_frame",
        lambda img, prof, read_clock, frame_idx=0, vod_time_s=0.0, text_reader=None: SceneObservation(
            frame_idx=frame_idx, vod_time_s=vod_time_s,
            clock_s=None, clock_confidence=0.0, has_minimap=False,
        ),
    )
    monkeypatch.setattr(
        "draftvision.ocr.hud.HUDReader.read_frame",
        lambda self, img, dec: HUDFrameReading(
            frame_idx=dec.frame_idx, vod_time_s=dec.vod_time_s, scene=dec.scene,
            is_valid=False, game_index=dec.game_index, game_clock_s=None, clock_confidence=None,
        ),
    )
    summary = analyze_match(
        "non_live.mp4",
        profile_path="auto",
        profiles_dir=REPO_ROOT / "profiles",
        fps=0.1,
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=False,
        enable_postgame=False,
        rapid_engine=_FakeRapid(),
    )
    assert summary.error is not None
    assert seen_frame_counts == [0]

