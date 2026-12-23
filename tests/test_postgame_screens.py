"""T-0300: Synthetic tests for end-of-game screen classification, state rules, and post-end replay guard."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

from draftvision import pipeline
from draftvision.detectors.items import ItemPurchaseEvent
from draftvision.detectors.minimap import MinimapTrackPoint
from draftvision.detectors.spells import SpellEvent
from draftvision.events import VodEvent
from draftvision.ocr.hud import HUDFrameReading
from draftvision.ocr.postgame_screens import (
    PostgameFrameClassification,
    classify_postgame_frame,
    compute_postgame_screen_states,
    scan_postgame_frames,
)
from draftvision.profiles import load_profile
from draftvision.scene import SceneObservation
from draftvision.schema import open_db
from draftvision.video import Frame

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mpl_grid_frame(*, page2: bool) -> np.ndarray:
    """Build a synthetic 1080p frame with either 2x3 textured item boxes (p1) or centered col-0 emblems (p2)."""
    img = np.full((1080, 1920, 3), 235, dtype=np.uint8)
    row_ys = (0.195, 0.342, 0.489, 0.636, 0.783)
    row_h = 0.118
    for x1_n, x2_n in ((0.295, 0.400), (0.600, 0.705)):
        gx1, gx2 = int(round(x1_n * 1920)), int(round(x2_n * 1920))
        gw = gx2 - gx1
        for ry in row_ys:
            gy1 = int(round(ry * 1080))
            gy2 = int(round((ry + row_h) * 1080))
            gh = gy2 - gy1
            if not page2:
                # Page 1: textured checkerboard across full top and bottom item slots in all 3 columns.
                yy, xx = np.indices((gh, gw))
                pat = (((yy // 4) + (xx // 4)) % 2).astype(np.uint8) * 180 + 30
                img[gy1:gy2, gx1:gx2] = np.stack([pat, pat, pat], axis=-1)
            else:
                # Page 2: outer column has a single centered emblem (y_rel 0.32..0.68), blank top/bot bands.
                col_w = gw // 3
                cx1 = gx1 if x1_n < 0.5 else gx2 - col_w
                cy1 = gy1 + int(gh * 0.32)
                cy2 = gy1 + int(gh * 0.68)
                yy, xx = np.indices((cy2 - cy1, col_w))
                pat = (((yy // 4) + (xx // 4)) % 2).astype(np.uint8) * 180 + 30
                img[cy1:cy2, cx1 : cx1 + col_w] = np.stack([pat, pat, pat], axis=-1)
    return img


def _make_m6_grid_frame(*, page2: bool) -> np.ndarray:
    """Build a synthetic 1080p frame with either dark item boxes (p1) or uniform tan emblem blocks (p2)."""
    img = np.full((1080, 1920, 3), (38, 28, 22), dtype=np.uint8)
    row_ys = (0.185, 0.340, 0.495, 0.650, 0.805)
    row_h = 0.125
    if page2:
        # Uniform warm tan/brown (BGR=(72, 92, 114) -> HSV approx H=16, S=94? Wait: BGR=(82, 96, 110) -> H=15, S=65, V=110)
        tan_bgr = (82, 96, 110)
        for x1_n, x2_n in ((0.318, 0.365), (0.635, 0.682)):
            gx1, gx2 = int(round(x1_n * 1920)), int(round(x2_n * 1920))
            for ry in row_ys:
                gy1 = int(round(ry * 1080))
                gy2 = int(round((ry + row_h) * 1080))
                img[gy1:gy2, gx1:gx2] = tan_bgr
    else:
        # Page 1: vivid blue/green/purple item squares (outside tan hue/sat range).
        for x1_n, x2_n in ((0.318, 0.365), (0.635, 0.682)):
            gx1, gx2 = int(round(x1_n * 1920)), int(round(x2_n * 1920))
            for ry in row_ys:
                gy1 = int(round(ry * 1080))
                gy2 = int(round((ry + row_h) * 1080))
                img[gy1:gy2, gx1:gx2] = (210, 80, 30)
    return img


def _tag_reader(tag_map: Dict[Tuple[int, int], Tuple[str, float]]):
    """Return a stub text_reader keyed on crop `(top_left_x, top_left_y)` via pixel tag or dimensions."""
    def _read(crop: np.ndarray) -> Tuple[Optional[str], float]:
        if crop.size == 0:
            return (None, 0.0)
        key = (int(crop[0, 0, 0]), int(crop[0, 0, 1]))
        return tag_map.get(key, (None, 0.0))
    return _read


def _stamp_anchor(img: np.ndarray, box: Tuple[float, float, float, float], tag: Tuple[int, int]) -> None:
    h, w = img.shape[:2]
    x1 = int(round(box[0] * w))
    y1 = int(round(box[1] * h))
    img[y1, x1, 0] = tag[0]
    img[y1, x1, 1] = tag[1]


def test_t0300_classify_mpl_screens_scoreboard_p1_p2_damage_mvp_and_other() -> None:
    """T-0300: MPL profile YAML anchors cleanly separate scoreboard, scoreboard_p2, damage, mvp (full & strip), and other."""
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    anchors = prof.postgame_screens["anchors"]
    hdr = tuple(anchors["stats_header"])
    row0 = tuple(anchors["row_metric_boxes"][0])
    mvp_full = tuple(anchors["mvp_full_banner"])
    mvp_strip = tuple(anchors["mvp_strip_banner"])

    reader = _tag_reader(
        {
            (11, 11): ("GAME DURATION", 0.95),
            (22, 22): ("KDA", 0.95),
            (33, 33): ("DMG. DEALT", 0.95),
            (44, 44): ("PLAYER OF THE GAME", 0.95),
            (55, 55): ("PLAYER OF THE MATCH", 0.95),
        }
    )

    f_sb1 = _make_mpl_grid_frame(page2=False)
    _stamp_anchor(f_sb1, hdr, (11, 11))
    _stamp_anchor(f_sb1, row0, (22, 22))
    assert classify_postgame_frame(f_sb1, prof, reader).screen_type == "scoreboard"

    f_sb2 = _make_mpl_grid_frame(page2=True)
    _stamp_anchor(f_sb2, hdr, (11, 11))
    _stamp_anchor(f_sb2, row0, (22, 22))
    assert classify_postgame_frame(f_sb2, prof, reader).screen_type == "scoreboard_p2"

    f_dmg = _make_mpl_grid_frame(page2=False)
    _stamp_anchor(f_dmg, hdr, (11, 11))
    _stamp_anchor(f_dmg, row0, (33, 33))
    assert classify_postgame_frame(f_dmg, prof, reader).screen_type == "damage"

    # Secondary high-contrast labels ("GOLD" / "DMG. TAKEN") also classify when primary label is unread.
    reader_sec = _tag_reader(
        {
            (11, 11): ("GAME DURATION", 0.95),
            (66, 66): ("GOLD", 0.96),
            (77, 77): ("DMG. TAKEN", 0.95),
        }
    )
    f_gold_only = _make_mpl_grid_frame(page2=False)
    _stamp_anchor(f_gold_only, hdr, (11, 11))
    _stamp_anchor(f_gold_only, row0, (66, 66))
    assert classify_postgame_frame(f_gold_only, prof, reader_sec).screen_type == "scoreboard"

    f_taken_only = _make_mpl_grid_frame(page2=False)
    _stamp_anchor(f_taken_only, hdr, (11, 11))
    _stamp_anchor(f_taken_only, row0, (77, 77))
    assert classify_postgame_frame(f_taken_only, prof, reader_sec).screen_type == "damage"

    # Fade-in header without KDA or DMG text must stay 'other'.
    f_fade = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _stamp_anchor(f_fade, hdr, (11, 11))
    assert classify_postgame_frame(f_fade, prof, reader).screen_type == "other"

    f_mvp_full = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _stamp_anchor(f_mvp_full, mvp_full, (44, 44))
    c_full = classify_postgame_frame(f_mvp_full, prof, reader)
    assert c_full.screen_type == "mvp" and c_full.variant == "full_card"

    f_mvp_strip = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _stamp_anchor(f_mvp_strip, mvp_strip, (55, 55))
    c_strip = classify_postgame_frame(f_mvp_strip, prof, reader)
    assert c_strip.screen_type == "mvp" and c_strip.variant == "highlight_strip"

    f_other = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert classify_postgame_frame(f_other, prof, reader).screen_type == "other"


def test_t0300_classify_m6_screens_scoreboard_p1_p2_damage_mvp_and_other() -> None:
    """T-0300: M6 profile YAML anchors cleanly separate scoreboard, scoreboard_p2, damage, mvp, and other."""
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    anchors = prof.postgame_screens["anchors"]
    hdr = tuple(anchors["stats_header"])
    dmg = tuple(anchors["damage_legend"])
    equip = tuple(anchors["mvp_equip_label"])
    tdmg = tuple(anchors["mvp_total_dmg_label"])

    reader = _tag_reader(
        {
            (11, 11): ("GAME TIME", 0.95),
            (22, 22): ("DAMAGE DEALT DAMAGE TAKEN", 0.95),
            (33, 33): ("EQUIPMENT", 0.95),
            (44, 44): ("TOTAL DMG", 0.95),
        }
    )

    f_sb1 = _make_m6_grid_frame(page2=False)
    _stamp_anchor(f_sb1, hdr, (11, 11))
    assert classify_postgame_frame(f_sb1, prof, reader).screen_type == "scoreboard"

    f_sb2 = _make_m6_grid_frame(page2=True)
    _stamp_anchor(f_sb2, hdr, (11, 11))
    assert classify_postgame_frame(f_sb2, prof, reader).screen_type == "scoreboard_p2"

    f_dmg = _make_m6_grid_frame(page2=False)
    _stamp_anchor(f_dmg, hdr, (11, 11))
    _stamp_anchor(f_dmg, dmg, (22, 22))
    assert classify_postgame_frame(f_dmg, prof, reader).screen_type == "damage"

    f_mvp1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _stamp_anchor(f_mvp1, equip, (33, 33))
    assert classify_postgame_frame(f_mvp1, prof, reader).screen_type == "mvp"

    f_mvp2 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _stamp_anchor(f_mvp2, tdmg, (44, 44))
    assert classify_postgame_frame(f_mvp2, prof, reader).screen_type == "mvp"

    f_other = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert classify_postgame_frame(f_other, prof, reader).screen_type == "other"


def test_t0300_screen_states_read_shown_unread_not_shown_and_null() -> None:
    """T-0300: verify read / shown_unread / not_shown / NULL state contract rules."""
    # 1. All 3 screens appeared, scoreboard read, ended on desk ('other') -> ('read', 'shown_unread', 'shown_unread').
    seq_all = [
        PostgameFrameClassification(10.0, "mvp", "full_card"),
        PostgameFrameClassification(20.0, "scoreboard"),
        PostgameFrameClassification(30.0, "damage"),
        PostgameFrameClassification(40.0, "other"),
    ]
    assert compute_postgame_screen_states(
        seq_all, sampled_to_eof=True, scoreboard_read=True, damage_read=False, mvp_read=False
    ) == ("read", "shown_unread", "shown_unread")

    # 2. Full EOF sampled with zero end-of-game screens (e.g. trophy ceremony) -> all three 'not_shown'.
    seq_none = [PostgameFrameClassification(float(t), "other") for t in range(10, 60, 5)]
    assert compute_postgame_screen_states(
        seq_none, sampled_to_eof=True, scoreboard_read=False, damage_read=False, mvp_read=False
    ) == ("not_shown", "not_shown", "not_shown")

    # 3. Partial run (sampled_to_eof=False): unseen screens MUST be NULL, never 'not_shown'.
    assert compute_postgame_screen_states(
        seq_none, sampled_to_eof=False, scoreboard_read=False, damage_read=False, mvp_read=False
    ) == (None, None, None)

    # 4. Upload cuts off mid-scoreboard (final frame still 'scoreboard'): unseen damage/mvp MUST be NULL, not 'not_shown'.
    seq_cut_sb = [
        PostgameFrameClassification(10.0, "other"),
        PostgameFrameClassification(20.0, "scoreboard"),
        PostgameFrameClassification(25.0, "scoreboard"),
    ]
    assert compute_postgame_screen_states(
        seq_cut_sb, sampled_to_eof=True, scoreboard_read=True, damage_read=False, mvp_read=False
    ) == ("read", None, None)


def test_t0300_scan_prefers_full_card_mvp_and_skips_edge_transition_frames() -> None:
    """T-0300: scan_postgame_frames selects interior settled frames and prefers full_card over highlight_strip."""
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    anchors = prof.postgame_screens["anchors"]
    hdr = tuple(anchors["stats_header"])
    row0 = tuple(anchors["row_metric_boxes"][0])
    mvp_full = tuple(anchors["mvp_full_banner"])
    mvp_strip = tuple(anchors["mvp_strip_banner"])

    reader = _tag_reader(
        {
            (11, 11): ("GAME DURATION", 0.95),
            (22, 22): ("KDA", 0.95),
            (44, 44): ("PLAYER OF THE GAME", 0.95),
            (55, 55): ("PLAYER OF THE GAME", 0.95),
        }
    )

    frames: List[Frame] = []
    # 2 full-card MVP frames (t=10, 11) + 5 highlight-strip MVP frames (t=12..16).
    for i, t in enumerate((10.0, 11.0)):
        img = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        _stamp_anchor(img, mvp_full, (44, 44))
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))
    for i, t in enumerate((12.0, 13.0, 14.0, 15.0, 16.0), start=2):
        img = np.full((1080, 1920, 3), 80, dtype=np.uint8)
        _stamp_anchor(img, mvp_strip, (55, 55))
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))
    # 5 scoreboard frames (t=20..24), where edge frames t=20 and t=24 have noisy artificial sharpness.
    for i, t in enumerate((20.0, 21.0, 22.0, 23.0, 24.0), start=7):
        img = _make_mpl_grid_frame(page2=False)
        if t in (20.0, 24.0):
            # High-frequency starburst wipe at edges of the run.
            cv2.line(img, (400, 200), (1500, 900), (255, 255, 255), 3)
            cv2.line(img, (1500, 200), (400, 900), (255, 255, 255), 3)
        _stamp_anchor(img, hdr, (11, 11))
        _stamp_anchor(img, row0, (22, 22))
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))
    # End on desk ('other').
    frames.append(Frame(index=12, vod_time_s=30.0, image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8)))

    scan = scan_postgame_frames(
        frames,
        prof,
        window_start_s=10.0,
        text_reader=reader,
        sampled_to_eof=True,
        scoreboard_read=True,
    )
    assert [t for t, _ in scan.best_frames["mvp"]] == [10.0, 11.0]
    sb_ts = [t for t, _ in scan.best_frames["scoreboard"]]
    assert 20.0 not in sb_ts and 24.0 not in sb_ts
    assert set(sb_ts) == {21.0, 22.0, 23.0}
    assert (scan.pg_scoreboard_state, scan.pg_damage_state, scan.pg_mvp_state) == (
        "read",
        "not_shown",
        "shown_unread",
    )


def test_t0300_diff_cache_detects_scoreboard_to_scoreboard_p2_transition() -> None:
    """T-0300: anchor diff cache must re-classify when the item grid flips from p1 (items) to p2 (emblems)
    even when all text anchor crops stay pixel-identical."""
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    anchors = prof.postgame_screens["anchors"]
    hdr = tuple(anchors["stats_header"])
    reader = _tag_reader({(11, 11): ("GAME TIME", 0.95)})

    f1 = _make_m6_grid_frame(page2=False)
    _stamp_anchor(f1, hdr, (11, 11))
    f2 = _make_m6_grid_frame(page2=True)
    _stamp_anchor(f2, hdr, (11, 11))

    frames = [
        Frame(index=0, vod_time_s=100.0, image_bgr=f1),
        Frame(index=1, vod_time_s=101.0, image_bgr=f1.copy()),
        Frame(index=2, vod_time_s=102.0, image_bgr=f2),
        Frame(index=3, vod_time_s=103.0, image_bgr=f2.copy()),
    ]
    scan = scan_postgame_frames(frames, prof, window_start_s=100.0, text_reader=reader)
    types = [c.screen_type for c in scan.classifications]
    assert types == ["scoreboard", "scoreboard", "scoreboard_p2", "scoreboard_p2"]


@pytest.mark.parametrize("results_screen", [True, False])
def test_t0300_replay_guard_blocks_all_five_live_tables_after_game_end(
    tmp_path: Path, monkeypatch, results_screen: bool
) -> None:
    """T-0300 Replay Guard: a synthetic replay frame after the game end boundary (earlier clock + different kills)
    adds ZERO rows to vod_hud_frames, vod_events, vod_spell_events, vod_item_purchases, or vod_minimap_tracks.

    T-0335: the same holds when no results screen is recognised, from the published length alone."""
    fake_vod = tmp_path / "replay_guard.mp4"
    fake_vod.write_bytes(b"")  # 0 bytes so ffmpeg tail/window probes don't invoke external ffmpeg

    # Sequence:
    # t=0,10,20,30s: live gameplay (clock=100,110,120,130s; kills blue 1->2, red 0)
    # t=40,50,60s:   POST_GAME end boundary (3 frames -> resets FSM high_water_clock_s if unguarded!)
    # t=70,80,90,100s: post-end highlight REPLAY with earlier clock (clock=30,40,50,60s) and different kills (0-7)!
    frames = [
        Frame(index=i, vod_time_s=float(i * 10), image_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(11)
    ]

    def _fake_observe(_img, *_a, frame_idx, vod_time_s, **_kw):
        if frame_idx <= 3:
            return SceneObservation(
                frame_idx=frame_idx,
                vod_time_s=vod_time_s,
                clock_s=100.0 + frame_idx * 10.0,
                clock_confidence=0.95,
                has_minimap=True,
            )
        if frame_idx <= 6:
            return SceneObservation(
                frame_idx=frame_idx,
                vod_time_s=vod_time_s,
                clock_s=None,
                clock_confidence=0.0,
                has_minimap=False,
                has_postgame_ui=results_screen,
            )
        # Post-end highlight replay with live-looking HUD at an earlier clock!
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=vod_time_s,
            clock_s=(30.0 if results_screen else 500.0) + (frame_idx - 7) * 10.0,
            clock_confidence=0.95,
            has_minimap=True,
        )

    class _FakeHUDReader:
        def __init__(self, *_a, **_kw):
            pass

        def read_clock(self, *_a, **_kw):
            return (None, 0.0)

        def read_frame(self, _img, dec):
            if not dec.is_valid:
                return HUDFrameReading(
                    frame_idx=dec.frame_idx,
                    vod_time_s=dec.vod_time_s,
                    scene=dec.scene,
                    is_valid=False,
                    game_index=dec.game_index,
                )
            # Replay frames at t>=70s report bogus different kills (0-7) that must never reach DB.
            is_replay = dec.vod_time_s >= 70.0
            bk = 0 if is_replay else (1 if dec.vod_time_s < 20.0 else 2)
            rk = 7 if is_replay else 0
            return HUDFrameReading(
                frame_idx=dec.frame_idx,
                vod_time_s=dec.vod_time_s,
                scene=dec.scene,
                is_valid=True,
                game_index=dec.game_index,
                game_clock_s=dec.game_clock_s,
                clock_confidence=dec.clock_confidence,
                blue_kills=bk,
                red_kills=rk,
                kills_confidence=0.95,
                blue_gold=10_000,
                red_gold=9_000,
                gold_confidence=0.95,
            )

    class _FakeSpellTracker:
        def __init__(self, *_a, **_kw):
            pass

        def reset_game(self, **_kw):
            pass

        def apply_slot_map(self, *_a, **_kw):
            pass

        def count_unresolved_cooldowns(self) -> int:
            return 0

        def process_frame(self, _img, *, scene, vod_time_s, game_clock_s):
            if scene in ("IN_GAME", "SCOREBOARD") and game_clock_s is not None:
                ev = SpellEvent(
                    side="blue",
                    slot=0,
                    hud_slot=0,
                    hero="Starblade",
                    spell_name="Flicker",
                    event_type="SPELL_USED",
                    vod_time_s=vod_time_s,
                    game_clock_s=game_clock_s,
                    t_cast_s=game_clock_s,
                    t_cast_min_s=game_clock_s,
                    t_cast_max_s=game_clock_s,
                    observed_cd_s=120.0,
                    estimated_ready_s=game_clock_s + 120.0,
                    cooldown_source="observed_edge",
                    confidence=0.9,
                    dedup_key=f"sp:{int(vod_time_s)}",
                )
                return ([], [ev])
            return ([], [])

    class _FakeItemDetector:
        unresolved_toast_count = 0

        def __init__(self, *_a, **_kw):
            pass

        def apply_slot_map(self, *_a, **_kw):
            pass

        def scan_frame(self, _img, *, scene, is_valid, vod_time_s, game_clock_s):
            if is_valid and game_clock_s is not None:
                return [
                    ItemPurchaseEvent(
                        side="blue",
                        slot=0,
                        hud_slot=0,
                        hero="Starblade",
                        equip_id=3207,
                        item_name="TestBlade",
                        item_tier=3,
                        action="bought",
                        source="toast",
                        replaced_equip_ids=(),
                        vod_time_s=vod_time_s,
                        game_clock_s=game_clock_s,
                        team_gold=None,
                        confidence=0.9,
                        dedup_key=f"it:{int(vod_time_s)}",
                    )
                ]
            return []

    class _FakeTurrets:
        def seed_side_alive(self, *_a, **_kw):
            pass

    class _FakeMinimapTracker:
        turrets = _FakeTurrets()

        def __init__(self, *_a, **_kw):
            pass

        def unseen_heroes(self):
            return []

        def objective_pit_history(self):
            return []

        def process_frame(self, _img, *, scene, is_valid, vod_time_s, game_clock_s, slot_map=None):
            if is_valid and game_clock_s is not None:
                pt = MinimapTrackPoint(
                    frame_idx=int(vod_time_s // 10),
                    vod_time_s=vod_time_s,
                    game_clock_s=game_clock_s,
                    side="blue",
                    slot=0,
                    hero="Starblade",
                    x=0.5,
                    y=0.5,
                    visibility="visible",
                    last_seen_clock_s=game_clock_s,
                    confidence=0.9,
                )
                tev = VodEvent(
                    event_type="TURRET_DESTROYED",
                    game_clock_s=game_clock_s,
                    vod_time_s=vod_time_s,
                    side="blue",
                    confidence=0.9,
                    dedup_key=f"tur:{int(vod_time_s)}",
                )
                return ([pt], [tev])
            return ([], [])

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(pipeline, "observe_frame", _fake_observe)
    monkeypatch.setattr(pipeline, "HUDReader", _FakeHUDReader)
    monkeypatch.setattr(pipeline, "MatchSpellTracker", _FakeSpellTracker)
    monkeypatch.setattr(pipeline, "MatchItemToastDetector", _FakeItemDetector)
    monkeypatch.setattr(pipeline, "ItemTemplateMatcher", lambda *_a, **_kw: object())
    monkeypatch.setattr(pipeline, "MinimapHeroTracker", _FakeMinimapTracker)

    db = tmp_path / "replay_guard.db"
    fake_catalog = tmp_path / "catalog.json"
    fake_catalog.write_text('{"heroes": [{"name": "Starblade"}], "items": []}', encoding="utf-8")
    fake_dir = tmp_path / "assets"
    fake_dir.mkdir()

    summary = pipeline.analyze_match(
        vod=str(fake_vod),
        profile_path=str(REPO_ROOT / "profiles" / "m6_world.yaml"),
        db_path=db,
        match_id="m300_replay_guard",
        fps=0.1,
        catalog_path=fake_catalog,
        heroes_dir=fake_dir,
        spells_dir=fake_dir,
        items_dir=fake_dir,
        enable_spells=True,
        enable_items=True,
        enable_minimap=True,
        enable_draft=False,
        enable_postgame=True,
        vision_engine=_StubVision(),
        published_length_s=None if results_screen else 131.0,
    )
    assert summary.error is None

    conn = open_db(db)
    if not results_screen:
        # The seconds between the game and the footage hold no play, and stay as they are.
        conn.execute("DELETE FROM vod_hud_frames WHERE is_valid = 0")
    # Zero rows at or after the end boundary (t=40s) in ALL FIVE live tables!
    assert conn.execute("SELECT COUNT(*) FROM vod_hud_frames WHERE vod_time_s >= 40.0").fetchone()[0] == 0
    assert conn.execute("SELECT MAX(red_kills) FROM vod_hud_frames WHERE is_valid = 1").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM vod_events WHERE vod_time_s >= 40.0").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events WHERE vod_time_s >= 40.0").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM vod_item_purchases WHERE vod_time_s >= 40.0").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM vod_minimap_tracks WHERE frame_idx >= 4").fetchone()[0] == 0
    # Live frames before end boundary were still recorded normally.
    assert conn.execute("SELECT COUNT(*) FROM vod_hud_frames WHERE is_valid = 1").fetchone()[0] >= 1
    assert conn.execute("SELECT COUNT(*) FROM vod_spell_events").fetchone()[0] >= 1
    assert conn.execute("SELECT COUNT(*) FROM vod_item_purchases").fetchone()[0] >= 1
    assert conn.execute("SELECT COUNT(*) FROM vod_minimap_tracks").fetchone()[0] >= 1
    conn.close()


def test_t0315_v9_to_v10_migration_preserves_final_items_json(tmp_path: Path) -> None:
    """T-0315 (M2 #5): migrating a v9 DB to v10 preserves existing `vod_player_postgame.final_items_json` verbatim."""
    import json

    db_path = tmp_path / "legacy_v9_items.db"
    # Build a v10 DB first, then downgrade `vod_player_postgame` to real v9 (no `level`, 0..1 TP% check, user_version=9).
    conn = open_db(db_path)
    conn.execute("DROP TABLE vod_player_postgame")
    conn.executescript(
        """
        CREATE TABLE vod_player_postgame (
            match_id TEXT NOT NULL REFERENCES vod_matches(match_id) ON DELETE CASCADE,
            side TEXT NOT NULL CHECK (side IN ('blue', 'red')),
            slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 4),
            hero TEXT,
            kills INTEGER,
            deaths INTEGER,
            assists INTEGER,
            gold INTEGER,
            gpm REAL,
            hero_damage INTEGER,
            damage_taken INTEGER,
            turret_damage INTEGER,
            teamfight_participation REAL CHECK (teamfight_participation BETWEEN 0.0 AND 1.0 OR teamfight_participation IS NULL),
            mvp_score REAL,
            is_mvp INTEGER,
            final_items_json TEXT,
            reconciled_with_hud INTEGER DEFAULT 0,
            confidence REAL,
            field_confidences_json TEXT,
            PRIMARY KEY (match_id, side, slot)
        );
        INSERT INTO vod_matches (match_id, schema_version, blue_team, red_team) VALUES ('m_v9_mig', '0.9.0', 'SLW', 'LFX');
        """
    )
    items_payload = json.dumps(
        [
            {"slot": 0, "state": "item", "equip_id": 9001, "base_equip_id": None, "name": "Solar Edge", "confidence": 0.97},
            {"slot": 1, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
            {"slot": 2, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
            {"slot": 3, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
            {"slot": 4, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
            {"slot": 5, "state": "empty", "equip_id": None, "base_equip_id": None, "name": None, "confidence": 0.95},
        ]
    )
    conn.execute(
        "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, final_items_json, confidence) "
        "VALUES ('m_v9_mig', 'blue', 0, 'Starblade', 4, 1, 7, ?, 0.95)",
        (items_payload,),
    )
    conn.execute("PRAGMA user_version = 9")
    conn.commit()
    conn.close()

    # Opening triggers `_migrate_v9_to_v10`: user_version becomes 10, `level` exists, and `final_items_json` is preserved!
    migrated = open_db(db_path)
    try:
        assert int(migrated.execute("PRAGMA user_version").fetchone()[0]) == 10
        row = migrated.execute(
            "SELECT level, kills, final_items_json FROM vod_player_postgame WHERE match_id = 'm_v9_mig' AND side = 'blue' AND slot = 0"
        ).fetchone()
        assert row is not None
        assert row["level"] is None
        assert row["kills"] == 4
        assert row["final_items_json"] == items_payload
        assert json.loads(row["final_items_json"])[0]["name"] == "Solar Edge"
    finally:
        migrated.close()

