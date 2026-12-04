"""Evaluator honesty tests (T-0129): invented types, wrong-player events, unread snapshots."""

from __future__ import annotations

from pathlib import Path

import pytest

from draftvision.detectors.spells import SpellEvent, save_spell_events_to_db
from draftvision.eval import evaluate_match_against_gt, evaluate_match_from_file
from draftvision.events import VodEvent, save_events_to_db
from draftvision.ocr.hud import HUDFrameReading, save_hud_frames_to_db
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
GF_CLIP = REPO_ROOT / "outputs" / "clips" / "mpl_s16_gf_10390_10420.mp4"
GF_TRUTH = REPO_ROOT / "truth" / "mpl_s16_gf_10390_10420.json"


def _fresh():
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches(match_id) VALUES ('m')")
    return conn


def _kill(t: float, side: str, n: int) -> VodEvent:
    return VodEvent("KILL", t, t, side=side, confidence=0.9, dedup_key=f"k{side}{n}")


def _report(conn, gt):
    r = evaluate_match_against_gt(conn, "m", gt)
    return r


def test_control_one_true_kill_scores_one():
    conn = _fresh()
    save_events_to_db(conn, "m", [_kill(100.0, "blue", 1)])
    r = _report(conn, {"events": [{"event_type": "KILL", "side": "blue", "game_clock_s": 100}]})
    assert r.overall_precision == 1.0 and r.overall_recall == 1.0


def test_invented_event_type_counts_as_false_positive():
    conn = _fresh()
    save_events_to_db(
        conn,
        "m",
        [_kill(100.0, "blue", 1)] + [VodEvent("TURRET_DESTROYED", 200.0 + i, 200.0, side="red", confidence=1.0, dedup_key=f"t{i}") for i in range(9)],
    )
    r = _report(conn, {"events": [{"event_type": "KILL", "side": "blue", "game_clock_s": 100}]})
    assert r.overall_precision == 0.1
    assert r.event_metrics["TURRET_DESTROYED"].fp == 9


def test_coverage_declaration_bounds_invention_counting():
    conn = _fresh()
    save_events_to_db(
        conn,
        "m",
        [_kill(100.0, "blue", 1), VodEvent("TURRET_DESTROYED", 200.0, 200.0, side="red", confidence=1.0, dedup_key="t1")],
    )
    gt_kills_only = {
        "covered_event_types": ["KILL"],
        "events": [{"event_type": "KILL", "side": "blue", "game_clock_s": 100}],
    }
    r = _report(conn, gt_kills_only)
    assert "TURRET_DESTROYED" not in r.event_metrics
    gt_with_turrets = {
        "covered_event_types": ["KILL", "TURRET_DESTROYED"],
        "events": [{"event_type": "KILL", "side": "blue", "game_clock_s": 100}],
    }
    r = _report(conn, gt_with_turrets)
    assert r.event_metrics["TURRET_DESTROYED"].fp == 1
    assert r.overall_precision == 0.5


def test_event_stored_for_wrong_player_scores_zero():
    conn = _fresh()
    save_spell_events_to_db(
        conn,
        "m",
        [SpellEvent("red", 0, None, None, "ULT_USED", 100.0, 100.0, 100.0, 100.0, 100.0, None, None, "ult_pip", 1.0)],
    )
    gt = {"events": [{"event_type": "ULT_USED", "side": "red", "slot": 4, "game_clock_s": 100}]}
    r = _report(conn, gt)
    assert r.overall_f1 == 0.0
    assert r.event_metrics["ULT_USED"].tp == 0


def test_unread_scoreboard_snapshots_count_as_misses():
    conn = _fresh()
    save_hud_frames_to_db(conn, "m", [HUDFrameReading(0, 100.0, "IN_GAME", True, 100.0, 0.9, 1, 1, 0.9, 5000, 5000, 0.9, 0, 0, 0.9)])
    snaps = [{"game_clock_s": 100, "blue_kills": 1, "red_kills": 1, "blue_gold": 5000}] + [
        {"game_clock_s": 200 + 60 * i, "blue_kills": 5, "red_kills": 5, "blue_gold": 9000} for i in range(9)
    ]
    r = _report(conn, {"hud_snapshots": snaps})
    assert r.hud_kills_exact_rate == 0.1
    assert r.hud_gold_within_3pct_rate == 0.1
    assert (r.hud_snapshots_read, r.hud_snapshots_total) == (1, 10)


@pytest.mark.skipif(not (GF_CLIP.exists() and GF_TRUTH.exists()), reason="real clip or truth manifest not present")
def test_real_gf_clip_invented_turret_is_scored(tmp_path):
    import draftvision.cli as dv_cli

    db_file = tmp_path / "gf.db"
    rc = dv_cli.main(
        [
            "analyze-match",
            "--vod",
            str(GF_CLIP),
            "--profile",
            str(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml"),
            "--db",
            str(db_file),
            "--match-id",
            "m",
            "--fps",
            "1",
        ]
    )
    assert rc == 0
    conn = open_db(db_file)
    r = evaluate_match_from_file(conn, "m", GF_TRUTH)
    conn.close()
    # Turrets never move on this clip: covered type with zero truth rows must appear in the metrics.
    assert "TURRET_DESTROYED" in r.event_metrics
    assert r.event_metrics["TURRET_DESTROYED"].fp == 0
    # Types the manifest does not cover stay unjudged rather than counted as inventions.
    assert "SPELL_USED" not in r.event_metrics
    assert r.overall_precision == 1.0 and r.overall_recall == 1.0
    assert r.hud_snapshots_read == 6 and r.hud_snapshots_total == 6
    assert r.hud_kills_exact_rate == 1.0


def test_t0145_wide_window_rejected_and_bounded_window_counted_apart_with_width_error():
    """T-0145 (evalwin): 0-1200s vague windows score 0.0/0.0/None; bounded windows count in windowed_tp with width error."""
    gt = {
        "covered_event_types": ["TURRET_DESTROYED"],
        "events": [{"event_type": "TURRET_DESTROYED", "side": "red", "game_clock_s": t} for t in (200, 400, 700, 1100)],
    }
    # 1. Exact evalwin.py scenario: 4 turrets stored as "somewhere in 0-1200 s" -> MUST NOT count as found!
    conn = _fresh()
    save_events_to_db(
        conn,
        "m",
        [
            VodEvent(
                "TURRET_DESTROYED",
                None,
                1200.0,
                side="red",
                confidence=0.9,
                dedup_key=f"t:{i}",
                payload={"count": i, "clock_min_s": 0.0, "clock_max_s": 1200.0, "uncertain_window": True},
            )
            for i in range(1, 5)
        ],
    )
    r_wide = _report(conn, gt)
    assert r_wide.overall_precision == 0.0
    assert r_wide.overall_recall == 0.0
    assert r_wide.event_metrics["TURRET_DESTROYED"].mean_time_err_s is None
    assert r_wide.overall_timed_tp == 0 and r_wide.overall_windowed_tp == 0
    conn.close()

    # 2. Mix of 1 exact timed match (err=1.0s) and 1 bounded 20s cutaway window -> counted apart, error reflects width!
    conn2 = _fresh()
    save_events_to_db(
        conn2,
        "m",
        [
            VodEvent("TURRET_DESTROYED", 201.0, 201.0, side="red", confidence=0.95, dedup_key="t:1", payload={"count": 1}),
            VodEvent(
                "TURRET_DESTROYED",
                None,
                410.0,
                side="red",
                confidence=0.90,
                dedup_key="t:2",
                payload={"count": 2, "clock_min_s": 390.0, "clock_max_s": 410.0, "uncertain_window": True},
            ),
        ],
    )
    gt2 = {
        "covered_event_types": ["TURRET_DESTROYED"],
        "events": [
            {"event_type": "TURRET_DESTROYED", "side": "red", "game_clock_s": 200.0},
            {"event_type": "TURRET_DESTROYED", "side": "red", "game_clock_s": 400.0},
        ],
    }
    r_mix = _report(conn2, gt2)
    em = r_mix.event_metrics["TURRET_DESTROYED"]
    assert em.timed_tp == 1 and em.windowed_tp == 1 and em.tp == 2
    assert r_mix.overall_timed_tp == 1 and r_mix.overall_windowed_tp == 1
    assert em.mean_time_err_s == 10.5  # mean(1.0s timed err, 20.0s window width), never 0.5!
    conn2.close()
