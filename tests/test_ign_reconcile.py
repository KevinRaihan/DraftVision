"""T-0186: when draft, line-up and results readers disagree on a name, a draft misread is never
kept. The results screen prints each name clearly and binds every row, so its spelling is
authoritative; with no results reading the remaining readers must agree (by distinct sources) or the
name is NULL. Confidence always comes from a real reading. All player/team/hero names here are made
up (handoff rule 0)."""
import json
from pathlib import Path

import numpy as np

from draftvision.ocr.draft import (
    DraftResult,
    DraftSlot,
    HeroResolver,
    aggregate_draft_sequence,
    save_draft_to_db,
)
from draftvision.ocr.postgame import (
    PostGamePlayerRow,
    PostGameResult,
    reconcile_player_igns,
)
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parent.parent

# Made-up names. "Vex1or" is a misread of "Vexlor" (1 for l); they differ beyond case.
CORRECT = "Vexlor"
MISREAD = "Vex1or"


def _slot(side, i, ign=None, ign_conf=None):
    return DraftSlot(side=side, slot=i, ign=ign, hero=None, ign_confidence=ign_conf, hero_confidence=None)


def _result(blue0_ign=None, blue0_conf=None, red=None):
    return DraftResult(
        blue_team=None,
        red_team=None,
        blue_picks=[_slot("blue", 0, blue0_ign, blue0_conf)] + [_slot("blue", i) for i in range(1, 5)],
        red_picks=red if red is not None else [_slot("red", i) for i in range(5)],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )


def _pg(ign, conf, side="blue", slot=0):
    row = PostGamePlayerRow(side=side, slot=slot, ign=ign, confidence=conf, field_confidences={"ign": conf})
    return PostGameResult(
        rows=[row],
        blue_kills=None,
        red_kills=None,
        blue_gold=None,
        red_gold=None,
        winner_side=None,
        reconciled_with_hud=None,
    )


def _db(tmp_path, ign, conf):
    conn = open_db(tmp_path / "m.db")
    save_draft_to_db(conn, "m", _result(ign, conf), vod_time_s=10.0)
    return conn


def _stored(conn):
    return conn.execute(
        "SELECT ign, ign_confidence, ign_source FROM vod_players WHERE match_id='m' AND side='blue' AND slot=0"
    ).fetchone()


def test_results_screen_overrides_a_differing_draft_misread(tmp_path):
    """The draft misread scored 1.0 over few frames; the results screen prints the correct name.
    The results name is stored, never the draft misread (even at a lower results confidence)."""
    conn = _db(tmp_path, MISREAD, 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result(MISREAD, 1.0),
        lineup=None,
        postgame=_pg(CORRECT, 0.9),
        postgame_slots={("blue", 0): (0, CORRECT)},
    )
    ign, conf, src = _stored(conn)
    assert ign == CORRECT
    assert conf == 0.9
    assert src == "postgame"


def test_results_screen_overrides_a_lookalike_draft_read(tmp_path):
    """A lookalike that differs beyond case is still a different read: the results spelling wins."""
    conn = _db(tmp_path, "Mirelo", 0.9)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Mirelo", 0.9),
        lineup=None,
        postgame=_pg("Mire1o", 0.95),
        postgame_slots={("blue", 0): (0, "Mire1o")},
    )
    ign, conf, src = _stored(conn)
    assert ign == "Mire1o"
    assert conf == 0.95
    assert src == "postgame"


def test_results_casing_is_authoritative_for_the_identical_name(tmp_path):
    conn = _db(tmp_path, "vexlor", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("vexlor", 1.0),
        lineup=None,
        postgame=_pg("VEXLOR", 1.0),
        postgame_slots={("blue", 0): (0, "VEXLOR")},
    )
    ign, conf, src = _stored(conn)
    assert ign == "VEXLOR"
    assert conf == 1.0
    assert src == "postgame"


def test_agreeing_readers_keep_name_with_highest_real_confidence(tmp_path):
    """When every reader prints the same name, the results spelling is kept and the confidence is
    the highest real reading of that name (not lowered to the results score)."""
    conn = _db(tmp_path, CORRECT, 0.9)
    reconcile_player_igns(
        conn, "m",
        draft=_result(CORRECT, 0.9),
        lineup=_result(CORRECT, 0.8),
        postgame=_pg(CORRECT, 0.5),
        postgame_slots={("blue", 0): (0, CORRECT)},
    )
    ign, conf, src = _stored(conn)
    assert ign == CORRECT
    assert conf == 0.9
    assert src == "draft"


def test_no_results_agreeing_readers_keep_highest_real_confidence(tmp_path):
    conn = _db(tmp_path, CORRECT, 0.5)
    reconcile_player_igns(
        conn, "m",
        draft=_result(CORRECT, 0.5),
        lineup=_result(CORRECT, 0.8),
        postgame=None,
    )
    ign, conf, src = _stored(conn)
    assert ign == CORRECT
    assert conf == 0.8
    assert src == "lineup"


def test_no_results_disagreement_without_majority_stores_null(tmp_path):
    conn = _db(tmp_path, "Brannoc", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Brannoc", 1.0),
        lineup=_result("Zyphor", 0.8),
        postgame=None,
    )
    ign, conf, src = _stored(conn)
    assert ign is None
    assert conf is None
    assert src is None


def test_no_results_lookalikes_cluster_as_agreement(tmp_path):
    """Without a results reading, two lookalike spellings from different readers count as one
    agreeing cluster (similarity >= 0.85), so the higher-confidence spelling is kept, not NULL."""
    conn = _db(tmp_path, "Tarvo", 0.9)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Tarvo", 0.9),
        lineup=_result("Tarv0", 0.95),
        postgame=None,
    )
    ign, conf, src = _stored(conn)
    assert ign == "Tarv0"
    assert conf == 0.95
    assert src == "lineup"


def test_single_reader_is_never_reconciled(tmp_path):
    conn = _db(tmp_path, MISREAD, 1.0)
    reconcile_player_igns(conn, "m", draft=_result(MISREAD, 1.0), lineup=None, postgame=None)
    ign, conf, src = _stored(conn)
    assert ign == MISREAD
    assert conf == 1.0
    assert src == "draft"


def test_one_source_disagreeing_with_itself_is_not_cross_source_reconciled(tmp_path):
    """Two results rows bound to one slot still come from a single reader; with no second source
    the stored draft name is left alone (the distinct-source guard)."""
    conn = _db(tmp_path, MISREAD, 1.0)
    pg = PostGameResult(
        rows=[
            PostGamePlayerRow(side="blue", slot=0, ign=MISREAD, confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow(side="blue", slot=1, ign=CORRECT, confidence=0.9, field_confidences={"ign": 0.9}),
        ],
        blue_kills=None, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    reconcile_player_igns(
        conn, "m", draft=None, lineup=None, postgame=pg,
        postgame_slots={("blue", 0): (0, MISREAD), ("blue", 1): (0, CORRECT)},
    )
    ign, conf, src = _stored(conn)
    assert ign == MISREAD
    assert conf == 1.0
    assert src == "draft"


def test_confidence_comes_from_the_results_reading_not_a_fixed_number(tmp_path):
    conn = _db(tmp_path, MISREAD, 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result(MISREAD, 1.0),
        lineup=None,
        postgame=_pg(CORRECT, 0.42),
        postgame_slots={("blue", 0): (0, CORRECT)},
    )
    ign, conf, src = _stored(conn)
    assert ign == CORRECT
    assert conf == 0.42
    assert src == "postgame"


def test_pattern_misread_wins_aggregation_but_results_overrides(tmp_path):
    """One draft frame misreads a name at 1.0, another reads it correctly at 0.5. Aggregation alone
    keeps the minority misread at 1.0 (confidence tiebreak); with the correct name also on the
    results screen the stored name must end up correct or NULL, never the misread at 1.0."""
    seq = [(10.0, _result(MISREAD, 1.0)), (16.0, _result(CORRECT, 0.5))]
    agg = aggregate_draft_sequence(seq, resolver=HeroResolver([]))
    assert agg.blue_picks[0].ign == MISREAD
    assert agg.blue_picks[0].ign_confidence == 1.0

    conn = open_db(tmp_path / "m.db")
    save_draft_to_db(conn, "m", agg, vod_time_s=16.0)
    reconcile_player_igns(
        conn, "m", draft=agg, lineup=None, postgame=_pg(CORRECT, 0.9),
        postgame_slots={("blue", 0): (0, CORRECT)},
    )
    ign, conf, src = _stored(conn)
    assert ign in (CORRECT, None)
    assert not (ign == MISREAD and conf == 1.0)


def test_pipeline_reconciles_draft_misread_against_results_screen(tmp_path, monkeypatch):
    """End-to-end through analyze_match: removing or reversing the reconcile_player_igns call in the
    pipeline leaves the draft misread at 1.0, so this test fails."""
    from draftvision import pipeline
    from draftvision.profiles import load_profile
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps({"heroes": [{"name": "Zorb"}], "items": []}))

    frames = []
    for i, t in enumerate([10.0, 16.0, 100.0, 102.0, 104.0, 106.0, 200.0]):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:40, :40] = (min(255, int(t) * 2), 100, 50)
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(
        pipeline,
        "detect_profile_from_frame",
        lambda img, *a, **kw: (prof, []) if int(img[10, 10, 0]) >= 198 else (None, []),
    )

    def _obs(img, *a, frame_idx, vod_time_s, **kw):
        t = vod_time_s
        return SceneObservation(
            frame_idx=frame_idx,
            vod_time_s=t,
            clock_s=(t - 90.0) if 100.0 <= t <= 106.0 else None,
            clock_confidence=0.95 if 100.0 <= t <= 106.0 else 0.0,
            has_minimap=100.0 <= t <= 106.0,
            has_draft_ui=t in (10.0, 16.0),
            has_postgame_ui=t == 200.0,
        )

    monkeypatch.setattr(pipeline, "observe_frame", _obs)

    def _fake_draft(img, *_a, **_kw):
        t_approx = int(img[10, 10, 0]) // 2
        ign, conf = (MISREAD, 1.0) if t_approx <= 12 else (CORRECT, 0.5)
        b = [DraftSlot("blue", 0, ign, "Zorb", conf, 1.0, "exact")] + [
            DraftSlot("blue", i, None, None, None, None, None) for i in range(1, 5)
        ]
        r = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
        return DraftResult(None, None, b, r, [None] * 5, [None] * 5, None, None, None)

    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_draft)

    def _fake_postgame(img, *_a, **_kw):
        row = PostGamePlayerRow(
            side="blue", slot=0, ign=CORRECT, hero="Zorb",
            kills=1, deaths=2, assists=3, gold=10000,
            confidence=0.9, field_confidences={"ign": 0.9},
        )
        return PostGameResult([row], None, None, None, None, None, None)

    monkeypatch.setattr(pipeline, "parse_postgame_frame", _fake_postgame)

    db = tmp_path / "reconcile_e2e.db"
    summary = pipeline.analyze_match(
        vod="synthetic.mp4",
        profile_path="auto",
        profiles_dir=REPO_ROOT / "profiles",
        db_path=db,
        match_id="m186",
        fps=0.5,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=True,
    )
    assert summary.error is None
    conn = open_db(db)
    row = conn.execute(
        "SELECT ign, ign_confidence FROM vod_players WHERE match_id='m186' AND side='blue' AND slot=0"
    ).fetchone()
    conn.close()
    assert row is not None
    ign, conf = row
    assert ign == CORRECT
    assert not (ign == MISREAD and conf == 1.0)