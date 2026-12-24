"""T-0198: cross-screen IGN reconciliation without results-screen authority.

Every screen (draft, line-up, results) counts as one reading. Lookalikes after folding case,
spaces, punctuation, 1/I/l, 0/O, and short edge extra tokens agree and keep the clean mixed-case
spelling with the highest real confidence. A stored reading is never replaced by a lower-confidence
one (except when a strict multi-source majority overrides a lone misread). Real disagreements
without a strict majority store NULL. Missing confidence stays missing, never 0.0.
All player, team, and hero names here are made up (handoff rule 0).
"""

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
    _clean_card_label,
    reconcile_player_igns,
)
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parent.parent


def _slot(side, i, ign=None, ign_conf=None, hero=None, hero_conf=None):
    return DraftSlot(
        side=side,
        slot=i,
        ign=ign,
        hero=hero,
        ign_confidence=ign_conf,
        hero_confidence=hero_conf,
    )


def _result(blue0_ign=None, blue0_conf=None, *, blue_extra=None, red=None):
    blue = [_slot("blue", 0, blue0_ign, blue0_conf)] + [_slot("blue", i) for i in range(1, 5)]
    if blue_extra:
        for idx, (ign, conf) in blue_extra.items():
            blue[idx] = _slot("blue", idx, ign, conf)
    return DraftResult(
        blue_team=None,
        red_team=None,
        blue_picks=blue,
        red_picks=red if red is not None else [_slot("red", i) for i in range(5)],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )


def _pg(ign, conf, side="blue", slot=0, *, extra_rows=()):
    fc = {"ign": conf} if conf is not None else {}
    rows = [PostGamePlayerRow(side=side, slot=slot, ign=ign, confidence=conf, field_confidences=fc)]
    rows.extend(extra_rows)
    return PostGameResult(
        rows=rows,
        blue_kills=None,
        red_kills=None,
        blue_gold=None,
        red_gold=None,
        winner_side=None,
        reconciled_with_hud=None,
    )


def _db(tmp_path, ign, conf, *, blue_extra=None, red=None):
    conn = open_db(tmp_path / "m.db")
    save_draft_to_db(conn, "m", _result(ign, conf, blue_extra=blue_extra, red=red), vod_time_s=10.0)
    return conn


def _stored(conn, side="blue", slot=0):
    row = conn.execute(
        "SELECT ign, ign_confidence, ign_source FROM vod_players WHERE match_id='m' AND side=? AND slot=?",
        (side, slot),
    ).fetchone()
    return tuple(row) if row is not None else None


def test_lookalike_draft_and_results_agree_and_keep_mixed_case_highest_confidence(tmp_path):
    """Lookalikes after folding case and 1/I/l, 0/O agree and keep mixed-case at highest real confidence.

    Replaces T-0186's test_results_screen_overrides_a_lookalike_draft_read, which wrongly required
    an ALL-CAPS results reading to override a mixed-case draft reading.
    """
    # 1. Mixed-case draft vs ALL-CAPS 1/l lookalike results at equal confidence -> mixed-case draft wins.
    conn = _db(tmp_path, "Mirelo", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Mirelo", 1.0),
        lineup=None,
        postgame=_pg("MIRE1O", 1.0),
        postgame_slots={("blue", 0): (0, "MIRE1O")},
    )
    assert _stored(conn) == ("Mirelo", 1.0, "draft")
    conn.close()

    # 2. 1/I lookalike on mixed-case draft screen vs ALL-CAPS results screen at equal confidence -> draft keeps '1'.
    conn2 = open_db(tmp_path / "m2.db")
    dr2 = _result("K1NGRUN", 1.0, blue_extra={1: ("Talen", 1.0)})
    save_draft_to_db(conn2, "m", dr2, vod_time_s=10.0)
    pg2 = _pg(
        "KINGRUN", 1.0,
        extra_rows=(PostGamePlayerRow("blue", 1, ign="TALEN", confidence=1.0, field_confidences={"ign": 1.0}),),
    )
    reconcile_player_igns(
        conn2, "m",
        draft=dr2,
        lineup=None,
        postgame=pg2,
        postgame_slots={("blue", 0): (0, "KINGRUN"), ("blue", 1): (1, "TALEN")},
    )
    assert _stored(conn2, "blue", 0) == ("K1NGRUN", 1.0, "draft")
    assert _stored(conn2, "blue", 1) == ("Talen", 1.0, "draft")
    conn2.close()

    # 3. 0/O lookalike: mixed-case draft vs ALL-CAPS results at equal confidence -> mixed-case wins.
    conn3 = open_db(tmp_path / "m3.db")
    save_draft_to_db(conn3, "m", _result("Tarvo", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn3, "m",
        draft=_result("Tarvo", 1.0),
        lineup=None,
        postgame=_pg("TARV0", 1.0),
        postgame_slots={("blue", 0): (0, "TARV0")},
    )
    assert _stored(conn3) == ("Tarvo", 1.0, "draft")
    conn3.close()

    # 4. Opposite case: both mixed-case and results has strictly higher real confidence -> higher confidence wins.
    conn4 = open_db(tmp_path / "m4.db")
    save_draft_to_db(conn4, "m", _result("Mirelo", 0.8), vod_time_s=10.0)
    reconcile_player_igns(
        conn4, "m",
        draft=_result("Mirelo", 0.8),
        lineup=None,
        postgame=_pg("Mire1o", 0.95),
        postgame_slots={("blue", 0): (0, "Mire1o")},
    )
    assert _stored(conn4) == ("Mire1o", 0.95, "postgame")
    conn4.close()


def test_all_caps_results_never_clobbers_mixed_case_or_lowercase_spelling(tmp_path):
    """ALL-CAPS results screens lose player case; mixed/lowercase spellings are kept."""
    # Equal confidence lowercase vs ALL-CAPS -> lowercase kept.
    conn = _db(tmp_path, "vexlor", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("vexlor", 1.0),
        lineup=None,
        postgame=_pg("VEXLOR", 1.0),
        postgame_slots={("blue", 0): (0, "VEXLOR")},
    )
    assert _stored(conn) == ("vexlor", 1.0, "draft")
    conn.close()

    # Mixed-case draft (0.9) vs ALL-CAPS-only results screen (1.0) spelling the exact same letters -> keeps mixed case.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Kaelen", 0.9), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Kaelen", 0.9),
        lineup=None,
        postgame=_pg("KAELEN", 1.0),
        postgame_slots={("blue", 0): (0, "KAELEN")},
    )
    assert _stored(conn2) == ("Kaelen", 0.9, "draft")
    conn2.close()


def test_never_replace_higher_confidence_reading_with_lower_confidence(tmp_path):
    """A stored reading is never replaced by a lower-confidence reading from another screen."""
    conn = _db(tmp_path, "Vexlor", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Vexlor", 1.0),
        lineup=None,
        postgame=_pg("Vex1or", 0.42),
        postgame_slots={("blue", 0): (0, "Vex1or")},
    )
    assert _stored(conn) == ("Vexlor", 1.0, "draft")
    conn.close()

    # Stored ALL-CAPS on a mixed-case draft screen at 1.0 is never downgraded to mixed-case at 0.5.
    conn2 = open_db(tmp_path / "m2.db")
    dr_mixed = _result("DORIN", 1.0, blue_extra={1: ("Talen", 1.0)})
    save_draft_to_db(conn2, "m", dr_mixed, vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=dr_mixed,
        lineup=None,
        postgame=_pg("Dorin", 0.5),
        postgame_slots={("blue", 0): (0, "Dorin")},
    )
    assert _stored(conn2) == ("DORIN", 1.0, "draft")
    conn2.close()

    # Stored high-confidence reading in DB is never downgraded by lower-confidence lineup + postgame readings.
    conn2b = open_db(tmp_path / "m2b.db")
    save_draft_to_db(conn2b, "m", _result("Vexlor", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2b, "m",
        draft=None,
        lineup=_result("Vexlor", 0.5),
        postgame=_pg("Vexlor", 0.6),
        postgame_slots={("blue", 0): (0, "Vexlor")},
    )
    assert _stored(conn2b) == ("Vexlor", 1.0, "draft")
    conn2b.close()

    # Opposite case: higher real confidence from results replaces lower confidence from draft.
    conn3 = open_db(tmp_path / "m3.db")
    save_draft_to_db(conn3, "m", _result("Daren", 0.5), vod_time_s=10.0)
    reconcile_player_igns(
        conn3, "m",
        draft=_result("Daren", 0.5),
        lineup=None,
        postgame=_pg("Daren", 0.92),
        postgame_slots={("blue", 0): (0, "Daren")},
    )
    assert _stored(conn3) == ("Daren", 0.92, "postgame")
    conn3.close()


def test_confidence_comes_only_from_kept_exact_spelling(tmp_path):
    """Confidence is always a real reading of the kept spelling, never borrowed from another spelling."""
    conn = _db(tmp_path, "Vexlor", 0.9)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Vexlor", 0.9),
        lineup=_result("Vexlor", 0.8),
        postgame=_pg("Vexlor", 0.5),
        postgame_slots={("blue", 0): (0, "Vexlor")},
    )
    assert _stored(conn) == ("Vexlor", 0.9, "draft")
    conn.close()

    # Mixed-case 'Kaelen' kept at its own real 0.9, never borrowing 1.0 from ALL-CAPS 'KAELEN'.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Kaelen", 0.9), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Kaelen", 0.9),
        lineup=_result("KAELEN", 0.8),
        postgame=_pg("KAELEN", 1.0),
        postgame_slots={("blue", 0): (0, "KAELEN")},
    )
    assert _stored(conn2) == ("Kaelen", 0.9, "draft")
    conn2.close()


def test_clean_card_label_strips_edge_role_artifacts_and_preserves_spaced_single_letters():
    """Role-icon artifacts (digit+letter prefix, single lowercase suffix, letter+dot prefix) are stripped,
    while spaced single-letter names and normal two-word names stay intact."""
    assert _clean_card_label("1Z Dorin") == "Dorin"
    assert _clean_card_label("Corven e") == "Corven"
    assert _clean_card_label("V. Morv") == "Morv"
    assert _clean_card_label("Q A Z X") == "Q A Z X"
    assert _clean_card_label("Elder Vane") == "Elder Vane"


def test_reconcile_folds_extra_edge_tokens_and_internal_spaces_and_prefers_clean_spelling(tmp_path):
    """Extra text outside the name box (e.g. 'FE WEXIN', '1Z Dorin', 'Corven e') and internal spaces
    agree with the clean reading and never overwrite it."""
    cases = [
        ("Wexin", 1.0, "FE WEXIN", 0.5, "Wexin", 1.0, "draft"),
        ("Wexin", 0.9, "FE WEXIN", 1.0, "Wexin", 0.9, "draft"),
        ("Dorin", 1.0, "1Z Dorin", 1.0, "Dorin", 1.0, "draft"),
        ("Corven", 1.0, "Corven e", 1.0, "Corven", 1.0, "draft"),
        ("Q A Z X", 1.0, "QAZX", 1.0, "QAZX", 1.0, "postgame"),
    ]
    for idx, (d_ign, d_conf, p_ign, p_conf, exp_ign, exp_conf, exp_src) in enumerate(cases):
        conn = open_db(tmp_path / f"edge_{idx}.db")
        save_draft_to_db(conn, "m", _result(d_ign, d_conf), vod_time_s=10.0)
        reconcile_player_igns(
            conn, "m",
            draft=_result(d_ign, d_conf),
            lineup=None,
            postgame=_pg(p_ign, p_conf),
            postgame_slots={("blue", 0): (0, p_ign)},
        )
        assert _stored(conn) == (exp_ign, exp_conf, exp_src), f"case {idx} failed"
        conn.close()


def test_low_conf_single_char_typo_keeps_high_conf_but_equal_conf_disagreement_stores_null(tmp_path):
    """A 1-char OCR typo at low confidence (0.5 vs 1.0) does not replace or null a solid 1.0 read;
    an equal-confidence 1-char disagreement stores NULL."""
    # 1. Low-conf 1-char typo ('KOPN' at 0.5 vs 'Korn' at 1.0) -> keeps 'Korn' at 1.0.
    conn = _db(tmp_path, "Korn", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Korn", 1.0),
        lineup=None,
        postgame=_pg("KOPN", 0.5),
        postgame_slots={("blue", 0): (0, "KOPN")},
    )
    assert _stored(conn) == ("Korn", 1.0, "draft")
    conn.close()

    # 2. Equal-conf 1-char disagreement ('Korn' 1.0 vs 'KOPN' 1.0) -> NULL.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Korn", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Korn", 1.0),
        lineup=None,
        postgame=_pg("KOPN", 1.0),
        postgame_slots={("blue", 0): (0, "KOPN")},
    )
    assert _stored(conn2) == (None, None, None)
    conn2.close()

    # 3. 3-char equal-conf disagreement ('QPL' 1.0 vs 'XPL' 1.0) -> NULL.
    conn3 = open_db(tmp_path / "m3.db")
    save_draft_to_db(conn3, "m", _result("QPL", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn3, "m",
        draft=_result("QPL", 1.0),
        lineup=None,
        postgame=_pg("XPL", 1.0),
        postgame_slots={("blue", 0): (0, "XPL")},
    )
    assert _stored(conn3) == (None, None, None)
    conn3.close()


def test_non_lookalike_letter_diff_on_long_name_at_equal_conf_stores_null(tmp_path):
    """A 1-letter non-lookalike difference (e.g. 'v' vs 'y') at equal confidence is a real disagreement -> NULL."""
    conn = _db(tmp_path, "vorniklen", 0.5)
    reconcile_player_igns(
        conn, "m",
        draft=_result("vorniklen", 0.5),
        lineup=None,
        postgame=_pg("YORNIKLEN", 0.5),
        postgame_slots={("blue", 0): (0, "YORNIKLEN")},
    )
    assert _stored(conn) == (None, None, None)
    conn.close()

    # Same at 1.0 vs 1.0: real disagreement on a non-lookalike letter stores NULL rather than guessing.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("VornTzy", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("VornTzy", 1.0),
        lineup=None,
        postgame=_pg("VORNIZY", 1.0),
        postgame_slots={("blue", 0): (0, "VORNIZY")},
    )
    assert _stored(conn2) == (None, None, None)
    conn2.close()


def test_no_results_agreeing_readers_keep_highest_real_confidence(tmp_path):
    conn = _db(tmp_path, "Vexlor", 0.5)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Vexlor", 0.5),
        lineup=_result("Vexlor", 0.8),
        postgame=None,
    )
    assert _stored(conn) == ("Vexlor", 0.8, "lineup")
    conn.close()


def test_real_disagreement_without_majority_stores_null(tmp_path):
    """Two readers genuinely disagreeing without a multi-source majority store NULL."""
    conn = _db(tmp_path, "Brannoc", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Brannoc", 1.0),
        lineup=_result("Zyphor", 0.8),
        postgame=None,
    )
    assert _stored(conn) == (None, None, None)
    conn.close()

    # Draft misread vs unrelated results name (1 vs 1) stores NULL even when results conf is 0.5 or 0.9.
    for idx, pg_conf in enumerate((0.9, 0.5)):
        conn2 = open_db(tmp_path / f"dis_{idx}.db")
        save_draft_to_db(conn2, "m", _result("Zelmar", 1.0), vod_time_s=10.0)
        reconcile_player_igns(
            conn2, "m",
            draft=_result("Zelmar", 1.0),
            lineup=None,
            postgame=_pg("Qx9", pg_conf),
            postgame_slots={("blue", 0): (0, "Qx9")},
        )
        assert _stored(conn2) == (None, None, None)
        conn2.close()


def test_two_of_three_independent_readers_override_lone_draft_misread(tmp_path):
    """When line-up and results agree (2 distinct sources) against a lone draft misread, majority wins."""
    conn = _db(tmp_path, "Zelmar", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Zelmar", 1.0),
        lineup=_result("QX9", 0.8),
        postgame=_pg("QX9", 0.9),
        postgame_slots={("blue", 0): (0, "QX9")},
    )
    assert _stored(conn) == ("QX9", 0.9, "postgame")
    conn.close()


def test_pattern_misread_wins_aggregation_and_cross_screen_reconcile_never_keeps_it(tmp_path):
    """One draft frame misreads 'Zelmar' at 1.0, another reads 'Qx9' at 0.5. Aggregation keeps the
    misread at 1.0; cross-screen reconciliation stores NULL (1 vs 1) or 'Qx9' (2 vs 1 with line-up)."""
    seq = [(10.0, _result("Zelmar", 1.0)), (16.0, _result("Qx9", 0.5))]
    agg = aggregate_draft_sequence(seq, resolver=HeroResolver([]))
    assert agg.blue_picks[0].ign == "Zelmar"
    assert agg.blue_picks[0].ign_confidence == 1.0

    # 1 vs 1 (draft vs results): NULL, never the draft misread at 1.0.
    conn1 = open_db(tmp_path / "m1.db")
    save_draft_to_db(conn1, "m", agg, vod_time_s=16.0)
    reconcile_player_igns(
        conn1, "m", draft=agg, lineup=None, postgame=_pg("Qx9", 0.9),
        postgame_slots={("blue", 0): (0, "Qx9")},
    )
    assert _stored(conn1) == (None, None, None)
    conn1.close()

    # 2 vs 1 (line-up + results vs draft): stores 'Qx9' at its real confidence.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", agg, vod_time_s=16.0)
    reconcile_player_igns(
        conn2, "m", draft=agg, lineup=_result("Qx9", 0.8), postgame=_pg("Qx9", 0.9),
        postgame_slots={("blue", 0): (0, "Qx9")},
    )
    assert _stored(conn2) == ("Qx9", 0.9, "postgame")
    conn2.close()


def test_missing_confidence_stays_missing_and_does_not_count_as_reading(tmp_path):
    """A reading whose confidence is None must stay missing (never coerced to 0.0) and not count."""
    conn = _db(tmp_path, "Kaelen", 0.9)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Kaelen", 0.9),
        lineup=None,
        postgame=_pg("Zyphor", None),
        postgame_slots={("blue", 0): (0, "Zyphor")},
    )
    assert _stored(conn) == ("Kaelen", 0.9, "draft")
    conn.close()

    # A draft reading with missing confidence must NOT count as a second reading (nor turn into 0.0).
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Kaelen", 0.9), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Kaelen", None),
        lineup=None,
        postgame=_pg("Zyphor", 0.9),
        postgame_slots={("blue", 0): (0, "Zyphor")},
    )
    assert _stored(conn2) == ("Kaelen", 0.9, "draft")
    conn2.close()


def test_single_reader_is_never_reconciled(tmp_path):
    conn = _db(tmp_path, "Zelmar", 1.0)
    reconcile_player_igns(conn, "m", draft=_result("Zelmar", 1.0), lineup=None, postgame=None)
    assert _stored(conn) == ("Zelmar", 1.0, "draft")
    conn.close()


def test_one_source_disagreeing_with_itself_is_not_cross_source_reconciled(tmp_path):
    """Two results rows bound to one slot still come from a single reader; stored draft name is untouched."""
    conn = _db(tmp_path, "Zelmar", 1.0)
    pg = PostGameResult(
        rows=[
            PostGamePlayerRow(side="blue", slot=0, ign="Zelmar", confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow(side="blue", slot=1, ign="Qx9", confidence=0.9, field_confidences={"ign": 0.9}),
        ],
        blue_kills=None, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    reconcile_player_igns(
        conn, "m", draft=None, lineup=None, postgame=pg,
        postgame_slots={("blue", 0): (0, "Zelmar"), ("blue", 1): (0, "Qx9")},
    )
    assert _stored(conn) == ("Zelmar", 1.0, "draft")
    conn.close()


def test_empty_results_name_is_ignored_and_never_blanks_draft_name(tmp_path):
    """Guard 1 (missed in r5): an empty/whitespace results IGN must be skipped, never clearing draft IGN."""
    conn = _db(tmp_path, "Talen", 0.95)
    for bad_ign in ("", "   "):
        reconcile_player_igns(
            conn, "m",
            draft=_result("Talen", 0.95),
            lineup=None,
            postgame=_pg(bad_ign, 1.0),
            postgame_slots={("blue", 0): (0, bad_ign)},
        )
        assert _stored(conn) == ("Talen", 0.95, "draft")
    conn.close()


def test_results_row_binds_to_mapped_canonical_slot_not_raw_row_slot(tmp_path):
    """Guard 2 (missed in r5): reversed red-side results rows must bind to mapped target_slot, not row.slot."""
    red_picks = [
        _slot("red", 0, "Orin", 1.0),
        _slot("red", 1, None, None),
        _slot("red", 2, None, None),
        _slot("red", 3, None, None),
        _slot("red", 4, "Solvik", 1.0),
    ]
    conn = _db(tmp_path, None, None, red=red_picks)
    pg = PostGameResult(
        rows=[
            PostGamePlayerRow(side="red", slot=0, ign="SOLVIK", confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow(side="red", slot=4, ign="ORIN", confidence=1.0, field_confidences={"ign": 1.0}),
        ],
        blue_kills=None, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    reconcile_player_igns(
        conn, "m",
        draft=_result(None, None, red=red_picks),
        lineup=None,
        postgame=pg,
        postgame_slots={("red", 0): (4, "Solvik"), ("red", 4): (0, "Orin")},
    )
    assert _stored(conn, "red", 0) == ("Orin", 1.0, "draft")
    assert _stored(conn, "red", 4) == ("Solvik", 1.0, "draft")
    conn.close()


def test_unmapped_results_row_is_ignored_and_never_falls_back_to_raw_row_slot(tmp_path):
    """Guard 3 (missed in r5): a results row missing from postgame_slots (or mapped to None) is ignored."""
    conn = _db(tmp_path, "Talen", 1.0, blue_extra={1: ("Morven", 1.0)})
    pg = PostGameResult(
        rows=[
            PostGamePlayerRow(side="blue", slot=0, ign="ZYPHOR", confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow(side="blue", slot=1, ign="BRANNOC", confidence=1.0, field_confidences={"ign": 1.0}),
        ],
        blue_kills=None, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    # Row 0 is omitted from postgame_slots; row 1 maps to target_slot=None. Neither may corrupt draft slots.
    reconcile_player_igns(
        conn, "m",
        draft=_result("Talen", 1.0, blue_extra={1: ("Morven", 1.0)}),
        lineup=None,
        postgame=pg,
        postgame_slots={("blue", 1): (None, "BRANNOC")},
    )
    assert _stored(conn, "blue", 0) == ("Talen", 1.0, "draft")
    assert _stored(conn, "blue", 1) == ("Morven", 1.0, "draft")
    conn.close()


def test_pipeline_passes_draft_lineup_and_results_to_reconcile_player_igns(tmp_path, monkeypatch):
    """Guard 4 (missed in r5) + end-to-end pipeline wiring:
    - blue[0]: draft misreads 'Zelmar' (1.0), line-up ('QX9', 0.8) + results ('QX9', 0.9) agree -> 'QX9'.
      Dropping lineup=lu_res or postgame=postgame_result or reconcile_player_igns fails this check.
    - blue[1]: draft reads 'Brannoc' (1.0), line-up has no IGN, results reads 'Zyphor' (0.9) -> NULL.
      Dropping draft=agg_draft or save_postgame_to_db's returned mapping fails this check.
    """
    from draftvision import pipeline
    from draftvision.profiles import load_profile
    from draftvision.scene import SceneObservation
    from draftvision.video import Frame

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    cat = tmp_path / "catalog.json"
    heroes = ["Zorb", "Valk", "Nyx", "Krag", "Luma"]
    cat.write_text(json.dumps({"heroes": [{"name": h} for h in heroes], "items": []}))

    frames = []
    for i, t in enumerate([10.0, 16.0, 50.0, 100.0, 102.0, 104.0, 106.0, 200.0]):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        img[:40, :40] = (min(255, int(t)), 100, 50)
        frames.append(Frame(index=i, vod_time_s=t, image_bgr=img))

    monkeypatch.setattr(pipeline, "stream_frames", lambda *a, **kw: iter(frames))
    monkeypatch.setattr(
        pipeline,
        "detect_profile_from_frame",
        lambda img, *a, **kw: (prof, []) if int(img[10, 10, 0]) >= 99 else (None, []),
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
            has_lineup_ui=t == 50.0,
            has_postgame_ui=t == 200.0,
        )

    monkeypatch.setattr(pipeline, "observe_frame", _obs)

    def _fake_draft(img, *_a, **_kw):
        t_approx = int(img[10, 10, 0])
        b0_ign, b0_conf = ("Zelmar", 1.0) if t_approx <= 12 else ("QX9", 0.5)
        b = [
            DraftSlot("blue", 0, b0_ign, "Zorb", b0_conf, 1.0, "exact"),
            DraftSlot("blue", 1, "Brannoc", "Valk", 1.0, 1.0, "exact"),
            DraftSlot("blue", 2, "Talen", "Nyx", 1.0, 1.0, "exact"),
            DraftSlot("blue", 3, "Morven", "Krag", 1.0, 1.0, "exact"),
            DraftSlot("blue", 4, "Orin", "Luma", 1.0, 1.0, "exact"),
        ]
        r = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
        return DraftResult(None, None, b, r, [None] * 5, [None] * 5, None, None, None)

    monkeypatch.setattr(pipeline, "parse_draft_frame", _fake_draft)

    def _fake_lineup(img, *_a, **_kw):
        # Must match >= 5 heroes so pipeline keeps lineup_result.
        b = [
            DraftSlot("blue", 0, "QX9", "Zorb", 0.8, 0.95, "lineup_portrait"),
            DraftSlot("blue", 1, None, "Valk", None, 0.95, "lineup_portrait"),
            DraftSlot("blue", 2, "TALEN", "Nyx", 0.9, 0.95, "lineup_portrait"),
            DraftSlot("blue", 3, "MORVEN", "Krag", 0.9, 0.95, "lineup_portrait"),
            DraftSlot("blue", 4, "ORIN", "Luma", 0.9, 0.95, "lineup_portrait"),
        ]
        r = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
        return DraftResult(None, None, b, r, [None] * 5, [None] * 5, None, None, None)

    monkeypatch.setattr(pipeline, "parse_lineup_frame", _fake_lineup)

    def _fake_postgame(img, *_a, **_kw):
        rows = [
            PostGamePlayerRow(
                side="blue", slot=0, ign="QX9", hero="Zorb",
                kills=3, deaths=1, assists=4, gold=11000,
                confidence=0.9, field_confidences={"ign": 0.9},
            ),
            PostGamePlayerRow(
                side="blue", slot=1, ign="Zyphor", hero="Valk",
                kills=1, deaths=2, assists=5, gold=9500,
                confidence=0.9, field_confidences={"ign": 0.9},
            ),
            PostGamePlayerRow(
                side="blue", slot=2, ign="TALEN", hero="Nyx",
                kills=2, deaths=2, assists=6, gold=10000,
                confidence=1.0, field_confidences={"ign": 1.0},
            ),
            PostGamePlayerRow(
                side="blue", slot=3, ign="MORVEN", hero="Krag",
                kills=4, deaths=0, assists=3, gold=12000,
                confidence=1.0, field_confidences={"ign": 1.0},
            ),
            PostGamePlayerRow(
                side="blue", slot=4, ign="ORIN", hero="Luma",
                kills=0, deaths=3, assists=9, gold=8000,
                confidence=1.0, field_confidences={"ign": 1.0},
            ),
        ]
        return PostGameResult(rows, None, None, None, None, None, None)

    monkeypatch.setattr(pipeline, "parse_postgame_frame", _fake_postgame)

    class _StubVision:
        total_reads = 0
        empty_reads = 0

        def read_boxes(self, *_a, **_kw):
            return []

        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    db = tmp_path / "reconcile_e2e.db"
    summary = pipeline.analyze_match(
        vod="synthetic.mp4",
        profile_path="auto",
        profiles_dir=REPO_ROOT / "profiles",
        db_path=db,
        match_id="m198",
        fps=0.5,
        catalog_path=cat,
        heroes_dir=tmp_path / "no_heroes",
        enable_spells=False,
        enable_items=False,
        enable_minimap=False,
        enable_draft=True,
        enable_postgame=True,
        vision_engine=_StubVision(),
    )
    assert summary.error is None
    conn = open_db(db)
    rows = {
        slot: (ign, conf, src)
        for slot, ign, conf, src in conn.execute(
            "SELECT slot, ign, ign_confidence, ign_source FROM vod_players WHERE match_id='m198' AND side='blue'"
        ).fetchall()
    }
    conn.close()
    assert rows[0] == ("QX9", 0.9, "postgame")
    assert rows[1] == (None, None, None)
    assert rows[2] == ("Talen", 1.0, "draft")


def test_t0205_folded_lookalike_keeps_digits_and_case_from_distinguishable_screen(tmp_path):
    """T-0205 M1: when spellings agree only through folding (1/I/l, 0/O, case), take those characters
    from a screen that can tell them apart, whatever the capitals-only reading's confidence."""
    # 1. Draft V1PER 0.97 (mixed-case screen) + line-up VIPER 1.0 (capitals-only) -> V1PER 0.97.
    conn1 = open_db(tmp_path / "m1.db")
    dr1 = _result("V1PER", 0.97, blue_extra={1: ("Talen", 1.0)})
    lu1 = _result("VIPER", 1.0, blue_extra={1: ("TALEN", 1.0)})
    save_draft_to_db(conn1, "m", dr1, vod_time_s=10.0)
    reconcile_player_igns(conn1, "m", draft=dr1, lineup=lu1, postgame=None)
    assert _stored(conn1, "blue", 0) == ("V1PER", 0.97, "draft")
    conn1.close()

    # 1b. With no screen printing lower case, keep the higher-confidence reading as is (T-0209).
    conn1b = open_db(tmp_path / "m1b.db")
    save_draft_to_db(conn1b, "m", _result("V1PER", 0.97), vod_time_s=10.0)
    reconcile_player_igns(conn1b, "m", draft=_result("V1PER", 0.97), lineup=_result("VIPER", 1.0), postgame=None)
    assert _stored(conn1b) == ("VIPER", 1.0, "lineup")
    conn1b.close()

    # 2. Draft V1PER 1.0 + line-up VIPER 1.0 -> V1PER 1.0.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("V1PER", 1.0), vod_time_s=10.0)
    reconcile_player_igns(conn2, "m", draft=_result("V1PER", 1.0), lineup=_result("VIPER", 1.0), postgame=None)
    assert _stored(conn2) == ("V1PER", 1.0, "draft")
    conn2.close()

    # 3. Draft Bl1tz 0.98 + line-up BLITZ 1.0 + results BLITZ 1.0 -> Bl1tz 0.98 (both digit and case kept).
    conn3 = open_db(tmp_path / "m3.db")
    dr3 = _result("Bl1tz", 0.98, blue_extra={1: ("Talen", 1.0)})
    lu3 = _result("BLITZ", 1.0, blue_extra={1: ("TALEN", 1.0)})
    pg3 = _pg(
        "BLITZ", 1.0,
        extra_rows=(PostGamePlayerRow("blue", 1, ign="TALEN", confidence=1.0, field_confidences={"ign": 1.0}),),
    )
    save_draft_to_db(conn3, "m", dr3, vod_time_s=10.0)
    reconcile_player_igns(
        conn3, "m", draft=dr3, lineup=lu3, postgame=pg3,
        postgame_slots={("blue", 0): (0, "BLITZ"), ("blue", 1): (1, "TALEN")},
    )
    assert _stored(conn3, "blue", 0) == ("Bl1tz", 0.98, "draft")
    conn3.close()

    # 4. 0/O folding: draft Tarv0 0.85 + line-up TARVO 1.0 -> Tarv0 0.85; draft T0REN 0.92 + line-up TOREN 1.0 -> T0REN.
    conn4 = open_db(tmp_path / "m4.db")
    dr4 = _result("Tarv0", 0.85, blue_extra={1: ("T0REN", 0.92)})
    lu4 = _result("TARVO", 1.0, blue_extra={1: ("TOREN", 1.0)})
    save_draft_to_db(conn4, "m", dr4, vod_time_s=10.0)
    reconcile_player_igns(conn4, "m", draft=dr4, lineup=lu4, postgame=None)
    assert _stored(conn4, "blue", 0) == ("Tarv0", 0.85, "draft")
    assert _stored(conn4, "blue", 1) == ("T0REN", 0.92, "draft")
    conn4.close()

    # 5. Stored capitals-only line-up reading ('BLITZ', 1.0) is refined when draft reads 'Bl1tz' 0.98.
    from draftvision.ocr.draft import save_lineup_to_db

    conn5 = open_db(tmp_path / "m5.db")
    save_lineup_to_db(conn5, "m", _result("BLITZ", 1.0), vod_time_s=20.0)
    reconcile_player_igns(conn5, "m", draft=_result("Bl1tz", 0.98), lineup=_result("BLITZ", 1.0), postgame=None)
    assert _stored(conn5) == ("Bl1tz", 0.98, "draft")
    conn5.close()

    # 5b. Stored capitals-only 'VIPER' 1.0 is refined to 'V1PER' 0.97 by a mixed-case draft screen.
    conn5b = open_db(tmp_path / "m5b.db")
    lu5b = _result("VIPER", 1.0, blue_extra={1: ("TALEN", 1.0)})
    dr5b = _result("V1PER", 0.97, blue_extra={1: ("Talen", 1.0)})
    save_lineup_to_db(conn5b, "m", lu5b, vod_time_s=20.0)
    reconcile_player_igns(conn5b, "m", draft=dr5b, lineup=lu5b, postgame=None)
    assert _stored(conn5b, "blue", 0) == ("V1PER", 0.97, "draft")
    conn5b.close()

    # 5c. Stored capitals-only 'V1PER' 1.0 is refined to 'VIPER' 0.97 by a mixed-case screen.
    conn5c = open_db(tmp_path / "m5c.db")
    lu5c = _result("V1PER", 1.0, blue_extra={1: ("TALEN", 1.0)})
    dr5c = _result("VIPER", 0.97, blue_extra={1: ("Talen", 1.0)})
    save_lineup_to_db(conn5c, "m", lu5c, vod_time_s=20.0)
    reconcile_player_igns(conn5c, "m", draft=dr5c, lineup=lu5c, postgame=None)
    assert _stored(conn5c, "blue", 0) == ("VIPER", 0.97, "draft")
    conn5c.close()

    # 6. Opposite case A: no screen can distinguish case/digits -> capitals reading kept at highest confidence.
    conn6 = open_db(tmp_path / "m6.db")
    save_draft_to_db(conn6, "m", _result("VEXLOR", 0.9), vod_time_s=10.0)
    reconcile_player_igns(conn6, "m", draft=_result("VEXLOR", 0.9), lineup=_result("VEXLOR", 1.0), postgame=None)
    assert _stored(conn6) == ("VEXLOR", 1.0, "lineup")
    conn6.close()

    # 7. Opposite case B: mixed-case draft reads 'VIPER' 0.97, capitals-only line-up hallucinates 'V1PER' 1.0 -> VIPER kept.
    conn7 = open_db(tmp_path / "m7.db")
    dr7 = _result("VIPER", 0.97, blue_extra={1: ("Talen", 1.0)})
    lu7 = _result("V1PER", 1.0, blue_extra={1: ("TALEN", 1.0)})
    save_draft_to_db(conn7, "m", dr7, vod_time_s=10.0)
    reconcile_player_igns(conn7, "m", draft=dr7, lineup=lu7, postgame=None)
    assert _stored(conn7, "blue", 0) == ("VIPER", 0.97, "draft")
    conn7.close()

    # 8. Opposite case C: a low-confidence mixed-case 1-char typo ('Kopn' 0.5) does NOT agree by folding with 'KORN' (1.0),
    #    so the distinguishable-screen refinement must NOT let the typo override the solid 1.0 read.
    conn8 = open_db(tmp_path / "m8.db")
    save_draft_to_db(conn8, "m", _result("Kopn", 0.5), vod_time_s=10.0)
    reconcile_player_igns(
        conn8, "m",
        draft=_result("Kopn", 0.5),
        lineup=None,
        postgame=_pg("KORN", 1.0),
        postgame_slots={("blue", 0): (0, "KORN")},
    )
    assert _stored(conn8) == ("KORN", 1.0, "postgame")
    conn8.close()


def test_t0205_blank_draft_or_lineup_name_is_not_a_reading(tmp_path):
    """Rule 1 (r6 miss): whitespace-only draft/line-up IGN must be ignored, not counted as a disagreeing source."""
    conn = _db(tmp_path, "Talen", 0.9)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Talen", 0.9),
        lineup=_result("   ", 1.0),
        postgame=None,
    )
    assert _stored(conn) == ("Talen", 0.9, "draft")
    conn.close()

    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Talen", 0.9), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("   ", 1.0),
        lineup=_result("Talen", 0.9),
        postgame=None,
    )
    assert _stored(conn2) == ("Talen", 0.9, "draft")
    conn2.close()


def test_t0205_edge_token_longer_than_three_chars_does_not_agree(tmp_path):
    """Rule 2 (r6 miss): only short (<=3 alnum) edge tokens fold as role-icon noise; 4+ char extra words disagree."""
    conn = _db(tmp_path, "Vexlor", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Vexlor", 1.0),
        lineup=None,
        postgame=_pg("ZORV VEXLOR", 1.0),
        postgame_slots={("blue", 0): (0, "ZORV VEXLOR")},
    )
    assert _stored(conn) == (None, None, None)
    conn.close()

    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Vexlor", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Vexlor", 1.0),
        lineup=None,
        postgame=_pg("VEXLOR ZORV", 1.0),
        postgame_slots={("blue", 0): (0, "VEXLOR ZORV")},
    )
    assert _stored(conn2) == (None, None, None)
    conn2.close()


def test_t0205_single_edit_rule_does_not_apply_to_short_names_under_four_chars(tmp_path):
    """Rule 3 (r6 miss): a 3-char tag differing by 1 letter (even at 1.0 vs 0.5) must NOT agree -> NULL."""
    conn = _db(tmp_path, "QPL", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("QPL", 1.0),
        lineup=None,
        postgame=_pg("XPL", 0.5),
        postgame_slots={("blue", 0): (0, "XPL")},
    )
    assert _stored(conn) == (None, None, None)
    conn.close()


def test_t0205_single_edit_rejects_two_edits_when_lengths_differ(tmp_path):
    """Rule 4 (r6 miss): differing-length strings with 2 edits ('Vexd' vs 'Vexxy') must NOT agree -> NULL."""
    conn = _db(tmp_path, "Vexd", 1.0)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Vexd", 1.0),
        lineup=None,
        postgame=_pg("Vexxy", 0.5),
        postgame_slots={("blue", 0): (0, "Vexxy")},
    )
    assert _stored(conn) == (None, None, None)
    conn.close()

    # Opposite case: genuine 1-edit insertion ('Vexd' 1.0 vs 'Vexad' 0.5) agrees and keeps 'Vexd'.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Vexd", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Vexd", 1.0),
        lineup=None,
        postgame=_pg("Vexad", 0.5),
        postgame_slots={("blue", 0): (0, "Vexad")},
    )
    assert _stored(conn2) == ("Vexd", 1.0, "draft")
    conn2.close()


def test_t0205_bridging_reading_merges_clusters(tmp_path):
    """Rule 5 (r6 miss): a 3rd reading agreeing with 2 separate clusters merges them instead of letting
    an unmerged 2-vs-1 subset override the higher-confidence reading in the second cluster."""
    # 'Koran' (0.70) and 'Zoren' (0.95) differ by 2 edits (separate clusters).
    # 'Koren' (0.40) is 1 edit from both with gap >= 0.25 -> merges into 1 cluster -> 'Zoren' (0.95) wins.
    conn = _db(tmp_path, "Koran", 0.70)
    reconcile_player_igns(
        conn, "m",
        draft=_result("Koran", 0.70),
        lineup=_result("Zoren", 0.95),
        postgame=_pg("Koren", 0.40),
        postgame_slots={("blue", 0): (0, "Koren")},
    )
    assert _stored(conn) == ("Zoren", 0.95, "lineup")
    conn.close()


def test_t0205_lower_case_wins_at_equal_confidence_over_higher_ranked_source(tmp_path):
    """Rule 6 (r6 miss): at equal confidence across two mixed-case screens, a reading containing
    lowercase letters beats an ALL-CAPS spelling even when the ALL-CAPS spelling came from draft."""
    conn = open_db(tmp_path / "m.db")
    dr = _result("KORN", 1.0, blue_extra={1: ("Talen", 1.0)})
    lu = _result("Korn", 1.0, blue_extra={1: ("Talen", 1.0)})
    save_draft_to_db(conn, "m", dr, vod_time_s=10.0)
    reconcile_player_igns(conn, "m", draft=dr, lineup=lu, postgame=None)
    assert _stored(conn, "blue", 0) == ("Korn", 1.0, "lineup")
    conn.close()


def test_t0205_clean_card_label_runs_multiple_passes():
    """Rule 7 (r6 miss): stacked leading role artifacts ('V F1 Dorin') require >1 pass to strip completely."""
    assert _clean_card_label("V F1 Dorin") == "Dorin"
    assert _clean_card_label("Dorin 21 e") == "Dorin"


def test_t0209_capitals_only_screens_keep_highest_confidence_not_lower_conf_digit(tmp_path):
    """T-0209 M1: when no screen prints lower case, keep the highest-confidence reading as is
    and never replace a stored reading with a lower-confidence digit misread."""
    # 1. Draft BOOM 1.0 + line-up B0OM 0.90 -> BOOM 1.0.
    conn1 = _db(tmp_path, "BOOM", 1.0)
    reconcile_player_igns(conn1, "m", draft=_result("BOOM", 1.0), lineup=_result("B0OM", 0.90), postgame=None)
    assert _stored(conn1) == ("BOOM", 1.0, "draft")
    conn1.close()

    # 2. Draft BOOM 1.0 + results BOOM 0.99 + line-up B0OM 0.70 -> BOOM 1.0.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("BOOM", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("BOOM", 1.0),
        lineup=_result("B0OM", 0.70),
        postgame=_pg("BOOM", 0.99),
        postgame_slots={("blue", 0): (0, "BOOM")},
    )
    assert _stored(conn2) == ("BOOM", 1.0, "draft")
    conn2.close()

    # 3. Draft MILO 1.0 + line-up M1LO 0.60 -> MILO 1.0.
    conn3 = open_db(tmp_path / "m3.db")
    save_draft_to_db(conn3, "m", _result("MILO", 1.0), vod_time_s=10.0)
    reconcile_player_igns(conn3, "m", draft=_result("MILO", 1.0), lineup=_result("M1LO", 0.60), postgame=None)
    assert _stored(conn3) == ("MILO", 1.0, "draft")
    conn3.close()

    # 4. Stored capitals-only line-up BOOM 1.0 is NEVER replaced by lower-conf capitals-only readings (B0OM 0.90).
    from draftvision.ocr.draft import save_lineup_to_db

    conn4 = open_db(tmp_path / "m4.db")
    save_lineup_to_db(conn4, "m", _result("BOOM", 1.0), vod_time_s=20.0)
    reconcile_player_igns(
        conn4, "m",
        draft=_result("B0OM", 0.90),
        lineup=None,
        postgame=_pg("B0OM", 0.90),
        postgame_slots={("blue", 0): (0, "B0OM")},
    )
    assert _stored(conn4) == ("BOOM", 1.0, "lineup")
    conn4.close()


def test_t0209_caps_refinement_requires_folded_equality_and_true_caps_only_source(tmp_path):
    """T-0209 M2: caps refinement must only fire when the new spelling folds equal to the stored
    spelling AND the stored capitals reading did not already come from a mixed-case screen."""
    from draftvision.ocr.draft import save_lineup_to_db

    # 1. Stored capitals-only 'ZOREN' 1.0 must NOT be replaced at lower confidence by a non-folded name ('Koran' 0.85).
    conn1 = open_db(tmp_path / "m1.db")
    save_lineup_to_db(conn1, "m", _result("ZOREN", 1.0), vod_time_s=20.0)
    reconcile_player_igns(
        conn1, "m",
        draft=_result("Koran", 0.85),
        lineup=None,
        postgame=_pg("Koran", 0.80),
        postgame_slots={("blue", 0): (0, "Koran")},
    )
    assert _stored(conn1) == ("ZOREN", 1.0, "lineup")
    conn1.close()

    # 2. Stored capitals 'DORIN' 1.0 from a mixed-case draft screen (slot 1 'Talen') is NOT capitals-only,
    #    so lower-confidence mixed-case readings ('Dorin' 0.80) must NOT replace it.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("DORIN", 1.0, blue_extra={1: ("Talen", 1.0)}), vod_time_s=10.0)
    # Pass draft with slot 1 'Talen' (so draft is known mixed-case) while slot 0 is reconciled by lineup + postgame.
    draft_other_only = _result(None, None, blue_extra={1: ("Talen", 1.0)})
    reconcile_player_igns(
        conn2, "m",
        draft=draft_other_only,
        lineup=_result("Dorin", 0.80),
        postgame=_pg("DORIN", 0.80),
        postgame_slots={("blue", 0): (0, "DORIN")},
    )
    assert _stored(conn2, "blue", 0) == ("DORIN", 1.0, "draft")
    conn2.close()


def test_t0177_caps_screen_distinguishes_l_from_italic_i(tmp_path):
    """T-0177: capitals-only screens clearly distinguish 'L' from 'I', whereas mixed-case italic fonts
    often confuse 'l' and 'i'. Never let an italic 'i' misread override an unambiguous capitals 'L'."""
    # 1. Mixed-case draft misreads 'Blade' as 'Biade' (1.0), capitals-only results prints 'BLADE' (0.5)
    #    -> keep printed 'BLADE' at its real confidence rather than the unprinted 'Biade'.
    conn1 = _db(tmp_path, "Biade", 1.0)
    reconcile_player_igns(
        conn1, "m",
        draft=_result("Biade", 1.0),
        lineup=None,
        postgame=_pg("BLADE", 0.5),
        postgame_slots={("blue", 0): (0, "BLADE")},
    )
    assert _stored(conn1) == ("BLADE", 0.5, "postgame")
    conn1.close()

    # 2. When a second mixed-case screen (lineup) reads 'Blade' (0.8) agreeing with capitals 'BLADE' (0.5),
    #    prefer the uncontradicted mixed-case 'Blade' over the italic 'Biade' (1.0).
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("Biade", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("Biade", 1.0),
        lineup=_result("Blade", 0.8),
        postgame=_pg("BLADE", 0.5),
        postgame_slots={("blue", 0): (0, "BLADE")},
    )
    assert _stored(conn2) == ("Blade", 0.8, "lineup")
    conn2.close()

    # 3. Opposite case: explicit digit '1' in mixed-case ('Vex1or') vs caps 'VEXLOR' must NOT trigger
    #    the i/I-vs-L rule (digit '1' stays protected by mixed-case preference).
    conn3 = open_db(tmp_path / "m3.db")
    save_draft_to_db(conn3, "m", _result("Vex1or", 0.9), vod_time_s=10.0)
    reconcile_player_igns(
        conn3, "m",
        draft=_result("Vex1or", 0.9),
        lineup=None,
        postgame=_pg("VEXLOR", 1.0),
        postgame_slots={("blue", 0): (0, "VEXLOR")},
    )
    assert _stored(conn3) == ("Vex1or", 0.9, "draft")
    conn3.close()


def test_t0277_unconfirmed_interior_space_or_letter_as_space_stores_null_while_preserving_real_spaced_names(tmp_path):
    """T-0277: a name with a letter read as a space ('Riven oy' vs 'RIVENJOY', 'Riven L oy' vs 'RIVENLOY')
    or an interior space that no other screen confirms is stored NULL, while legitimate spaced names
    printed with a space on multiple screens ('Night Owl' / 'NIGHT OWL') are preserved."""
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap
    from draftvision.ocr.postgame import save_postgame_to_db

    # 1. 'Riven oy' (1.0) on draft vs 'RIVENJOY' (both 1.0 and 0.5) on results -> NULL (never merged by 1-edit gap!).
    for idx, pg_conf in enumerate((1.0, 0.5)):
        c1 = open_db(tmp_path / f"riven_{idx}.db")
        save_draft_to_db(c1, "m", _result("Riven oy", 1.0), vod_time_s=10.0)
        reconcile_player_igns(
            c1, "m",
            draft=_result("Riven oy", 1.0),
            lineup=None,
            postgame=_pg("RIVENJOY", pg_conf),
            postgame_slots={("blue", 0): (0, "RIVENJOY")},
        )
        assert _stored(c1) == (None, None, None), f"Expected NULL for pg_conf={pg_conf}"
        c1.close()

    # 2. Lowercase 'l' read as capital + space ('Riven L oy' 1.0) vs compact 'RIVENLOY' (1.0) -> NULL.
    c2 = open_db(tmp_path / "riven_l.db")
    save_draft_to_db(c2, "m", _result("Riven L oy", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c2, "m",
        draft=_result("Riven L oy", 1.0),
        lineup=None,
        postgame=_pg("RIVENLOY", 1.0),
        postgame_slots={("blue", 0): (0, "RIVENLOY")},
    )
    assert _stored(c2) == (None, None, None)
    c2.close()

    # 3. Single-source backfilled interior space when draft missed that slot in a 2-screen match -> NULL.
    c3 = open_db(tmp_path / "single_src_space.db")
    dr3 = _result(None, None, blue_extra={1: ("Talen", 1.0)})
    save_draft_to_db(c3, "m", dr3, vod_time_s=10.0)
    pg3 = PostGameResult(
        rows=[
            PostGamePlayerRow("blue", 0, ign="Vexlor Skie", kills=2, deaths=1, assists=3, confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow("blue", 1, ign="TALEN", kills=1, deaths=2, assists=4, confidence=1.0, field_confidences={"ign": 1.0}),
        ],
        blue_kills=None, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    pg_slots3 = save_postgame_to_db(c3, "m", pg3)
    reconcile_player_igns(c3, "m", draft=dr3, lineup=None, postgame=pg3, postgame_slots=pg_slots3)
    assert _stored(c3, "blue", 0) == (None, None, None)
    assert _stored(c3, "blue", 1) == ("Talen", 1.0, "draft")
    c3.close()

    # 4. Single-screen-only match: split-word misread 'Riven oy' -> NULL; real Title-Case 'Night Owl' -> kept.
    c4 = open_db(tmp_path / "one_screen.db")
    dr4 = _result("Riven oy", 1.0, blue_extra={1: ("Night Owl", 1.0)})
    save_draft_to_db(c4, "m", dr4, vod_time_s=10.0)
    reconcile_player_igns(c4, "m", draft=dr4, lineup=None, postgame=None)
    assert _stored(c4, "blue", 0) == (None, None, None)
    assert _stored(c4, "blue", 1) == ("Night Owl", 1.0, "draft")
    c4.close()

    # 5. Legitimate spaced name printed with a space on every screen ('Night Owl' + 'NIGHT OWL') -> KEPT!
    c5 = open_db(tmp_path / "night_owl.db")
    save_draft_to_db(c5, "m", _result("Night Owl", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c5, "m",
        draft=_result("Night Owl", 1.0),
        lineup=None,
        postgame=_pg("NIGHT OWL", 1.0),
        postgame_slots={("blue", 0): (0, "NIGHT OWL")},
    )
    assert _stored(c5) == ("Night Owl", 1.0, "draft")
    c5.close()

    # 6. HUD card confirms a spaced name when results missed that slot -> KEPT!
    c6 = open_db(tmp_path / "hud_confirm.db")
    dr6 = _result("Night Owl", 1.0)
    save_draft_to_db(c6, "m", dr6, vod_time_s=10.0)
    hud_map = HudSlotMap(
        bindings={
            ("blue", 0): HudSlotBinding("blue", 0, 0, "Night Owl", None, "Night Owl", 0.95),
        }
    )
    reconcile_player_igns(c6, "m", draft=dr6, lineup=None, postgame=_pg(None, None), postgame_slots={}, hud_slot_map=hud_map)
    assert _stored(c6) == ("Night Owl", 1.0, "draft")
    c6.close()

    # 7. Strict 2-vs-1 majority overrides lone 'Riven oy' (draft) when lineup + postgame agree on 'RIVENJOY'.
    c7 = open_db(tmp_path / "majority_compact.db")
    save_draft_to_db(c7, "m", _result("Riven oy", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c7, "m",
        draft=_result("Riven oy", 1.0),
        lineup=_result("RIVENJOY", 0.9),
        postgame=_pg("RIVENJOY", 1.0),
        postgame_slots={("blue", 0): (0, "RIVENJOY")},
    )
    assert _stored(c7) == ("RIVENJOY", 1.0, "postgame")
    c7.close()

    # 8. Genuine two-word name ('Solar Crown' draft vs compact caps-only 'SOLARCROWN' lineup):
    # HUD printing 'Solar Crown' breaks the 1-vs-1 tie with a 2-vs-1 majority; without HUD, store NULL.
    c8_yes = open_db(tmp_path / "hud_tiebreak_yes.db")
    save_draft_to_db(c8_yes, "m", _result("Solar Crown", 1.0), vod_time_s=10.0)
    hud_crown = HudSlotMap(
        bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "Solar Crown", None, "Solar Crown", 0.98)}
    )
    reconcile_player_igns(
        c8_yes, "m",
        draft=_result("Solar Crown", 1.0),
        lineup=_result("SOLARCROWN", 1.0),
        postgame=None,
        hud_slot_map=hud_crown,
    )
    assert _stored(c8_yes) == ("Solar Crown", 1.0, "draft")
    c8_yes.close()

    c8_no = open_db(tmp_path / "hud_tiebreak_no.db")
    save_draft_to_db(c8_no, "m", _result("Solar Crown", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c8_no, "m",
        draft=_result("Solar Crown", 1.0),
        lineup=_result("SOLARCROWN", 1.0),
        postgame=None,
    )
    assert _stored(c8_no) == (None, None, None)
    c8_no.close()

    # 9. HUD reading 'Rivenjoy' confirms compact draft 'RIVENJOY' against postgame 'Riven oy' (2 vs 1).
    c9 = open_db(tmp_path / "hud_beats_split.db")
    save_draft_to_db(c9, "m", _result("RIVENJOY", 0.5), vod_time_s=10.0)
    hud_riven = HudSlotMap(
        bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "RIVENJOY", None, "Rivenjoy", 0.95)}
    )
    reconcile_player_igns(
        c9, "m",
        draft=_result("RIVENJOY", 0.5),
        lineup=None,
        postgame=_pg("Riven oy", 1.0),
        postgame_slots={("blue", 0): (0, "Riven oy")},
        hud_slot_map=hud_riven,
    )
    assert _stored(c9) == ("RIVENJOY", 0.5, "draft")
    c9.close()


def test_t0294_chosen_spaced_needs_two_screens_and_agreement_checks_space_structure(tmp_path):
    """T-0294: directly exercise the two T-0277 rules that must fail if removed:
    (1) a chosen spelling carrying an interior space from an edge-expanded cluster still needs >=2 screens
        confirming that exact interior spacing, else NULL;
    (2) readings_agree must require _space_structure_matches when fa == fb so a compact reading cannot
        silently merge with a differently-spaced reading and win as a non-spaced spelling.
    """
    # Rule (1): draft='Riven oy' (1.0) + postgame='ZX Rivenoy' (0.9, edge-prefix 'ZX' with compact body).
    # _is_edge_expansion_of clusters them and pick_from_cluster selects 'Riven oy', which has only 1 screen
    # confirming its interior space -> the post-cluster 2-screen check must clear it to NULL.
    c1 = open_db(tmp_path / "rule1_edge_spaced.db")
    save_draft_to_db(c1, "m", _result("Riven oy", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c1, "m",
        draft=_result("Riven oy", 1.0),
        lineup=None,
        postgame=_pg("ZX Rivenoy", 0.9),
        postgame_slots={("blue", 0): (0, "ZX Rivenoy")},
    )
    assert _stored(c1) == (None, None, None)
    c1.close()

    # Rule (2): draft='SolarCrown' (1.0, compact) vs postgame='SOLAR CROWN' (1.0, interior space).
    # Same folded letters (fa == fb), different space structure: without _space_structure_matches in
    # readings_agree, both would cluster and pick compact 'SolarCrown' (bypassing Rule 1). Must be NULL.
    c2 = open_db(tmp_path / "rule2_compact_vs_spaced.db")
    save_draft_to_db(c2, "m", _result("SolarCrown", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c2, "m",
        draft=_result("SolarCrown", 1.0),
        lineup=None,
        postgame=_pg("SOLAR CROWN", 1.0),
        postgame_slots={("blue", 0): (0, "SOLAR CROWN")},
    )
    assert _stored(c2) == (None, None, None)
    c2.close()

    # Opposite positive check: when both screens share exact space structure ('Solar Crown' + 'SOLAR CROWN'),
    # they still agree and preserve the mixed-case spelling.
    c3 = open_db(tmp_path / "rule2_both_spaced_ok.db")
    save_draft_to_db(c3, "m", _result("Solar Crown", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c3, "m",
        draft=_result("Solar Crown", 1.0),
        lineup=None,
        postgame=_pg("SOLAR CROWN", 1.0),
        postgame_slots={("blue", 0): (0, "SOLAR CROWN")},
    )
    assert _stored(c3) == ("Solar Crown", 1.0, "draft")
    c3.close()


def test_t0309_leading_letter_drop_mult_sign_and_hud_confirmation(tmp_path):
    """T-0309: stop storing dropped-leading-letter / unconfirmed single-screen misreads.

    Covers all 5 rules with made-up names (each fails if its rule is removed):
    1. Visual '×' (U+00D7) adjacent to letters normalizes to 'x' in card cleaning and folding;
       standalone '×' between spaces is preserved.
    2. A leading-character drop ('xVorn' vs 'Vorn') never merges via the low-conf 1-edit rule.
    3. A HUD-confirmed lower-confidence reading ('Zyve' 0.5 + HUD 'Zyve') is never merged into
       a different-letter higher-confidence reading ('Kyve' 1.0) via 1-edit.
    4. Among distinguishable folded lookalikes, an exact spelling confirmed by >=2 distinguishable
       screens including mixed-case HUD ('vK1r' 0.5 + HUD 'vK1r') beats a 1-screen lookalike ('vkir' 1.0).
    5. A single-screen results backfill without HUD confirmation stores NULL (kept when HUD confirms);
       a single-screen draft reading contradicted by HUD stores NULL (kept when HUD agrees).
    """
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap
    from draftvision.ocr.postgame import save_postgame_to_db

    # Rule 1a: _clean_card_label normalizes '×' adjacent to alnum -> 'x', leaves standalone '×' alone.
    assert _clean_card_label("\u00d7Vorn") == "xVorn"
    assert _clean_card_label("Kael \u00d7 Vorn") == "Kael \u00d7 Vorn"

    # Rule 1b: HUD '\u00d7Vorn' folds to 'xvorn' and confirms draft 'xVorn' (2 vs 1 over results 'Vorn').
    c1 = open_db(tmp_path / "r1_mult.db")
    dr1 = _result("xVorn", 1.0)
    save_draft_to_db(c1, "m", dr1, vod_time_s=10.0)
    hud1 = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "xVorn", None, "\u00d7Vorn", 0.95)})
    reconcile_player_igns(
        c1, "m", draft=dr1, lineup=None, postgame=_pg("Vorn", 1.0),
        postgame_slots={("blue", 0): (0, "Vorn")}, hud_slot_map=hud1,
    )
    assert _stored(c1) == ("xVorn", 1.0, "draft")
    c1.close()

    # Rule 2: Leading-character drop ('xVorn' 0.5 vs 'Vorn' 1.0, no HUD) must NOT merge -> NULL.
    c2 = open_db(tmp_path / "r2_lead_drop.db")
    dr2 = _result("xVorn", 0.5)
    save_draft_to_db(c2, "m", dr2, vod_time_s=10.0)
    reconcile_player_igns(
        c2, "m", draft=dr2, lineup=None, postgame=_pg("Vorn", 1.0),
        postgame_slots={("blue", 0): (0, "Vorn")},
    )
    assert _stored(c2) == (None, None, None)
    c2.close()

    # Rule 3: HUD-confirmed 'Zyve' (draft 0.5 + HUD 'Zyve') beats 1-screen 'Kyve' (1.0) 2-vs-1.
    c3 = open_db(tmp_path / "r3_hud_no_merge.db")
    dr3 = _result("Zyve", 0.5)
    save_draft_to_db(c3, "m", dr3, vod_time_s=10.0)
    hud3 = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "Zyve", None, "Zyve", 0.95)})
    reconcile_player_igns(
        c3, "m", draft=dr3, lineup=None, postgame=_pg("Kyve", 1.0),
        postgame_slots={("blue", 0): (0, "Kyve")}, hud_slot_map=hud3,
    )
    assert _stored(c3) == ("Zyve", 0.5, "draft")
    c3.close()

    # Rule 3 opposite: without HUD, 1-char non-leading typo at 0.5 still merges into 1.0.
    c3_opp = open_db(tmp_path / "r3_opp.db")
    dr3_opp = _result("Zyve", 0.5)
    save_draft_to_db(c3_opp, "m", dr3_opp, vod_time_s=10.0)
    reconcile_player_igns(
        c3_opp, "m", draft=dr3_opp, lineup=None, postgame=_pg("Kyve", 1.0),
        postgame_slots={("blue", 0): (0, "Kyve")},
    )
    assert _stored(c3_opp) == ("Kyve", 1.0, "postgame")
    c3_opp.close()

    # Rule 4a: Multi-screen exact spelling ('vK1r' draft 0.5 + HUD 'vK1r') beats 1-screen 'vkir' (1.0).
    c4 = open_db(tmp_path / "r4_exact_maj.db")
    dr4 = _result("vK1r", 0.5)
    save_draft_to_db(c4, "m", dr4, vod_time_s=10.0)
    hud4 = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "vK1r", None, "vK1r", 0.95)})
    reconcile_player_igns(
        c4, "m", draft=dr4, lineup=None, postgame=_pg("vkir", 1.0),
        postgame_slots={("blue", 0): (0, "vkir")}, hud_slot_map=hud4,
    )
    assert _stored(c4) == ("vK1r", 0.5, "draft")
    c4.close()

    # Rule 4b: Even if DB already stored 1-screen 'vkir' (1.0), 2-screen exact 'vK1r' (0.5) replaces it.
    c4b = open_db(tmp_path / "r4_db_guard.db")
    save_draft_to_db(c4b, "m", _result("vkir", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c4b, "m", draft=_result("vK1r", 0.5), lineup=None, postgame=_pg("vkir", 1.0),
        postgame_slots={("blue", 0): (0, "vkir")}, hud_slot_map=hud4,
    )
    assert _stored(c4b) == ("vK1r", 0.5, "draft")
    c4b.close()

    # Rule 4 opposite A: without HUD (1 vs 1 exact screens), higher real confidence 'vkir' (1.0) wins.
    c4_opp1 = open_db(tmp_path / "r4_opp1.db")
    save_draft_to_db(c4_opp1, "m", _result("vK1r", 0.5), vod_time_s=10.0)
    reconcile_player_igns(
        c4_opp1, "m", draft=_result("vK1r", 0.5), lineup=None, postgame=_pg("vkir", 1.0),
        postgame_slots={("blue", 0): (0, "vkir")},
    )
    assert _stored(c4_opp1) == ("vkir", 1.0, "postgame")
    c4_opp1.close()

    # Rule 4 opposite B: capitals-only HUD never outvotes a distinguishable mixed-case reading.
    c4_opp2 = open_db(tmp_path / "r4_opp2.db")
    save_draft_to_db(c4_opp2, "m", _result("vK1r", 0.5), vod_time_s=10.0)
    hud_caps = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "VKIR", None, "VKIR", 0.95)})
    reconcile_player_igns(
        c4_opp2, "m", draft=_result("vK1r", 0.5), lineup=None, postgame=_pg("VKIR", 1.0),
        postgame_slots={("blue", 0): (0, "VKIR")}, hud_slot_map=hud_caps,
    )
    assert _stored(c4_opp2) == ("vK1r", 0.5, "draft")
    c4_opp2.close()

    # Rule 4 opposite C: single-frame postgame (0.5) + tiny HUD never overrides draft's exact spelling
    # on a folded i/l lookalike ('Vexiii' draft 0.5 vs 'Vexili' postgame 0.5 + HUD 'Vexili'), whereas
    # two full screens ('Vexiii' lineup + postgame) DO override a lone draft lookalike ('Vexili' 1.0).
    c4_opp3 = open_db(tmp_path / "r4_opp3.db")
    save_draft_to_db(c4_opp3, "m", _result("Vexiii", 0.5), vod_time_s=10.0)
    hud_il = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "Vexiii", None, "Vexili", 0.95)})
    reconcile_player_igns(
        c4_opp3, "m", draft=_result("Vexiii", 0.5), lineup=None, postgame=_pg("Vexili", 0.5),
        postgame_slots={("blue", 0): (0, "Vexili")}, hud_slot_map=hud_il,
    )
    assert _stored(c4_opp3) == ("Vexiii", 0.5, "draft")
    c4_opp3.close()

    c4_full2 = open_db(tmp_path / "r4_full2.db")
    save_draft_to_db(c4_full2, "m", _result("Vexili", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        c4_full2, "m", draft=_result("Vexili", 1.0), lineup=_result("Vexiii", 0.8),
        postgame=_pg("Vexiii", 0.9), postgame_slots={("blue", 0): (0, "Vexiii")},
    )
    assert _stored(c4_full2) == ("Vexiii", 0.9, "postgame")
    c4_full2.close()

    # Rule 5a: Single-screen results backfill without HUD confirmation -> NULL; with agreeing HUD -> kept.
    c5a = open_db(tmp_path / "r5_pg_unconfirmed.db")
    dr5 = _result(None, None, blue_extra={1: ("Talen", 1.0)})
    save_draft_to_db(c5a, "m", dr5, vod_time_s=10.0)
    pg5 = PostGameResult(
        rows=[
            PostGamePlayerRow("blue", 0, ign="Vorn", kills=2, deaths=1, assists=3, confidence=1.0, field_confidences={"ign": 1.0}),
            PostGamePlayerRow("blue", 1, ign="Talen", kills=1, deaths=2, assists=4, confidence=1.0, field_confidences={"ign": 1.0}),
        ],
        blue_kills=None, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    pg_slots5 = save_postgame_to_db(c5a, "m", pg5)
    reconcile_player_igns(c5a, "m", draft=dr5, lineup=None, postgame=pg5, postgame_slots=pg_slots5)
    assert _stored(c5a, "blue", 0) == (None, None, None)
    assert _stored(c5a, "blue", 1) == ("Talen", 1.0, "draft")
    c5a.close()

    # Rule 5a opposite: HUD agrees with single-screen results backfill -> KEPT.
    c5a_ok = open_db(tmp_path / "r5_pg_confirmed.db")
    save_draft_to_db(c5a_ok, "m", dr5, vod_time_s=10.0)
    pg_slots5_ok = save_postgame_to_db(c5a_ok, "m", pg5)
    hud5_ok = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "Vorn", None, "Vorn", 0.95)})
    reconcile_player_igns(
        c5a_ok, "m", draft=dr5, lineup=None, postgame=pg5, postgame_slots=pg_slots5_ok, hud_slot_map=hud5_ok,
    )
    assert _stored(c5a_ok, "blue", 0) == ("Vorn", 1.0, "postgame")
    c5a_ok.close()

    # Rule 5b: Single-screen draft reading contradicted by HUD -> NULL; confirmed by HUD -> KEPT.
    c5b = open_db(tmp_path / "r5_draft_hud_disagree.db")
    dr5b = _result("Vorn", 1.0)
    save_draft_to_db(c5b, "m", dr5b, vod_time_s=10.0)
    hud5_dis = HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, "xVorn", None, "\u00d7Vorn", 0.95)})
    reconcile_player_igns(
        c5b, "m", draft=dr5b, lineup=None, postgame=_pg(None, None), postgame_slots={}, hud_slot_map=hud5_dis,
    )
    assert _stored(c5b, "blue", 0) == (None, None, None)
    c5b.close()

    c5b_ok = open_db(tmp_path / "r5_draft_hud_agree.db")
    dr5b_ok = _result("xVorn", 1.0)
    save_draft_to_db(c5b_ok, "m", dr5b_ok, vod_time_s=10.0)
    reconcile_player_igns(
        c5b_ok, "m", draft=dr5b_ok, lineup=None, postgame=_pg(None, None), postgame_slots={}, hud_slot_map=hud5_dis,
    )
    assert _stored(c5b_ok, "blue", 0) == ("xVorn", 1.0, "draft")
    c5b_ok.close()







def test_t0330_exact_spelling_needs_strict_majority_and_a_hud_that_shows_case(tmp_path):
    """T-0330: a 2-vs-2 tie on the exact spelling keeps the surer reading, and a capitals-only HUD confirms none."""
    from draftvision.hud_slots import HudSlotBinding, HudSlotMap

    def hud(raw):
        return HudSlotMap(bindings={("blue", 0): HudSlotBinding("blue", 0, 0, raw, None, raw, 0.95)})

    tie = open_db(tmp_path / "tie.db")
    draft = _result("vkir", 0.5)
    save_draft_to_db(tie, "m", draft, vod_time_s=10.0)
    reconcile_player_igns(
        tie, "m", draft=draft, lineup=_result("vkir", 0.5), postgame=_pg("vK1r", 1.0),
        postgame_slots={("blue", 0): (0, "vK1r")}, hud_slot_map=hud("vK1r"),
    )
    assert _stored(tie) == ("vK1r", 1.0, "postgame")
    tie.close()

    caps = open_db(tmp_path / "caps.db")
    draft = _result("VK1R", 0.5, blue_extra={1: ("Talen", 1.0)})
    save_draft_to_db(caps, "m", draft, vod_time_s=10.0)
    other = PostGamePlayerRow(side="blue", slot=1, ign="Talen", confidence=1.0, field_confidences={"ign": 1.0})
    reconcile_player_igns(
        caps, "m", draft=draft, lineup=None, postgame=_pg("VKIR", 1.0, extra_rows=[other]),
        postgame_slots={("blue", 0): (0, "VKIR"), ("blue", 1): (1, "Talen")}, hud_slot_map=hud("VK1R"),
    )
    assert _stored(caps) == ("VKIR", 1.0, "postgame")
    caps.close()
