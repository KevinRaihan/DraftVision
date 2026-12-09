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

    # Stored ALL-CAPS at 1.0 is never downgraded to mixed-case at 0.5.
    conn2 = open_db(tmp_path / "m2.db")
    save_draft_to_db(conn2, "m", _result("DORIN", 1.0), vod_time_s=10.0)
    reconcile_player_igns(
        conn2, "m",
        draft=_result("DORIN", 1.0),
        lineup=None,
        postgame=_pg("Dorin", 0.5),
        postgame_slots={("blue", 0): (0, "Dorin")},
    )
    assert _stored(conn2) == ("DORIN", 1.0, "draft")
    conn2.close()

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
