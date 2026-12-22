"""T-0303: Synthetic tests for MVP card reading, unique scoreboard matching, and stat cross-checks.

Uses stub OCR boxes and made-up player names (Rule 23).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from draftvision.ocr.postgame_mvp import (
    MvpCardReading,
    ScoreboardPlayerCandidate,
    match_mvp_to_scoreboard,
    read_mvp_card,
    vote_mvp_readings,
)
from draftvision.profiles import load_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class _FakeBox:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    text: str
    confidence: float = 0.98


def _candidates() -> List[ScoreboardPlayerCandidate]:
    return [
        ScoreboardPlayerCandidate("blue", 0, "Kestrel", "Terizla", 4, 1, 7, 10200, 51705),
        ScoreboardPlayerCandidate("blue", 1, "Bramble", "Fanny", 8, 2, 5, 13400, 68195),
        ScoreboardPlayerCandidate("red", 0, "Vex1", "Pharsa", 2, 4, 6, 8100, 42000),
    ]


def test_t0303_unique_match_and_rejects_name_hero_ambiguity_or_single_signal() -> None:
    """T-0303: MVP must match exactly one scoreboard row on KDA + name/hero; conflict/ambiguity -> NULL for all."""
    cands = _candidates()

    # 1. Exact unique match (KDA + name + GPM + TP%).
    ok = match_mvp_to_scoreboard(
        MvpCardReading(ign="Kestrel", hero="Terizla", kda=(4, 1, 7), gpm=680, teamfight_participation=74),
        cands,
        game_duration_s=900.0,  # 15.0 min -> 10200 / 15 = 680.0 GPM
    )
    assert ok.is_matched and ok.matched_side == "blue" and ok.matched_slot == 0
    assert ok.gpm == 680.0 and ok.teamfight_participation == 74

    # 2. Name disagrees with KDA row -> rejected (is_mvp NULL for all).
    bad_name = match_mvp_to_scoreboard(
        MvpCardReading(ign="DifferentPlayer", hero="Terizla", kda=(4, 1, 7), gpm=680),
        cands,
        game_duration_s=900.0,
    )
    assert not bad_name.is_matched

    # 3. Hero disagrees with KDA row -> rejected.
    bad_hero = match_mvp_to_scoreboard(
        MvpCardReading(ign="Kestrel", hero="Pharsa", kda=(4, 1, 7), gpm=680),
        cands,
        game_duration_s=900.0,
    )
    assert not bad_hero.is_matched

    # 3b. Matching name + hero, BUT KDA disagrees with scoreboard row -> rejected!
    bad_kda = match_mvp_to_scoreboard(
        MvpCardReading(ign="Kestrel", hero="Terizla", kda=(9, 9, 9), gpm=680),
        cands,
        game_duration_s=900.0,
    )
    assert not bad_kda.is_matched

    # 4. Ambiguous match (two rows share KDA and GPM, card IGN unread) -> rejected (NULL for all).
    dup_cands = [
        ScoreboardPlayerCandidate("blue", 0, "Kestrel", "Terizla", 4, 1, 7, 10200, 50000),
        ScoreboardPlayerCandidate("blue", 1, "Bramble", "Fanny", 4, 1, 7, 10200, 50000),
    ]
    ambig = match_mvp_to_scoreboard(
        MvpCardReading(ign=None, hero=None, kda=(4, 1, 7), gpm=680),
        dup_cands,
        game_duration_s=900.0,
    )
    assert not ambig.is_matched
    assert any("ambiguous match" in w for w in ambig.qa_warnings)

    # 5. KDA-only without a second confirming signal -> rejected (requires >= 2 signals).
    kda_only = match_mvp_to_scoreboard(
        MvpCardReading(ign=None, hero=None, kda=(4, 1, 7)),
        cands,
        game_duration_s=900.0,
    )
    assert not kda_only.is_matched


def test_t0303_gpm_3pct_and_tp_bounds_null_only_failing_stat() -> None:
    """T-0303: GPM >3% off gold/min NULLs gpm ONLY; out-of-range TP% NULLs TP% ONLY (Rule 21)."""
    cands = _candidates()

    # GPM=800 vs expected 10200 / 15 = 680 (17.6% off > 3%) -> gpm=None, YET is_matched & tp=74 preserved!
    bad_gpm = match_mvp_to_scoreboard(
        MvpCardReading(ign="Kestrel", hero="Terizla", kda=(4, 1, 7), gpm=800, teamfight_participation=74),
        cands,
        game_duration_s=900.0,
    )
    assert bad_gpm.is_matched and bad_gpm.matched_slot == 0
    assert bad_gpm.gpm is None
    assert bad_gpm.teamfight_participation == 74
    assert any("NULLing gpm only" in w for w in bad_gpm.qa_warnings)

    # TP%=125 (> 100) -> tp=None, YET is_matched & gpm=680.0 preserved!
    bad_tp = match_mvp_to_scoreboard(
        MvpCardReading(ign="Kestrel", hero="Terizla", kda=(4, 1, 7), gpm=680, teamfight_participation=125),
        cands,
        game_duration_s=900.0,
    )
    assert bad_tp.is_matched and bad_tp.gpm == 680.0 and bad_tp.teamfight_participation is None


def test_t0303_m6_rounded_dmg_and_mpl_exact_dmg_crosschecks() -> None:
    """T-0303: M6 TOTAL DMG rounded K and MPL exact DAMAGE cross-check against damage-page hero_damage."""
    cands = _candidates()

    # M6 rounded 68.2K agrees with Bramble's 68195 -> matched!
    ok_m6 = match_mvp_to_scoreboard(
        MvpCardReading(ign="Bramble", kda=(8, 2, 5), gpm=670, rounded_dmg_k=68.2),
        cands,
        game_duration_s=1200.0,
    )
    assert ok_m6.is_matched and ok_m6.matched_slot == 1

    # M6 rounded 95.0K disagrees with 68195 -> rejected!
    bad_m6 = match_mvp_to_scoreboard(
        MvpCardReading(ign="Bramble", kda=(8, 2, 5), gpm=670, rounded_dmg_k=95.0),
        cands,
        game_duration_s=1200.0,
    )
    assert not bad_m6.is_matched
    assert any("rounded dmg" in w for w in bad_m6.qa_warnings)

    # MPL exact damage 40000 disagrees with Kestrel's 51705 -> rejected!
    bad_mpl = match_mvp_to_scoreboard(
        MvpCardReading(ign="Kestrel", kda=(4, 1, 7), exact_damage=40000),
        cands,
    )
    assert not bad_mpl.is_matched
    assert any("exact damage" in w for w in bad_mpl.qa_warnings)


def test_t0303_multiframe_voting_and_mpl_m6_card_parsers() -> None:
    """T-0303: frame disagreement NULLs only the disagreeing stat; MPL & M6 layout parsers extract all fields."""
    # Multi-frame voting: GPM disagrees (680 vs 695 -> None), TP% & KDA agree -> kept!
    v = vote_mvp_readings(
        [
            MvpCardReading(ign="Kestrel", kda=(4, 1, 7), gpm=680, teamfight_participation=74),
            MvpCardReading(ign="Kestrel", kda=(4, 1, 7), gpm=695, teamfight_participation=74),
        ]
    )
    assert v is not None and v.ign == "Kestrel" and v.kda == (4, 1, 7)
    assert v.gpm is None and v.teamfight_participation == 74

    # MPL parser with synthetic panel boxes (label above value, radar GPM + top-right KDA & TP%).
    mpl_prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16.yaml")
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Panel crop size is (767, 672) for [0.650, 0.230, 0.350, 0.710] on 1920x1080.
    def _mpl_detect(crop: np.ndarray):
        ch, cw = crop.shape[:2]
        if ch > 400:  # stat_panel
            return [
                _FakeBox((520, 35, 60, 24), "KDA"),
                _FakeBox((440, 80, 180, 48), "4 / 1 / 7"),
                _FakeBox((520, 150, 60, 24), "TP%"),
                _FakeBox((500, 195, 80, 48), "74"),
                _FakeBox((320, 280, 60, 24), "GPM"),
                _FakeBox((320, 308, 60, 24), "680"),
            ]
        return []

    res_mpl = read_mvp_card(
        [(100.0, blank), (102.0, blank)],
        mpl_prof,
        _mpl_detect,
        _candidates(),
        game_duration_s=900.0,
        read_line=lambda _c: ("Kestrel", 0.96),
    )
    assert res_mpl.is_matched and res_mpl.matched_slot == 0
    assert res_mpl.gpm == 680.0 and res_mpl.teamfight_participation == 74

    # M6 parser with trailing lane glyph ('BRAMBLE S') cleaned to 'BRAMBLE'.
    m6_prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    def _m6_detect(crop: np.ndarray):
        ch, cw = crop.shape[:2]
        return [
            _FakeBox((int(cw * 0.05), int(ch * 0.45), 110, 70), "670"),
            _FakeBox((int(cw * 0.24), int(ch * 0.45), 140, 70), "68.2K"),
            _FakeBox((int(cw * 0.47), int(ch * 0.45), 130, 70), "8/2/5"),
            _FakeBox((int(cw * 0.85), int(ch * 0.25), 160, 60), "BRAMBLE S"),
        ]

    res_m6 = read_mvp_card(
        [(200.0, blank), (202.0, blank)],
        m6_prof,
        _m6_detect,
        _candidates(),
        game_duration_s=1200.0,
    )
    assert res_m6.is_matched and res_m6.matched_slot == 1
    assert res_m6.gpm == 670.0 and res_m6.teamfight_participation is None


def test_t0315_mvp_gpm_100_to_2500_bounds_checked_without_duration() -> None:
    """T-0315 (M2 #4): GPM outside [100..2500] is NULLed even when game_duration_s is unavailable."""
    from draftvision.ocr.postgame_mvp import validate_mvp_card_stats

    cand = ScoreboardPlayerCandidate(side="blue", slot=0, ign="Zelmar", hero="Starblade", kills=5, deaths=1, assists=8, gold=None)
    warns: list[str] = []

    g_low, _ = validate_mvp_card_stats(MvpCardReading(gpm=99), cand, game_duration_s=None, gpm_ratio_tol=0.03, qa_warnings=warns)
    g_high, _ = validate_mvp_card_stats(MvpCardReading(gpm=2501), cand, game_duration_s=None, gpm_ratio_tol=0.03, qa_warnings=warns)
    g_lo_ok, _ = validate_mvp_card_stats(MvpCardReading(gpm=100), cand, game_duration_s=None, gpm_ratio_tol=0.03, qa_warnings=warns)
    g_hi_ok, _ = validate_mvp_card_stats(MvpCardReading(gpm=2500), cand, game_duration_s=None, gpm_ratio_tol=0.03, qa_warnings=warns)

    assert g_low is None
    assert g_high is None
    assert g_lo_ok == 100.0
    assert g_hi_ok == 2500.0
    assert sum("out of bounds [100..2500]" in w for w in warns) == 2

