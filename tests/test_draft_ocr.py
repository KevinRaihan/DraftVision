from pathlib import Path

import cv2
import pytest

from draftvision.ocr.draft import (
    DraftResult,
    DraftSlot,
    HeroResolver,
    PortraitTemplateMatcher,
    _null_colliding_bans,
    aggregate_draft_sequence,
    parse_card_ocr_boxes,
    parse_draft_frame,
    save_draft_to_db,
)
from draftvision.ocr.engines import OCRBox
from draftvision.profiles import load_profile
from draftvision.schema import open_db

REPO_ROOT = Path(__file__).resolve().parents[1]
M6_DRAFT_FRAME = REPO_ROOT / "outputs" / "calibrate_m6_g5" / "frame_300s.png"
CATALOG_PATH = REPO_ROOT / "data" / "catalog" / "catalog.json"
HEROES_DIR = REPO_ROOT / "data" / "assets" / "heroes"

HEROES = [
    "Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger",
    "Irithel", "Khaleed", "Edith", "Alpha", "Yve",
    "Alice", "Alucard", "Yi Sun-shin", "Popol and Kupa",
    "Fredrinn", "Natan",
]


def test_hero_resolver_handles_normalization_typos_and_ambiguity():
    r = HeroResolver(HEROES)
    assert r.resolve("Zhu Xin") == "Zhuxin"
    assert r.resolve("yi sun shin") == "Yi Sun-shin"
    assert r.resolve("Popol Kupa") == "Popol and Kupa"
    assert r.resolve("Hayabuzo") is None  # edit distance 2 -> never guessed
    hero, kind, mult = r.resolve_with_kind("Hayabussa")
    assert hero == "Hayabusa" and kind == "fuzzy_edit1" and mult == 0.85
    # Prefix matching disabled by default so IGNs like Fred/Haya/Nathan never guess heroes!
    assert r.resolve("Fred") is None
    assert r.resolve("Haya") is None
    assert r.resolve("ali") is None
    assert r.resolve("unknown") is None


def test_parse_card_ocr_boxes_separates_ign_and_hero_and_never_guesses_from_ign():
    r = HeroResolver(HEROES)
    boxes = [
        OCRBox("9.8%", 0.99, (10, 5, 40, 15)),
        OCRBox("PICK/BAN", 0.99, (10, 20, 60, 15)),
        OCRBox("Vexlor", 0.96, (10, 60, 100, 18)),
        OCRBox("Zhu Xin", 0.92, (15, 82, 80, 16)),
    ]
    ign, ign_c, hero, hero_c, kind = parse_card_ocr_boxes(boxes, r)
    assert ign == "Vexlor" and ign_c == 0.96
    assert hero == "Zhuxin" and hero_c == 0.92 and kind == "exact"

    # Fuzzy hero label is discounted and labelled.
    ign_f, _, hero_f, hero_fc, kind_f = parse_card_ocr_boxes(
        [OCRBox("Fred", 0.99, (10, 60, 50, 18)), OCRBox("Hayabussa", 1.0, (10, 82, 80, 16))],
        r,
    )
    assert ign_f == "Fred" and hero_f == "Hayabusa" and kind_f == "fuzzy_edit1" and hero_fc == 0.85

    # Single-line IGNs resembling hero prefixes/edits (Fred, Nathan, Haya) stay IGNs, never heroes!
    for player_ign in ("Fred", "Nathan", "Haya"):
        ign_s, ign_sc, hero_s, hero_sc, kind_s = parse_card_ocr_boxes(
            [OCRBox(player_ign, 0.99, (10, 60, 60, 18))],
            r,
        )
        assert ign_s == player_ign and ign_sc == 0.99
        assert hero_s is None and hero_sc is None and kind_s is None


def test_ban_collision_guard_and_idempotent_save_draft_to_db():
    blue_picks = [
        DraftSlot("blue", i, f"B{i}", h, 0.95, 0.94, "exact")
        for i, h in enumerate(["Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger"])
    ]
    red_picks = [
        DraftSlot("red", i, f"R{i}", h, 0.95, 0.94, "exact")
        for i, h in enumerate(["Irithel", "Khaleed", "Edith", "Alpha", "Yve"])
    ]

    # Duplicate ban (Alice twice) and ban+pick collision (Zhuxin) must both be nulled.
    bans = {"blue": ["Alice", "Zhuxin", "Alucard", None, None], "red": ["Alice", None, None, None, None]}
    confs = {"blue": [0.80, 0.82, 0.88, None, None], "red": [0.79, None, None, None, None]}
    _null_colliding_bans({"blue": blue_picks, "red": red_picks}, bans, confs)
    assert bans["blue"] == [None, None, "Alucard", None, None]
    assert confs["blue"] == [None, None, 0.88, None, None]
    assert bans["red"] == [None, None, None, None, None]

    conn = open_db(":memory:")
    draft = DraftResult(
        blue_team="SOLA",
        red_team="VEXA",
        blue_picks=blue_picks,
        red_picks=red_picks,
        blue_bans=["Alice", None, None, None, None],
        red_bans=["Alucard", None, None, None, None],
        blue_ban_confidences=[0.81, None, None, None, None],
        red_ban_confidences=[0.84, None, None, None, None],
        blue_team_confidence=0.97,
        red_team_confidence=0.96,
        fp_picks="a" * 64,
        fp_full=None,
    )
    # vod_time_s is required (cannot omit or pass negative).
    with pytest.raises(TypeError):
        save_draft_to_db(conn, "m6_g5", draft)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        save_draft_to_db(conn, "m6_g5", draft, vod_time_s=-1.0)

    # Double save must stay idempotent (10 pick rows, 2 ban rows with non-NULL confidence!).
    save_draft_to_db(conn, "m6_g5", draft, vod_time_s=300.0, profile_name="m6_world")
    save_draft_to_db(conn, "m6_g5", draft, vod_time_s=302.0, profile_name="m6_world")

    assert conn.execute("SELECT COUNT(*) FROM vod_events WHERE event_type='DRAFT_PICK'").fetchone()[0] == 10
    ban_rows = conn.execute(
        "SELECT actor_hero, confidence FROM vod_events WHERE event_type='DRAFT_BAN' ORDER BY side"
    ).fetchall()
    assert [(r["actor_hero"], r["confidence"]) for r in ban_rows] == [("Alice", 0.81), ("Alucard", 0.84)]

    # Saving a later empty draft frame must NEVER overwrite known teams, heroes, or fingerprints with NULL!
    empty_draft = DraftResult(
        blue_team=None,
        red_team=None,
        blue_picks=[DraftSlot("blue", i, None, None, None, None) for i in range(5)],
        red_picks=[DraftSlot("red", i, None, None, None, None) for i in range(5)],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )
    save_draft_to_db(conn, "m6_g5", empty_draft, vod_time_s=305.0, profile_name="m6_world")
    m = conn.execute("SELECT blue_team, red_team, fp_picks FROM vod_matches WHERE match_id='m6_g5'").fetchone()
    assert m["blue_team"] == "SOLA" and m["red_team"] == "VEXA" and m["fp_picks"] is not None and len(m["fp_picks"]) == 64
    p0 = conn.execute(
        "SELECT ign, draft_hero, hero FROM vod_players WHERE match_id='m6_g5' AND side='blue' AND slot=0"
    ).fetchone()
    assert p0["ign"] == "B0" and p0["draft_hero"] == "Zhuxin" and p0["hero"] is None
    conn.close()


@pytest.mark.local
def test_m6_draft_frame_300s_ban_threshold_rejects_false_lesley():
    from tests._local import require_local_paths

    require_local_paths(M6_DRAFT_FRAME, CATALOG_PATH, HEROES_DIR)
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    resolver = HeroResolver.from_catalog(CATALOG_PATH)
    matcher = PortraitTemplateMatcher(HEROES_DIR, resolver)
    im = cv2.imread(str(M6_DRAFT_FRAME), cv2.IMREAD_COLOR)
    assert im is not None
    res = parse_draft_frame(im, prof, resolver, matcher=matcher)
    # Blue ban 3 previously misread as Lesley at 0.527 -> stricter 0.58 threshold must reject it.
    assert res.blue_bans[3] != "Lesley"
    assert res.blue_team_confidence is None or res.blue_team_confidence > 0.0

    # T-0119: bottom-edge sorting recovers all 10 IGNs and >=4 heroes with 0 wrong.
    blue_igns = [s.ign for s in res.blue_picks]
    red_igns = [s.ign for s in res.red_picks]
    assert blue_igns == ["AeronnShikii", "Widy", "yehezkiel", "Faviannn", "Aran"]
    assert red_igns == ["Kirk", "K1NGKONG", "Super Frince", "Brusko", "Kelra"]
    expected_heroes = {
        ("blue", 3): "Carmilla",
        ("blue", 4): "Granger",
        ("red", 3): "Alpha",
        ("red", 4): "Yve",
    }
    found_heroes = {(s.side, s.slot): s.hero for s in (*res.blue_picks, *res.red_picks) if s.hero is not None}
    assert len(found_heroes) >= 4
    for k, exp_h in expected_heroes.items():
        assert found_heroes.get(k) == exp_h


def test_save_draft_keeps_higher_confidence_nulls_cross_frame_conflicts_and_persists_team_conf():
    """T-0119: higher confidence wins, cross-frame pick/ban conflicts become NULL, team confidence stored."""
    conn = open_db(":memory:")
    d1 = DraftResult(
        blue_team="SOLA",
        red_team="VEXA",
        blue_team_confidence=0.96,
        red_team_confidence=0.94,
        blue_picks=[
            DraftSlot("blue", 0, "Vexlor", "Fanny", 0.95, 0.98),
            DraftSlot("blue", 1, "Wexin", "Hylos", 0.95, 0.90),
            DraftSlot("blue", 2, "Solv", None, 0.95, None),
            DraftSlot("blue", 3, "Kael", None, 0.95, None),
            DraftSlot("blue", 4, "Dorin", None, 0.95, None),
        ],
        red_picks=[
            DraftSlot("red", 0, "Orin", "Gloo", 0.95, 0.92),
            DraftSlot("red", 1, "Krun", None, 0.95, None),
            DraftSlot("red", 2, "Bram", None, 0.95, None),
            DraftSlot("red", 3, "Morven", None, 0.95, None),
            DraftSlot("red", 4, "Talen", None, 0.95, None),
        ],
        blue_bans=["Chou", "Hayabusa", None, None, None],
        red_bans=["Alice", None, None, None, None],
        blue_ban_confidences=[0.91, 0.89, None, None, None],
        red_ban_confidences=[0.88, None, None, None, None],
        fp_picks=None,
        fp_full=None,
    )
    save_draft_to_db(conn, "m_conf", d1, vod_time_s=300.0, profile_name="m6_world")

    # Frame 2 tries to overwrite blue:0 Fanny (0.98) with Ling (0.60), blue_ban:1 Hayabusa (0.89) with Joy (0.62),
    # creates a cross-frame duplicate pick of Hylos in red:1, AND picks Chou (banned in frame 1) in red:2!
    d2 = DraftResult(
        blue_team="WRONG_BLUE",
        red_team="VEXA_BETTER",
        blue_team_confidence=0.50,
        red_team_confidence=0.99,
        blue_picks=[
            DraftSlot("blue", 0, "WrongIGN", "Ling", 0.50, 0.60),
            DraftSlot("blue", 1, None, None, None, None),
            DraftSlot("blue", 2, None, None, None, None),
            DraftSlot("blue", 3, None, None, None, None),
            DraftSlot("blue", 4, None, None, None, None),
        ],
        red_picks=[
            DraftSlot("red", 0, None, None, None, None),
            DraftSlot("red", 1, None, "Hylos", None, 0.85),
            DraftSlot("red", 2, None, "Chou", None, 0.93),
            DraftSlot("red", 3, None, None, None, None),
            DraftSlot("red", 4, None, None, None, None),
        ],
        blue_bans=[None, "Joy", None, None, None],
        red_bans=[None, None, None, None, None],
        blue_ban_confidences=[None, 0.62, None, None, None],
        red_ban_confidences=[None, None, None, None, None],
        fp_picks=None,
        fp_full=None,
    )
    save_draft_to_db(conn, "m_conf", d2, vod_time_s=305.0, profile_name="m6_world")

    # Team confidences persisted and higher-confidence team name kept!
    m = conn.execute(
        "SELECT blue_team, blue_team_confidence, red_team, red_team_confidence FROM vod_matches WHERE match_id='m_conf'"
    ).fetchone()
    assert (m["blue_team"], m["blue_team_confidence"]) == ("SOLA", 0.96)
    assert (m["red_team"], m["red_team_confidence"]) == ("VEXA_BETTER", 0.99)

    # Higher-confidence Fanny (0.98) and Vexlor (0.95) kept over Ling (0.60) / WrongIGN (0.50);
    # T-0133: draft card hero lives in draft_hero while played hero stays NULL until post-swap confirmation.
    p_b0 = conn.execute(
        "SELECT ign, draft_hero, draft_hero_confidence, hero FROM vod_players WHERE match_id='m_conf' AND side='blue' AND slot=0"
    ).fetchone()
    assert (p_b0["ign"], p_b0["draft_hero"], p_b0["draft_hero_confidence"], p_b0["hero"]) == (
        "Vexlor",
        "Fanny",
        0.98,
        None,
    )

    # Higher-confidence ban Hayabusa (0.89) kept over Joy (0.62).
    ban_b1 = conn.execute(
        "SELECT actor_hero, confidence FROM vod_events WHERE match_id='m_conf' AND dedup_key='draft_ban:blue:1'"
    ).fetchone()
    assert (ban_b1["actor_hero"], ban_b1["confidence"]) == ("Hayabusa", 0.89)

    # Cross-frame duplicate pick Hylos (blue:1 and red:1) nulled on BOTH slots!
    hylos_rows = conn.execute(
        "SELECT draft_hero, hero FROM vod_players WHERE match_id='m_conf' AND ((side='blue' AND slot=1) OR (side='red' AND slot=1))"
    ).fetchall()
    assert [(r["draft_hero"], r["hero"]) for r in hylos_rows] == [(None, None), (None, None)]

    # Cross-frame ban Chou collides with pick Chou (red:2) -> ban removed!
    chou_ban = conn.execute(
        "SELECT actor_hero FROM vod_events WHERE match_id='m_conf' AND event_type='DRAFT_BAN' AND actor_hero='Chou'"
    ).fetchall()
    assert chou_ban == []
    conn.close()


def test_aggregate_votes_one_canonical_ign_spelling():
    """Re-read variants of one IGN collapse to a single spelling; fragments lose to full names (T-0136 gap)."""
    def slot(ign, conf):
        return DraftSlot("blue", 1, ign, "Carmilla", conf, 0.9)

    frames = [
        DraftResult("SOLA", "VEXA", [DraftSlot("blue", 0, "Vexlor", "Granger", 0.9, 0.9), slot("Wexin", 1.0),
                                      DraftSlot("blue", 2, None, None, None, None), DraftSlot("blue", 3, None, None, None, None),
                                      DraftSlot("blue", 4, None, None, None, None)],
                    [DraftSlot("red", i, None, None, None, None) for i in range(5)],
                    [None] * 5, [None] * 5, None, None),
        DraftResult("SOLA", "VEXA", [DraftSlot("blue", 0, "Vexlor", "Granger", 0.9, 0.9), slot("Wexkla", 0.5),
                                      DraftSlot("blue", 2, None, None, None, None), DraftSlot("blue", 3, None, None, None, None),
                                      DraftSlot("blue", 4, None, None, None, None)],
                    [DraftSlot("red", i, None, None, None, None) for i in range(5)],
                    [None] * 5, [None] * 5, None, None),
        DraftResult("SOLA", "VEXA", [DraftSlot("blue", 0, "Vexlor", "Granger", 0.9, 0.9), slot("usa", 1.0),
                                      DraftSlot("blue", 2, None, None, None, None), DraftSlot("blue", 3, None, None, None, None),
                                      DraftSlot("blue", 4, None, None, None, None)],
                    [DraftSlot("red", i, None, None, None, None) for i in range(5)],
                    [None] * 5, [None] * 5, None, None),
    ]
    agg = aggregate_draft_sequence([(100.0 + i, d) for i, d in enumerate(frames)])
    assert agg.blue_picks[1].ign == "Wexin"

    def slot2(ign, conf):
        return DraftSlot("blue", 1, ign, "Uranus", conf, 0.9)

    close_variants = [
        DraftResult("NOVA", "KRUX", [slot2("Lorpvii", 0.5)], [DraftSlot("red", 0, None, None, None, None)],
                    [None] * 5, [None] * 5, None, None),
        DraftResult("NOVA", "KRUX", [slot2("Lorpvli", 1.0)], [DraftSlot("red", 0, None, None, None, None)],
                    [None] * 5, [None] * 5, None, None),
        DraftResult("NOVA", "KRUX", [slot2("Lorpvii", 0.5)], [DraftSlot("red", 0, None, None, None, None)],
                    [None] * 5, [None] * 5, None, None),
    ]
    agg2 = aggregate_draft_sequence([(200.0 + i, d) for i, d in enumerate(close_variants)])
    assert agg2.blue_picks[1].ign == "Lorpvii"


def test_t0146_ign_voting_keeps_all_reads_and_most_frequent_spelling_wins():
    """Most frequent IGN spelling wins even when an earlier or higher-conf misread exists (T-0146)."""
    def _dr(ign: str, conf: float) -> DraftResult:
        return DraftResult(
            "SOLA",
            "VEXA",
            [DraftSlot("blue", 0, ign, None, conf, None)] + [DraftSlot("blue", i, None, None, None, None) for i in range(1, 5)],
            [DraftSlot("red", i, None, None, None, None) for i in range(5)],
            [None] * 5,
            [None] * 5,
            None,
            None,
        )

    cases = [
        ([("SOLVARKK", 0.55)] + [("SOLVARK", 0.99)] * 9, "SOLVARK", 0.99),
        ([("SKYWER", 0.50)] + [("SKYVER", 0.99)] * 9, "SKYVER", 0.99),
        ([("K1NGRUNN", 0.60)] + [("K1NGRUN", 0.99)] * 9, "K1NGRUN", 0.99),
        ([("Wexin", 0.95)] * 50 + [("WexYla", 1.0)], "Wexin", 0.95),
        ([("Solvark", 0.95)] * 50 + [("Gromek", 1.0)], "Solvark", 0.95),
        ([("Lorpvli", 1.0)] + [("Lorpvii", 0.85)] * 2, "Lorpvii", 0.85),
    ]
    for reads, want_ign, want_conf in cases:
        agg = aggregate_draft_sequence([(float(i), _dr(ign, c)) for i, (ign, c) in enumerate(reads)])
        slot0 = agg.blue_picks[0]
        assert slot0.ign == want_ign
        assert slot0.ign_confidence == pytest.approx(want_conf, abs=1e-4)


def test_t0140_portrait_matcher_uses_sibling_heroes_square_for_splash_matching(tmp_path: Path):
    """PortraitTemplateMatcher loads sibling heroes_square/ portraits so splash art matches without lowering cutoff (T-0140)."""
    import numpy as np

    rng = np.random.default_rng(42)
    resolver = HeroResolver(["Irithel", "Fredrinn"])
    heroes_dir = tmp_path / "heroes"
    sq_dir = tmp_path / "heroes_square"
    heroes_dir.mkdir()
    sq_dir.mkdir()

    # Revamped circular head icon differs from broadcast square splash.
    revamped_head = rng.integers(10, 90, size=(128, 128, 3), dtype=np.uint8)
    fredrinn_head = rng.integers(120, 220, size=(128, 128, 3), dtype=np.uint8)
    # Broadcast squarehead portrait matches the lineup card crop!
    sq_irithel = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(sq_irithel, (50, 50), 34, (40, 200, 240), -1)
    cv2.rectangle(sq_irithel, (20, 22), (80, 42), (200, 60, 180), -1)
    cv2.circle(sq_irithel, (38, 52), 7, (255, 240, 100), -1)
    cv2.circle(sq_irithel, (62, 52), 7, (255, 240, 100), -1)

    cv2.imwrite(str(heroes_dir / "irithel.png"), revamped_head)
    cv2.imwrite(str(heroes_dir / "fredrinn.png"), fredrinn_head)

    # Embed squarehead into a larger synthetic lineup card crop.
    card = np.full((240, 160, 3), 25, dtype=np.uint8)
    embedded = cv2.resize(sq_irithel[15:85, 15:85], (116, 116), interpolation=cv2.INTER_LINEAR)
    card[40:156, 22:138] = embedded

    # Without heroes_square/: revamped head does NOT match cleanly at 0.77 cutoff.
    m_head_only = PortraitTemplateMatcher(heroes_dir, resolver)
    h0, _ = m_head_only.match_splash(card, scales=(46, 58, 70))
    assert h0 is None

    # With sibling heroes_square/: matches Irithel cleanly above 0.77 cutoff!
    cv2.imwrite(str(sq_dir / "irithel.png"), sq_irithel)
    m_with_sq = PortraitTemplateMatcher(heroes_dir, resolver)
    h1, sc1 = m_with_sq.match_splash(card, scales=(46, 58, 70))
    assert h1 == "Irithel" and sc1 >= 0.85


@pytest.mark.local
def test_t0140_m6_lineup_3segment_clip_binds_all_10_heroes_including_kelra_irithel():
    """T-0140 local check: 3-segment M6 draft+lineup binds all 10 heroes including Kelra=Irithel with 0 wrong."""
    from draftvision.ocr.draft import parse_lineup_frame
    from tests._local import require_local_paths

    m6_345 = REPO_ROOT / "outputs" / "phase3_cal" / "m6_345s.png"
    sq_dir = REPO_ROOT / "data" / "assets" / "heroes_square"
    require_local_paths(M6_DRAFT_FRAME, m6_345, CATALOG_PATH, HEROES_DIR, sq_dir / "irithel.png")

    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    resolver = HeroResolver.from_catalog(CATALOG_PATH)
    matcher = PortraitTemplateMatcher(HEROES_DIR, resolver)
    d300 = parse_draft_frame(cv2.imread(str(M6_DRAFT_FRAME)), prof, resolver, matcher=matcher)
    b_pool = [s.hero for s in d300.blue_picks if s.hero]
    r_pool = [s.hero for s in d300.red_picks if s.hero]
    lu = parse_lineup_frame(
        cv2.imread(str(m6_345)),
        prof,
        resolver,
        matcher=matcher,
        blue_draft_pool=b_pool,
        red_draft_pool=r_pool,
    )
    assert [s.hero for s in lu.blue_picks] == ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"]
    assert [s.hero for s in lu.red_picks] == ["Edith", "Alpha", "Yve", "Khaleed", "Irithel"]
    assert lu.red_picks[4].hero_confidence is not None and lu.red_picks[4].hero_confidence >= 0.77


def test_t0152_smooth_color_blob_never_matches_portrait_without_edge_structure(tmp_path: Path):
    """T-0152: structural Sobel gate rejects smooth color-blob false matches when true hero is absent."""
    import numpy as np

    resolver = HeroResolver(["Claude", "Zhuxin"])
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()
    # Portrait with bright center on dark background plus crisp internal facial edges.
    portrait = np.full((100, 100, 3), 25, dtype=np.uint8)
    cv2.circle(portrait, (50, 48), 26, (180, 170, 160), -1)
    cv2.line(portrait, (32, 38), (44, 44), (30, 30, 30), 2)
    cv2.line(portrait, (68, 38), (56, 44), (30, 30, 30), 2)
    cv2.line(portrait, (40, 62), (60, 62), (40, 40, 80), 2)
    cv2.imwrite(str(heroes_dir / "claude.png"), portrait)

    # Smooth blurred gradient card with matching overall dark-to-bright blob but NO matching internal edges.
    blob = np.full((240, 160, 3), 25, dtype=np.uint8)
    cv2.circle(blob, (80, 110), 46, (175, 165, 155), -1)
    blob = cv2.GaussianBlur(blob, (31, 31), 12.0)

    matcher = PortraitTemplateMatcher(heroes_dir, resolver)
    hero, _ = matcher.match_splash(blob, scales=(20, 28, 38, 48, 58))
    assert hero is None


@pytest.mark.local
def test_t0152_missing_true_hero_returns_none_never_wrong_hero_on_real_draft_and_lineup():
    """T-0152 opposite case: removing the true hero from portraits leaves every draft/lineup slot empty (0 wrong)."""
    from draftvision.ocr.draft import _split_horizontal
    from tests._local import require_local_paths

    m6_345 = REPO_ROOT / "outputs" / "phase3_cal" / "m6_345s.png"
    mpl_10080 = REPO_ROOT / "outputs" / "phase3_cal" / "mpl_10080s.png"
    require_local_paths(M6_DRAFT_FRAME, m6_345, mpl_10080, CATALOG_PATH, HEROES_DIR)

    resolver = HeroResolver.from_catalog(CATALOG_PATH)
    matcher = PortraitTemplateMatcher(HEROES_DIR, resolver)
    all_heroes = list(matcher._color_squares.keys())

    p_m6 = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    p_gf = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")

    cases = [
        (p_m6, "draft", "picks", M6_DRAFT_FRAME, 0.78, (20, 28, 38, 48, 58), 0.77, 0.035,
         {"blue": ["Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger"],
          "red": ["Irithel", "Khaleed", "Edith", "Alpha", "Yve"]}),
        (p_m6, "lineup", "cards", m6_345, 0.45, (46, 58, 70, 82), 0.77, 0.03,
         {"blue": ["Granger", "Carmilla", "Zhuxin", "Hayabusa", "Hilda"],
          "red": ["Edith", "Alpha", "Yve", "Khaleed", "Irithel"]}),
        (p_gf, "draft", "picks", mpl_10080, 0.78, (20, 28, 38, 48, 58), 0.77, 0.035,
         {"blue": ["Pharsa", "Uranus", "Lancelot", "Harith", "Grock"],
          "red": ["Khaleed", "Granger", "Kimmy", "Yu Zhong", "Hayabusa"]}),
    ]
    for prof, grp, suf, img_path, yfrac, scales, ms, mm, truth in cases:
        im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert im is not None
        h, w = im.shape[:2]
        for side in ("blue", "red"):
            x1, y1, x2, y2 = prof.get(grp, f"{side}_{suf}").to_pixels(w, h)
            for idx, card in enumerate(_split_horizontal(im[y1:y2, x1:x2], 5)):
                crop = card[: int(card.shape[0] * yfrac), :]
                true_hero = truth[side][idx]
                without_true = [hero for hero in all_heroes if hero != true_hero]
                matched, sc = matcher.match_splash(
                    crop, candidate_heroes=without_true, scales=scales, min_score=ms, min_margin=mm
                )
                assert matched is None, f"{img_path.name} {side}{idx} (true={true_hero}) falsely matched {matched} ({sc})"


def test_t0161_aggregate_team_vote_prefers_clean_read_over_repeated_noisy_reads():
    """T-0161: clean team name beats more frequent noisy logo+text reads in aggregate_draft_sequence."""
    from draftvision.ocr.draft import aggregate_draft_sequence

    empty_b = [DraftSlot("blue", i, None, None, None, None, None) for i in range(5)]
    empty_r = [DraftSlot("red", i, None, None, None, None, None) for i in range(5)]
    noisy1 = DraftResult("NOVA", "n03 KRUX", empty_b, empty_r, [None] * 5, [None] * 5, None, None, None, 0.95, 0.99)
    noisy2 = DraftResult("NOVA", "n03 KRUX", empty_b, empty_r, [None] * 5, [None] * 5, None, None, None, 0.95, 0.98)
    clean1 = DraftResult("NOVA", "KRUX", empty_b, empty_r, [None] * 5, [None] * 5, None, None, None, 0.95, 0.85)
    agg = aggregate_draft_sequence([(1.0, noisy1), (2.0, noisy2), (3.0, clean1)])
    assert agg.red_team == "KRUX"


def test_t0169_parse_draft_frame_skips_match_splash_on_bright_white_unpicked_card(tmp_path):
    """T-0169: bright-white unpicked/player-cam cards never invoke match_splash, while dark hero cards still match."""
    import numpy as np
    from draftvision.ocr.draft import _split_horizontal

    resolver = HeroResolver(["Claude", "Tigreal"])
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()
    tmpl = np.full((100, 100, 3), 30, dtype=np.uint8)
    cv2.circle(tmpl, (50, 50), 28, (40, 160, 210), -1)
    cv2.line(tmpl, (30, 36), (44, 46), (20, 20, 20), 3)
    cv2.line(tmpl, (70, 36), (56, 46), (20, 20, 20), 3)
    cv2.line(tmpl, (36, 66), (64, 66), (240, 240, 240), 3)
    cv2.imwrite(str(heroes_dir / "claude.png"), tmpl)
    other = np.full((100, 100, 3), 180, dtype=np.uint8)
    cv2.rectangle(other, (20, 20), (80, 80), (190, 40, 40), -1)
    cv2.imwrite(str(heroes_dir / "tigreal.png"), other)

    matcher = PortraitTemplateMatcher(heroes_dir, resolver)
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")

    class _EmptyVision:
        def read_crops_parallel(self, crops, **_kw):
            return {k: [] for k in crops}

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    x1, y1, x2, y2 = prof.get("draft", "blue_picks").to_pixels(1920, 1080)
    panel = frame[y1:y2, x1:x2]
    cards = _split_horizontal(panel, 5)
    # Slot 0: bright-white unpicked/player-cam background with an embedded matching patch (white_frac > 0.50).
    cards[0][:, :] = (248, 248, 248)
    patch = cv2.resize(tmpl, (76, 76), interpolation=cv2.INTER_AREA)
    cards[0][30:106, 38:114] = patch
    # Slot 1 (opposite case): dark hero card with the exact same patch (white_frac ~ 0.0).
    cards[1][:, :] = (25, 25, 25)
    cards[1][30:106, 38:114] = patch

    dr = parse_draft_frame(frame, prof, resolver, vision_engine=_EmptyVision(), matcher=matcher)
    assert dr.blue_picks[0].hero is None, "Bright-white unpicked card must not be matched via match_splash"
    assert dr.blue_picks[1].hero == "Claude"


def test_t0169_match_splash_rejects_gated_hit_beaten_by_higher_raw_competitor(tmp_path):
    """T-0169: match_splash rejects a weak gated match when another hero scores significantly higher raw NCC."""
    import numpy as np

    resolver = HeroResolver(["Alpha", "Beta"])
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()
    # Alpha: smooth bright-on-dark portrait; Beta: sharp structured cross portrait.
    alpha = np.full((100, 100, 3), 25, dtype=np.uint8)
    cv2.circle(alpha, (50, 50), 30, (210, 195, 175), -1)
    cv2.line(alpha, (34, 42), (46, 42), (20, 20, 20), 2)
    cv2.line(alpha, (54, 42), (66, 42), (20, 20, 20), 2)
    cv2.imwrite(str(heroes_dir / "alpha.png"), alpha)

    beta = np.full((100, 100, 3), 40, dtype=np.uint8)
    cv2.rectangle(beta, (18, 18), (82, 82), (40, 140, 200), 4)
    cv2.line(beta, (20, 50), (80, 50), (230, 230, 230), 4)
    cv2.line(beta, (50, 20), (50, 80), (230, 230, 230), 4)
    cv2.imwrite(str(heroes_dir / "beta.png"), beta)

    matcher = PortraitTemplateMatcher(heroes_dir, resolver)
    # Build a crop where the top half is a blurred Alpha blob (raw Alpha ~0.95, fails gradient gate)
    # and the bottom half is a noisy/darkened Beta patch (passes gradient gate around ~0.82).
    crop = np.full((240, 152, 3), 25, dtype=np.uint8)
    blob = cv2.GaussianBlur(cv2.resize(alpha, (96, 96)), (25, 25), 9.0)
    crop[10:106, 28:124] = blob
    beta_p = cv2.resize(beta, (76, 76), interpolation=cv2.INTER_AREA).astype(np.float32)
    beta_noisy = np.clip(beta_p * 0.45 + 65.0, 0, 255).astype(np.uint8)
    crop[120:196, 38:114] = beta_noisy

    gated, raw = matcher._score_splash_with_raw(crop, scales=(28, 38, 48))
    assert "Beta" in gated and gated["Beta"] >= 0.77
    assert raw.get("Alpha", 0.0) - gated["Beta"] > 0.025
    hero, _ = matcher.match_splash(crop, scales=(28, 38, 48))
    assert hero is None

    # Opposite case: clean Beta card has no stronger raw competitor -> matches Beta.
    clean_beta = np.full((240, 152, 3), 30, dtype=np.uint8)
    clean_beta[40:152, 20:132] = cv2.resize(beta, (112, 112), interpolation=cv2.INTER_AREA)
    hero_ok, _ = matcher.match_splash(clean_beta, scales=(28, 38, 48))
    assert hero_ok == "Beta"


def test_t0169_aggregate_draft_few_frames_rejects_single_weak_portrait_misread_and_protects_confirmed_hero():
    """T-0169: in few-frame drafts, a single ~0.80 portrait_ncc misread stays NULL and never overwrites a confirmed hero."""
    from draftvision.ocr.draft import aggregate_draft_sequence

    def _frame(b_overrides: dict[int, tuple[str, float, str]]) -> DraftResult:
        b = []
        for i in range(5):
            if i in b_overrides:
                h, c, mk = b_overrides[i]
                b.append(DraftSlot("blue", i, f"P{i}", h, 0.99, c, mk))
            else:
                b.append(DraftSlot("blue", i, f"P{i}", None, 0.99, None, None))
        r = [DraftSlot("red", i, f"R{i}", None, 0.99, None, None) for i in range(5)]
        return DraftResult("NOVA", "ZARA", b, r, [None] * 5, [None] * 5, None, None, None, 0.99, 0.99)

    # Rule A: 5 draft frames (few frames), slot 3 is empty on 4 frames and has 1 weak portrait_ncc (0.80) -> stays NULL.
    seq_few = [
        (10.0, _frame({0: ("Kimmy", 1.0, "exact")})),
        (20.0, _frame({0: ("Kimmy", 1.0, "exact"), 3: ("Julian", 0.80, "portrait_ncc")})),
        (30.0, _frame({0: ("Kimmy", 1.0, "exact")})),
        (40.0, _frame({0: ("Kimmy", 1.0, "exact")})),
        (50.0, _frame({0: ("Kimmy", 1.0, "exact")})),
    ]
    agg_few = aggregate_draft_sequence(seq_few)
    assert agg_few.blue_picks[0].hero == "Kimmy"
    assert agg_few.blue_picks[3].hero is None

    # Opposite case for Rule A: when confirmed on 2 of 5 frames, portrait_ncc 0.80 IS kept.
    seq_two = list(seq_few)
    seq_two[3] = (40.0, _frame({0: ("Kimmy", 1.0, "exact"), 3: ("Julian", 0.80, "portrait_ncc")}))
    assert aggregate_draft_sequence(seq_two).blue_picks[3].hero == "Julian"

    # Rule B (isolated with N=3 < 4 so Rule A does not mask it): single 0.81 portrait_ncc of an unseen hero
    # must NOT overwrite an earlier confirmed hero on slot 0.
    seq_overwrite = [
        (10.0, _frame({0: ("Kimmy", 1.0, "exact"), 3: ("Baxia", 1.0, "exact")})),
        (20.0, _frame({0: ("Kimmy", 1.0, "exact"), 3: ("Baxia", 1.0, "exact")})),
        (30.0, _frame({0: ("Julian", 0.81, "portrait_ncc"), 3: ("Baxia", 1.0, "exact")})),
    ]
    assert aggregate_draft_sequence(seq_overwrite).blue_picks[0].hero == "Kimmy"

    # Opposite case for Rule B: a real teammate swap (Baxia was already confirmed on blue[3]) at 0.81 DOES override slot 0.
    seq_swap = [
        (10.0, _frame({0: ("Kimmy", 1.0, "exact"), 3: ("Baxia", 1.0, "exact")})),
        (20.0, _frame({0: ("Kimmy", 1.0, "exact"), 3: ("Baxia", 1.0, "exact")})),
        (30.0, _frame({0: ("Baxia", 0.81, "portrait_ncc"), 3: ("Kimmy", 1.0, "exact")})),
    ]
    agg_swap = aggregate_draft_sequence(seq_swap)
    assert agg_swap.blue_picks[0].hero == "Baxia"
    assert agg_swap.blue_picks[3].hero == "Kimmy"


def test_t0177_select_draft_team_drops_emblem_subtext_and_keeps_main_tag():
    """Draft team badge selector picks dominant large tag or bottom-most tag, ignoring crest subtext (T-0177)."""
    from draftvision.ocr.draft import _select_draft_team_from_boxes
    from draftvision.ocr.engines import OCRBox

    # Case A: large bold tag beside tiny crest words -> picks dominant tall box.
    side_crest = [
        OCRBox("SOL", 0.95, (10, 15, 24, 12)),
        OCRBox("SOLAR", 0.98, (60, 15, 70, 42)),
        OCRBox("UNITED", 0.90, (10, 32, 30, 12)),
    ]
    assert _select_draft_team_from_boxes(side_crest) == ("SOLAR", 0.98)

    # Case B: stacked emblem text above bottom tag -> picks bottom-most tag.
    stacked = [
        OCRBox("APEX", 0.95, (20, 10, 40, 20)),
        OCRBox("PRO", 0.85, (25, 45, 25, 12)),
        OCRBox("APX", 0.92, (22, 68, 30, 18)),
    ]
    assert _select_draft_team_from_boxes(stacked) == ("APX", 0.92)

    # Case C: multi-word team name on the same baseline stays joined.
    same_row = [
        OCRBox("NORTH", 0.96, (10, 40, 50, 20)),
        OCRBox("STAR", 0.94, (68, 41, 45, 20)),
    ]
    assert _select_draft_team_from_boxes(same_row) == ("NORTH STAR", 0.94)

    # Case D: trailing flag-icon noise ('C=') is stripped cleanly.
    flag_noise = [OCRBox("VEX C=", 0.95, (10, 20, 60, 22))]
    assert _select_draft_team_from_boxes(flag_noise) == ("VEX", 0.95)


def test_t0177_match_ban_handles_flipped_and_zoomed_grayscale_icons_and_rejects_blank(tmp_path: Path):
    """match_ban matches horizontally mirrored and zoomed grayscale ban icons and rejects flat/unrelated crops (T-0177)."""
    import numpy as np

    resolver = HeroResolver(["Alpha", "Beta"])
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()

    # Build two distinct high-contrast structured synthetic portraits (made-up heroes).
    alpha = np.full((100, 100, 3), 30, dtype=np.uint8)
    cv2.circle(alpha, (35, 40), 18, (230, 220, 200), -1)
    cv2.rectangle(alpha, (55, 20), (88, 80), (180, 180, 180), 4)
    cv2.line(alpha, (12, 85), (88, 18), (255, 255, 255), 3)

    beta = np.full((100, 100, 3), 25, dtype=np.uint8)
    cv2.rectangle(beta, (18, 18), (82, 42), (240, 240, 240), -1)
    cv2.circle(beta, (50, 72), 20, (190, 190, 190), 4)

    cv2.imwrite(str(heroes_dir / "alpha.png"), alpha)
    cv2.imwrite(str(heroes_dir / "beta.png"), beta)

    matcher = PortraitTemplateMatcher(heroes_dir, resolver)

    # Horizontally flipped + desaturated + padded (zoomed-out) ban icon -> matches Alpha.
    flipped_gray = cv2.cvtColor(cv2.cvtColor(cv2.flip(alpha, 1), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    zoomed_out = np.full((96, 96, 3), 20, dtype=np.uint8)
    zoomed_out[14:82, 14:82] = cv2.resize(flipped_gray, (68, 68), interpolation=cv2.INTER_AREA)
    h1, s1 = matcher.match_ban(zoomed_out)
    assert h1 == "Alpha" and s1 >= 0.50

    # Zoomed-in crop (center 75% of Beta) -> matches Beta via big_tmpls.
    zoomed_in = cv2.cvtColor(cv2.cvtColor(beta[12:88, 12:88], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    h2, s2 = matcher.match_ban(zoomed_in)
    assert h2 == "Beta" and s2 >= 0.50

    # Opposite control: blank/flat empty ban slot returns (None, 0.0).
    blank = np.full((64, 64, 3), 40, dtype=np.uint8)
    h3, s3 = matcher.match_ban(blank)
    assert h3 is None and s3 == 0.0


def test_t0177_sibling_color_variants_and_vertical_wide_fallback(tmp_path: Path):
    """T-0177: heroes_chead sibling portraits enable splash matching for updated splash art and
    vertical_hero cards fall back to the wider 38% edge strip when shifted past 24%."""
    import numpy as np
    from draftvision.ocr.engines import OCRBox

    resolver = HeroResolver(["Alpha", "Beta"])
    heroes_dir = tmp_path / "heroes"
    chead_dir = tmp_path / "heroes_chead"
    heroes_dir.mkdir()
    chead_dir.mkdir()

    # Base circular portrait in heroes/ looks nothing like the revamped portrait in heroes_chead/.
    old_alpha = np.full((100, 100, 3), 20, dtype=np.uint8)
    cv2.rectangle(old_alpha, (10, 10), (90, 90), (40, 40, 210), 4)
    cv2.imwrite(str(heroes_dir / "alpha.png"), old_alpha)

    new_alpha = np.full((100, 100, 3), 30, dtype=np.uint8)
    cv2.circle(new_alpha, (50, 50), 30, (220, 190, 40), -1)
    cv2.line(new_alpha, (20, 25), (80, 75), (20, 20, 20), 4)
    cv2.line(new_alpha, (80, 25), (20, 75), (245, 245, 245), 3)
    cv2.imwrite(str(chead_dir / "alpha.png"), new_alpha)

    beta = np.full((100, 100, 3), 25, dtype=np.uint8)
    cv2.rectangle(beta, (18, 18), (82, 42), (60, 220, 60), -1)
    cv2.imwrite(str(heroes_dir / "beta.png"), beta)

    matcher = PortraitTemplateMatcher(heroes_dir, resolver)
    card = np.full((220, 140, 3), 18, dtype=np.uint8)
    card[40:136, 22:118] = cv2.resize(new_alpha, (96, 96), interpolation=cv2.INTER_AREA)
    hero, score = matcher.match_splash(card, scales=(20, 28, 38, 48, 58))
    assert hero == "Alpha" and score >= 0.85

    # Vertical-hero fallback: stub returns empty for 24% strip, returns 'Beta' when wider 38% crop is queried.
    prof = load_profile(REPO_ROOT / "profiles" / "mpl_id_s16_gf.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    returned_wide = False

    class _WideFallbackVision:
        def read_crops_parallel(self, crops, **_kw):
            nonlocal returned_wide
            out = {}
            for k in crops:
                if k == "wide" and not returned_wide:
                    returned_wide = True
                    out[k] = [OCRBox("BETA", 0.96, (0, 0, 40, 18))]
                else:
                    out[k] = []
            return out

    dr = parse_draft_frame(frame, prof, resolver, vision_engine=_WideFallbackVision())
    assert dr.blue_picks[0].hero == "Beta"


def test_t0177_vote_team_name_returns_null_on_low_confidence_split():
    """T-0177: when draft team OCR is low-confidence (<=0.55) and split across spellings, store NULL."""
    from draftvision.ocr.draft import DraftResult, DraftSlot, aggregate_draft_sequence

    def _dr(bt, bc, rt, rc):
        return DraftResult(
            blue_team=bt,
            red_team=rt,
            blue_picks=[DraftSlot("blue", i, None, None, None, None, None) for i in range(5)],
            red_picks=[DraftSlot("red", i, None, None, None, None, None) for i in range(5)],
            blue_bans=[None] * 5,
            red_bans=[None] * 5,
            fp_picks=None,
            fp_full=None,
            blue_team_confidence=bc,
            red_team_confidence=rc,
        )

    seq = [
        (10.0, _dr("NOVA", 0.98, "VXQ", 0.30)),
        (20.0, _dr("NOVA", 0.99, "VXO", 0.50)),
        (30.0, _dr("NOVA", 0.99, "VXQ", 0.30)),
        (40.0, _dr("NOVA", 0.98, "VXO", 0.50)),
    ]
    agg = aggregate_draft_sequence(seq)
    assert agg.blue_team == "NOVA"
    assert agg.red_team is None

    # Opposite case: unanimous low-confidence or confident winner (>0.55) is still kept.
    seq_confident = [
        (10.0, _dr("NOVA", 0.98, "VXQ", 0.92)),
        (20.0, _dr("NOVA", 0.99, "VXO", 0.50)),
    ]
    agg2 = aggregate_draft_sequence(seq_confident)
    assert agg2.red_team == "VXQ"


def test_t0177_aggregate_draft_keeps_settled_final_frame_last_pick_on_empty_slot():
    """T-0177: a genuine final-pick hero (>=0.82 portrait_ncc) on the last settled >=6-pick draft frame
    fills an empty slot even on sparse 1-frame coverage, without weakening mid-draft glitch rejection."""
    from draftvision.ocr.draft import DraftResult, DraftSlot, aggregate_draft_sequence

    def _mk(b_heroes, r_heroes):
        bp = [
            DraftSlot("blue", i, f"B{i}", b_heroes[i][0] if b_heroes[i] else None, 0.99, b_heroes[i][1] if b_heroes[i] else None, b_heroes[i][2] if b_heroes[i] else None)
            for i in range(5)
        ]
        rp = [
            DraftSlot("red", i, f"R{i}", r_heroes[i][0] if r_heroes[i] else None, 0.99, r_heroes[i][1] if r_heroes[i] else None, r_heroes[i][2] if r_heroes[i] else None)
            for i in range(5)
        ]
        return DraftResult("SOL", "LUN", bp, rp, [None] * 5, [None] * 5, None, None, blue_team_confidence=0.99, red_team_confidence=0.99)

    b_full = [("H0", 0.92, "portrait_ncc"), ("H1", 0.92, "portrait_ncc"), ("H2", 0.92, "portrait_ncc"), ("H3", 0.92, "portrait_ncc"), ("H4", 0.92, "portrait_ncc")]
    r_four = [("R0", 0.92, "portrait_ncc"), ("R1", 0.92, "portrait_ncc"), ("R2", 0.92, "portrait_ncc"), ("R3", 0.92, "portrait_ncc"), None]
    r_five = [*r_four[:4], ("R4", 0.83, "portrait_ncc")]

    seq = [
        (10.0, _mk(b_full, r_four)),
        (20.0, _mk(b_full, r_four)),
        (30.0, _mk(b_full, r_four)),
        (40.0, _mk(b_full, r_five)),
    ]
    agg = aggregate_draft_sequence(seq)
    assert agg.red_picks[4].hero == "R4"

    # Opposite case: low-confidence 0.78 on the final frame still stays NULL.
    r_weak = [*r_four[:4], ("R4", 0.78, "portrait_ncc")]
    seq_weak = [(10.0, _mk(b_full, r_four)), (20.0, _mk(b_full, r_four)), (30.0, _mk(b_full, r_four)), (40.0, _mk(b_full, r_weak))]
    assert aggregate_draft_sequence(seq_weak).red_picks[4].hero is None


def test_t0250_ban_matcher_margin_min_score_biased_templates_and_aspect_crop(tmp_path: Path):
    """T-0250 + T-0177 ban guards: biased smooth templates never match other greyscale portraits,
    near-identical twins fail the margin guard, weak noisy queries fail the min_score bar,
    bottom-clipped wide ban strips match via aspect-preserving upper-head crops, and cache keys are lossless."""
    import cv2
    import numpy as np

    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()

    rng = np.random.default_rng(2026)

    def _draw_synthetic_hero(idx: int) -> np.ndarray:
        img = np.full((100, 100, 3), 30, dtype=np.uint8)
        # Distinct high-contrast geometric face-like features per made-up hero.
        cx = 36 + (idx * 7) % 28
        cy = 34 + (idx * 5) % 24
        cv2.circle(img, (cx, cy), 18 + (idx % 9), (200 - idx * 6, 80 + idx * 8, 120 + idx * 5), -1)
        angle = (idx * 29) % 180
        cv2.ellipse(img, (50, 42), (34, 14), angle, 0, 360, (240, 240, 240), 4)
        for _k in range(3):
            x1 = int(rng.integers(10, 80))
            y1 = int(rng.integers(10, 80))
            x2 = int(rng.integers(10, 80))
            y2 = int(rng.integers(10, 80))
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)
        return img

    # Create 14 distinct made-up heroes + 3 smooth bright-center biased templates + 2 near-identical twins.
    names = [f"Synth{i:02d}" for i in range(14)] + ["BiasAlpha", "BiasBeta", "BiasGamma", "TwinOne", "TwinTwo"]
    imgs: dict[str, np.ndarray] = {}
    for i in range(14):
        imgs[f"Synth{i:02d}"] = _draw_synthetic_hero(i)

    yy, xx = np.ogrid[:100, :100]
    rad = np.sqrt((xx - 50.0) ** 2 + (yy - 50.0) ** 2)
    for b_idx, b_name in enumerate(("BiasAlpha", "BiasBeta", "BiasGamma")):
        # Smooth bright-center radial gradient (typical face-oval bias pattern).
        val = np.clip(225.0 - rad * (2.2 + 0.3 * b_idx), 20, 235).astype(np.uint8)
        imgs[b_name] = cv2.cvtColor(val, cv2.COLOR_GRAY2BGR)

    twin_base = _draw_synthetic_hero(99)
    twin_two = twin_base.copy()
    cv2.circle(twin_two, (14, 86), 4, (10, 10, 10), -1)  # tiny difference -> margin < 0.035
    imgs["TwinOne"] = twin_base
    imgs["TwinTwo"] = twin_two

    for name, im in imgs.items():
        cv2.imwrite(str(heroes_dir / f"{name}.png"), im)

    resolver = HeroResolver(names)
    matcher = PortraitTemplateMatcher(heroes_dir, resolver)

    # 1. Biased templates must NEVER match any unrelated greyscale portrait (0 false matches).
    biased_names = {"BiasAlpha", "BiasBeta", "BiasGamma"}
    for i in range(14):
        q_name = f"Synth{i:02d}"
        # Build a greyscale wide ban crop of a brand-new unseen hero (not in matcher) to test bias resistance.
        unseen = _draw_synthetic_hero(200 + i)
        gray_wide = cv2.cvtColor(cv2.cvtColor(unseen, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        gray_wide = cv2.resize(gray_wide[:74, :], (91, 74), interpolation=cv2.INTER_AREA)
        pred, _ = matcher.match_ban(gray_wide)
        assert pred not in biased_names, f"Biased template {pred} falsely matched unseen greyscale portrait {i}"
        # Self query for Synth00..Synth13 in wide aspect-preserving bottom-clipped ban box (top 65% of portrait)
        # matches its own hero cleanly!
        if i < 4:
            self_clip = imgs[q_name][2:68, 4:96]
            self_gray = cv2.cvtColor(cv2.cvtColor(self_clip, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            self_wide = cv2.resize(self_gray, (91, 74), interpolation=cv2.INTER_AREA)
            m_hero, m_score = matcher.match_ban(self_wide)
            assert m_hero == q_name and m_score >= 0.45

    # 2. Margin guard: near-identical TwinOne vs TwinTwo must stay None (fails if margin check removed).
    twin_gray = cv2.cvtColor(cv2.cvtColor(twin_base, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    t_pred, t_score = matcher.match_ban(twin_gray)
    assert t_pred is None and t_score >= 0.85

    # 3. Score bar: pure structured noise scoring below min_score stays None (fails if min_score dropped to 0.10).
    noise = rng.integers(0, 256, size=(74, 91), dtype=np.uint8)
    noise_bgr = cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)
    n_pred, _ = matcher.match_ban(noise_bgr)
    assert n_pred is None

    # 4. Lossless cache key: two crops identical under 16x16//8 quantization do NOT collide in cache.
    base_crop = cv2.cvtColor(cv2.cvtColor(imgs["Synth00"], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    base_crop = cv2.resize(base_crop, (64, 64), interpolation=cv2.INTER_AREA)
    alt_crop = base_crop.copy()
    # Add fine 1-pixel checkerboard perturbation (+/-3) that vanishes under 16x16//8 box averaging.
    alt_crop[::2, ::2] = np.clip(alt_crop[::2, ::2].astype(np.int16) + 3, 0, 255).astype(np.uint8)
    alt_crop[1::2, 1::2] = np.clip(alt_crop[1::2, 1::2].astype(np.int16) - 3, 0, 255).astype(np.uint8)
    matcher._ban_result_cache.clear()
    matcher.match_ban(base_crop)
    matcher.match_ban(alt_crop)
    assert len(matcher._ban_result_cache) == 2


def test_t0254_ban_matcher_min_score_bar_without_zscore_and_white_card_fill_guard(tmp_path: Path):
    """T-0254 / T-0177 guards:
    1) On a 2-hero catalog (no z-score gating), a weak query below min_score stays None.
    2) fill_draft_portraits skips bright-white unpicked cards (white_frac >= 0.30) without calling match_splash."""
    import cv2
    import numpy as np
    from draftvision.ocr.draft import DraftResult, DraftSlot, fill_draft_portraits
    from draftvision.profiles import load_profile

    # 1. Tiny 2-hero catalog: query has faint similarity (< min_score=0.47, > 0.15) to HeroA and low similarity to HeroB.
    hdir = tmp_path / "tiny_heroes"
    hdir.mkdir()
    im_a = np.full((100, 100, 3), 40, dtype=np.uint8)
    cv2.circle(im_a, (50, 50), 28, (220, 220, 220), -1)
    cv2.rectangle(im_a, (30, 30), (70, 50), (30, 30, 30), -1)
    im_b = np.full((100, 100, 3), 40, dtype=np.uint8)
    for k in range(0, 100, 12):
        cv2.line(im_b, (k, 0), (k, 99), (230, 230, 230), 3)
    cv2.imwrite(str(hdir / "HeroA.png"), im_a)
    cv2.imwrite(str(hdir / "HeroB.png"), im_b)
    pm = PortraitTemplateMatcher(hdir, HeroResolver(["HeroA", "HeroB"]))
    # Pure distractor with slight bottom rectangle gives weak correlation (< 0.47, > 0.15) to HeroA.
    distractor = np.full((100, 100, 3), 40, dtype=np.uint8)
    for k in range(0, 100, 14):
        cv2.line(distractor, (0, k), (99, k), (230, 230, 230), 4)
    cv2.rectangle(distractor, (10, 55), (90, 90), (220, 220, 220), -1)
    pred, sc = pm.match_ban(distractor)
    assert pred is None and 0.15 < sc < 0.47, f"got pred={pred} sc={sc:.3f}"
    # Prove it is specifically the default min_score floor (not margin) that rejects it:
    pm._ban_result_cache.clear()
    pred_low, sc_low = pm.match_ban(distractor, min_score=0.05)
    assert pred_low is not None and abs(sc_low - sc) < 1e-6

    # 2. fill_draft_portraits must NOT call match_splash on bright-white unpicked cards.
    prof = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml")
    white_frame = np.full((1080, 1920, 3), 245, dtype=np.uint8)

    class _SpyPortraitMatcher:
        def __init__(self):
            self.splash_calls = 0

        def match_splash(self, crop, **kw):
            self.splash_calls += 1
            return ("HeroA", 0.95)

        def match_ban(self, crop, **kw):
            return (None, 0.0)

    spy = _SpyPortraitMatcher()
    empty_dr = DraftResult(
        blue_team="SOL",
        red_team="LUN",
        blue_picks=[DraftSlot("blue", i, f"B{i}", None, 0.95, None) for i in range(5)],
        red_picks=[DraftSlot("red", i, f"R{i}", None, 0.95, None) for i in range(5)],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )
    filled = fill_draft_portraits(white_frame, prof, HeroResolver(["HeroA", "HeroB"]), empty_dr, spy)  # type: ignore[arg-type]
    assert spy.splash_calls == 0
    assert all(s.hero is None for s in (*filled.blue_picks, *filled.red_picks))


def test_t0250_ban_matcher_recovers_tilted_portrait_via_rotation_fallback(tmp_path: Path):
    """T-0250: a ban portrait tilted ~18 degrees fails 0-deg matching but is recovered by the strict +/-18 deg fallback."""
    import cv2
    import numpy as np

    hdir = tmp_path / "rot_heroes"
    hdir.mkdir()
    im_a = np.full((100, 100, 3), 30, dtype=np.uint8)
    # Asymmetric high-contrast synthetic face/emblem that decorrelates at 18 deg rotation.
    cv2.line(im_a, (20, 22), (80, 22), (240, 240, 240), 4)
    cv2.line(im_a, (24, 34), (76, 34), (210, 210, 210), 3)
    cv2.rectangle(im_a, (26, 46), (44, 62), (235, 235, 235), -1)
    cv2.rectangle(im_a, (58, 46), (74, 72), (235, 235, 235), 2)
    cv2.line(im_a, (30, 80), (70, 80), (225, 225, 225), 3)

    im_b = np.full((100, 100, 3), 30, dtype=np.uint8)
    for k in range(10, 95, 14):
        cv2.line(im_b, (k, 10), (k, 90), (220, 220, 220), 3)

    cv2.imwrite(str(hdir / "HeroA.png"), im_a)
    cv2.imwrite(str(hdir / "HeroB.png"), im_b)
    pm = PortraitTemplateMatcher(hdir, HeroResolver(["HeroA", "HeroB"]))

    # Tilt HeroA by -18 degrees (so +18 degree un-rotation in match_ban aligns it cleanly).
    mat = cv2.getRotationMatrix2D((50.0, 50.0), -18.0, 1.0)
    tilted = cv2.warpAffine(im_a, mat, (100, 100), borderMode=cv2.BORDER_REPLICATE)
    pred, sc = pm.match_ban(tilted)
    assert pred == "HeroA" and sc >= 0.70


def test_t0274_ban_matcher_enforces_zscore_bar_and_0485_min_score(tmp_path: Path, monkeypatch):
    """T-0274 / T-0250 guards:
    1) A candidate passing min_score (>=0.485) and margin (>=0.04) but failing z_score (<3.8) stays None.
    2) A candidate scoring 0.44 (above 0.40, below default min_score=0.485) with margin 0.06 (<0.08) stays None."""
    import cv2
    import numpy as np

    hdir = tmp_path / "cal_heroes"
    hdir.mkdir()
    names = [f"SynthHero{i:02d}" for i in range(15)]
    base = np.full((80, 80, 3), 40, dtype=np.uint8)
    cv2.circle(base, (40, 40), 20, (210, 210, 210), -1)
    for n in names:
        cv2.imwrite(str(hdir / f"{n}.png"), base)
    pm = PortraitTemplateMatcher(hdir, HeroResolver(names))

    # Non-flat query so std >= 10 check passes.
    query = base.copy()
    cv2.rectangle(query, (10, 10), (35, 35), (240, 240, 240), -1)

    # 1. Passes score (0.51 >= 0.485) and margin (0.05 >= 0.04), fails z_score (~2.9 < 3.8) -> None.
    low_z_scores = [(0.51, "SynthHero00"), (0.46, "SynthHero01")] + [
        (0.44 - 0.01 * k, f"SynthHero{k + 2:02d}") for k in range(13)
    ]
    monkeypatch.setattr(pm, "_score_ban_gray", lambda _g: list(low_z_scores))
    pm._ban_result_cache.clear()
    pred_z, _ = pm.match_ban(query)
    assert pred_z is None

    # 2. Score 0.44 (strictly between 0.40 and 0.485) with margin 0.06 (>=0.04, <0.08) and high z_score (~6.0) -> None.
    sub_floor_scores = [(0.44, "SynthHero00"), (0.38, "SynthHero01")] + [
        (0.28 - 0.005 * k, f"SynthHero{k + 2:02d}") for k in range(13)
    ]
    monkeypatch.setattr(pm, "_score_ban_gray", lambda _g: list(sub_floor_scores))
    pm._ban_result_cache.clear()
    pred_f, sc_f = pm.match_ban(query)
    assert pred_f is None and abs(sc_f - 0.44) < 1e-4







