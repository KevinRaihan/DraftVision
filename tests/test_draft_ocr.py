from pathlib import Path

import cv2
import pytest

from draftvision.ocr.draft import (
    DraftResult,
    DraftSlot,
    HeroResolver,
    PortraitTemplateMatcher,
    _null_colliding_bans,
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
        OCRBox("AeronnShikii", 0.96, (10, 60, 100, 18)),
        OCRBox("Zhu Xin", 0.92, (15, 82, 80, 16)),
    ]
    ign, ign_c, hero, hero_c, kind = parse_card_ocr_boxes(boxes, r)
    assert ign == "AeronnShikii" and ign_c == 0.96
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
        blue_team="TLID",
        red_team="FNOP",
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
    assert m["blue_team"] == "TLID" and m["red_team"] == "FNOP" and m["fp_picks"] == "a" * 64
    p0 = conn.execute("SELECT ign, hero FROM vod_players WHERE match_id='m6_g5' AND side='blue' AND slot=0").fetchone()
    assert p0["ign"] == "B0" and p0["hero"] == "Zhuxin"
    conn.close()


@pytest.mark.skipif(
    not (M6_DRAFT_FRAME.exists() and CATALOG_PATH.exists() and HEROES_DIR.exists()),
    reason="M6 draft calibration frame or catalog assets missing",
)
def test_m6_draft_frame_300s_ban_threshold_rejects_false_lesley():
    prof = load_profile(REPO_ROOT / "profiles" / "m6_world.yaml")
    resolver = HeroResolver.from_catalog(CATALOG_PATH)
    matcher = PortraitTemplateMatcher(HEROES_DIR, resolver)
    im = cv2.imread(str(M6_DRAFT_FRAME), cv2.IMREAD_COLOR)
    assert im is not None
    res = parse_draft_frame(im, prof, resolver, matcher=matcher)
    # Blue ban 3 previously misread as Lesley at 0.527 -> stricter 0.58 threshold must reject it.
    assert res.blue_bans[3] != "Lesley"
    assert res.blue_team_confidence is None or res.blue_team_confidence > 0.0
