from draftvision.ocr.draft import DraftResult, DraftSlot, HeroResolver, parse_card_ocr_boxes, save_draft_to_db
from draftvision.ocr.engines import OCRBox
from draftvision.schema import open_db


HEROES = [
    "Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger",
    "Irithel", "Khaleed", "Edith", "Alpha", "Yve",
    "Alice", "Alucard", "Yi Sun-shin", "Popol and Kupa",
]


def test_hero_resolver_handles_normalization_typos_and_ambiguity():
    r = HeroResolver(HEROES)
    assert r.resolve("Zhu Xin") == "Zhuxin"
    assert r.resolve("yi sun shin") == "Yi Sun-shin"
    assert r.resolve("Popol Kupa") == "Popol and Kupa"
    assert r.resolve("Hayabuzo") is None  # edit distance 2 -> never guessed
    assert r.resolve("Hayabussa") == "Hayabusa"  # unique edit distance 1
    assert r.resolve("ali") is None  # ambiguous prefix (Alice, Alucard)
    assert r.resolve("unknown") is None


def test_parse_card_ocr_boxes_separates_ign_and_hero():
    r = HeroResolver(HEROES)
    boxes = [
        OCRBox("9.8%", 0.99, (10, 5, 40, 15)),
        OCRBox("PICK/BAN", 0.99, (10, 20, 60, 15)),
        OCRBox("AeronnShikii", 0.96, (10, 60, 100, 18)),
        OCRBox("Zhu Xin", 0.92, (15, 82, 80, 16)),
    ]
    ign, ign_c, hero, hero_c = parse_card_ocr_boxes(boxes, r)
    assert ign == "AeronnShikii" and ign_c == 0.96
    assert hero == "Zhuxin" and hero_c == 0.92


def test_save_draft_to_db_persists_match_players_and_events():
    conn = open_db(":memory:")
    blue_picks = [
        DraftSlot("blue", i, f"B{i}", h, 0.95, 0.94)
        for i, h in enumerate(["Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger"])
    ]
    red_picks = [
        DraftSlot("red", i, f"R{i}", h, 0.95, 0.94)
        for i, h in enumerate(["Irithel", "Khaleed", "Edith", "Alpha", "Yve"])
    ]
    draft = DraftResult(
        blue_team="TLID",
        red_team="FNOP",
        blue_picks=blue_picks,
        red_picks=red_picks,
        blue_bans=["Alice", None, None, None, None],
        red_bans=["Alucard", None, None, None, None],
        fp_picks="a" * 64,
        fp_full=None,
    )
    save_draft_to_db(conn, "m6_g5", draft, vod_time_s=300.0, profile_name="m6_world")

    m = conn.execute("SELECT blue_team, red_team, fp_picks FROM vod_matches WHERE match_id='m6_g5'").fetchone()
    assert m["blue_team"] == "TLID" and m["red_team"] == "FNOP" and m["fp_picks"] == "a" * 64
    assert conn.execute("SELECT COUNT(*) FROM vod_players WHERE match_id='m6_g5'").fetchone()[0] == 10
    assert conn.execute("SELECT COUNT(*) FROM vod_events WHERE event_type='DRAFT_PICK'").fetchone()[0] == 10
    assert conn.execute("SELECT COUNT(*) FROM vod_events WHERE event_type='DRAFT_BAN'").fetchone()[0] == 2
    conn.close()
