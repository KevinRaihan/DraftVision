import pytest

from draftvision.ocr.draft import HeroResolver
from draftvision.ocr.engines import OCRBox
from draftvision.ocr.postgame import parse_postgame_lines, reconcile_postgame_with_hud, save_postgame_to_db
from draftvision.schema import open_db


def test_parse_postgame_lines_xband_binding_per_field_conf_and_ign_guard():
    resolver = HeroResolver(
        ["Zhuxin", "Hayabusa", "Hilda", "Carmilla", "Granger", "Irithel", "Khaleed", "Edith", "Alpha", "Yve", "Fredrinn", "Natan"]
    )
    width, height = 1000, 500
    boxes = [
        # Blue side (left half: x in 0..500)
        OCRBox("Vexlor", 0.95, (20, 20, 90, 20)),
        OCRBox("Zhuxin", 0.96, (125, 20, 60, 20)),
        OCRBox("2/2/6", 0.99, (220, 20, 50, 20)),
        OCRBox("10.2K", 0.97, (300, 20, 50, 20)),
        OCRBox("72%", 0.95, (380, 20, 40, 20)),
        OCRBox("7.4", 0.94, (430, 20, 30, 20)),

        # Slot 1: IGN "Fred" must NOT resolve to Fredrinn; dropped-K gold "13.1" in gold band must NOT become mvp_score!
        OCRBox("Fred", 0.95, (20, 120, 60, 20)),
        OCRBox("0/3/10", 0.99, (220, 120, 50, 20)),
        OCRBox("13.1", 0.90, (300, 120, 50, 20)),  # dropped K in gold band -> gold None AND mvp_score None!

        # Slot 2: IGN "Nathan" must stay IGN; missed gold must NOT shift hero_damage (45,200 in hero_damage band) into gold!
        OCRBox("Nathan", 0.95, (20, 220, 70, 20)),
        OCRBox("3/1/7", 0.99, (220, 220, 50, 20)),
        OCRBox("45,200", 0.93, (350, 220, 45, 20)),

        OCRBox("Kaelen", 0.95, (20, 320, 80, 20)),
        OCRBox("6/3/2", 0.99, (220, 320, 50, 20)),
        OCRBox("11.0K", 0.97, (300, 320, 50, 20)),

        OCRBox("Dorin", 0.95, (20, 420, 60, 20)),
        OCRBox("2/4/7", 0.99, (220, 420, 50, 20)),
        OCRBox("8.4K", 0.97, (300, 420, 50, 20)),

        # Red side (right half: x in 500..1000)
        OCRBox("VICTORY", 0.99, (700, 2, 80, 14)),
        OCRBox("Talen", 0.98, (530, 20, 60, 20)),
        OCRBox("5/2/7", 0.99, (640, 20, 50, 20)),
        OCRBox("13.1K", 0.97, (740, 20, 50, 20)),
        OCRBox("MVP", 0.99, (845, 20, 35, 20)),
        OCRBox("10.8", 0.98, (885, 20, 35, 20)),
        OCRBox("85%", 0.96, (930, 20, 40, 20)),

        OCRBox("Morven", 0.95, (530, 120, 60, 20)),
        OCRBox("3/6/8", 0.99, (640, 120, 50, 20)),
        OCRBox("8.5K", 0.97, (740, 120, 50, 20)),

        OCRBox("BramVex", 0.95, (530, 220, 90, 20)),
        OCRBox("1/3/9", 0.99, (640, 220, 50, 20)),
        OCRBox("9.0K", 0.97, (740, 220, 50, 20)),

        OCRBox("K1NGRUN", 0.95, (530, 320, 90, 20)),
        OCRBox("3/1/6", 0.99, (640, 320, 50, 20)),
        OCRBox("11.2K", 0.97, (740, 320, 50, 20)),

        OCRBox("Orin", 0.95, (530, 420, 60, 20)),
        OCRBox("1/1/6", 0.99, (640, 420, 50, 20)),
        OCRBox("9.2K", 0.97, (740, 420, 50, 20)),
    ]

    pg = parse_postgame_lines(boxes, width, height, resolver=resolver)
    assert pg.winner_side == "red"
    assert pg.blue_kills == 13 and pg.red_kills == 13
    assert pg.red_gold == 51000
    assert pg.blue_gold is None  # missing slots 1 & 2 gold -> total stays NULL!

    # Slot 0: per-field confidences populated
    assert pg.rows[0].hero == "Zhuxin" and pg.rows[0].teamfight_participation == 0.72
    assert pg.rows[0].field_confidences["gold"] == 0.97
    assert pg.rows[0].field_confidences["kda"] == 0.99

    # Slot 1: IGN "Fred" preserved, dropped-K "13.1" does NOT corrupt mvp_score!
    assert pg.rows[1].ign == "Fred" and pg.rows[1].hero is None
    assert pg.rows[1].gold is None and pg.rows[1].mvp_score is None

    # Slot 2: IGN "Nathan" preserved, hero_damage stays in hero_damage and NEVER shifts into gold!
    assert pg.rows[2].ign == "Nathan" and pg.rows[2].hero is None
    assert pg.rows[2].gold is None and pg.rows[2].hero_damage == 45200

    # Red slot 0: MVP + score parsed strictly inside MVP band
    assert pg.rows[5].ign == "Talen" and pg.rows[5].is_mvp == 1 and pg.rows[5].mvp_score == 10.8

    # Reconcile matching & mismatched HUD
    rec_ok = reconcile_postgame_with_hud(pg, hud_blue_kills=13, hud_red_kills=13, hud_red_gold=50500)
    assert rec_ok.reconciled_with_hud == 1
    assert reconcile_postgame_with_hud(pg, hud_blue_kills=5, hud_red_kills=13).reconciled_with_hud == 0
    assert reconcile_postgame_with_hud(pg, hud_blue_kills=None, hud_red_kills=None).reconciled_with_hud is None

    # Persist to SQLite (including per-field confidences JSON, T-0120)
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('m6_g5')")
    save_postgame_to_db(conn, "m6_g5", rec_ok)
    assert conn.execute("SELECT COUNT(*) FROM vod_player_postgame WHERE match_id='m6_g5'").fetchone()[0] == 10
    row_r0 = conn.execute(
        "SELECT reconciled_with_hud, field_confidences_json FROM vod_player_postgame WHERE side='red' AND slot=0"
    ).fetchone()
    assert row_r0[0] == 1 and "kda" in row_r0[1] and "gold" in row_r0[1]
    conn.close()


def test_t0120_empty_hero_damage_stays_null_without_shifting_damage_taken_and_postswap_backfill():
    """T-0120 + Phase 3: per-column damage x-bands keep unread hero_damage NULL; post-game backfills post-swap heroes."""
    from draftvision.ocr.draft import DraftResult, DraftSlot, aggregate_draft_sequence, save_draft_to_db

    width, height = 1000, 500
    # Blue slot 0 has NO hero_damage (band 0.68..0.80 empty), HAS damage_taken=68,400 at rx=0.84, turret_damage=5,100 at rx=0.94!
    boxes = [
        OCRBox("Talen", 0.95, (20, 20, 60, 20)),
        OCRBox("5/1/4", 0.99, (200, 20, 50, 20)),
        OCRBox("13.1K", 0.97, (275, 20, 45, 20)),   # rx = 0.595 (gold band 0.48..0.68)
        OCRBox("68,400", 0.94, (405, 20, 35, 20)),  # rx = 0.845 (damage_taken band 0.80..0.90)
        OCRBox("5,100", 0.92, (455, 20, 30, 20)),   # rx = 0.940 (turret_damage band 0.90..1.00)
    ]
    pg = parse_postgame_lines(boxes, width, height)
    r0 = pg.rows[0]
    assert r0.gold == 13100
    assert r0.hero_damage is None
    assert r0.damage_taken == 68400
    assert r0.turret_damage == 5100
    assert r0.field_confidences["damage_taken"] == 0.94
    assert r0.field_confidences["turret_damage"] == 0.92

    # Late-draft aggregate_draft_sequence overrides pre-swap hero (Talen: Yve -> Irithel) on confident later frame!
    d_early = DraftResult(
        blue_team="SOLA",
        red_team="VEXA",
        blue_team_confidence=0.9,
        red_team_confidence=0.9,
        blue_picks=[DraftSlot("blue", i, f"B{i}", None, 0.9, None) for i in range(5)],
        red_picks=[
            DraftSlot("red", 0, "Orin", "Irithel", 0.95, 0.92),
            DraftSlot("red", 1, "K1NGRUN", "Alpha", 0.95, 0.95),
            DraftSlot("red", 2, "Bram Vex", None, 0.95, None),
            DraftSlot("red", 3, "Morven", "Khaleed", 0.95, 0.95),
            DraftSlot("red", 4, "Talen", "Yve", 0.95, 0.95),
        ],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )
    d_late = DraftResult(
        blue_team="SOLA",
        red_team="VEXA",
        blue_team_confidence=0.9,
        red_team_confidence=0.9,
        blue_picks=[DraftSlot("blue", i, f"B{i}", None, 0.9, None) for i in range(5)],
        red_picks=[
            DraftSlot("red", 0, "Orin", "Edith", 0.95, 0.95),
            DraftSlot("red", 1, "K1NGRUN", None, 0.95, None),
            DraftSlot("red", 2, "Bram Vex", "Yve", 0.95, 0.95),
            DraftSlot("red", 3, "Morven", None, 0.95, None),
            DraftSlot("red", 4, "Talen", "Irithel", 0.95, 0.96),
        ],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )
    agg = aggregate_draft_sequence([(300.0, d_early), (315.0, d_late)])
    red_map = {s.ign: s.hero for s in agg.red_picks}
    assert red_map == {
        "Orin": "Edith",
        "K1NGRUN": "Alpha",
        "Bram Vex": "Yve",
        "Morven": "Khaleed",
        "Talen": "Irithel",
    }

    # Post-game backfill updates pre-swap draft hero in SQLite by matching IGN!
    conn = open_db(":memory:")
    save_draft_to_db(conn, "m_swap", d_early, vod_time_s=300.0, profile_name="m6_world")
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult

    pg_swap = PostGameResult(
        rows=[
            PostGamePlayerRow("red", 0, ign="Talen", hero="Irithel", kills=6, deaths=0, assists=4, gold=14000, confidence=0.95, field_confidences={"hero": 0.98, "ign": 0.99}),
            PostGamePlayerRow("red", 2, ign="Bram Vex", hero="Yve", kills=2, deaths=1, assists=9, gold=11000, confidence=0.95, field_confidences={"hero": 0.97, "ign": 0.99}),
        ],
        blue_kills=None,
        red_kills=None,
        blue_gold=None,
        red_gold=None,
        winner_side="red",
        reconciled_with_hud=None,
    )
    save_postgame_to_db(conn, "m_swap", pg_swap)
    talen_hero = conn.execute(
        "SELECT hero FROM vod_players WHERE match_id='m_swap' AND side='red' AND ign='Talen'"
    ).fetchone()[0]
    assert talen_hero == "Irithel"
    conn.close()


@pytest.mark.local
def test_t0120_real_mpl_s16_gf_postgame_screen_10_of_10():
    """T-0120 real-frame proof on MPL ID S16 Grand Finals Game 1 results screen (mpl_11735s.png)."""
    from pathlib import Path
    import cv2
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile
    from tests._local import require_local_paths

    repo = Path(__file__).resolve().parent.parent
    img_path = repo / "outputs" / "phase3_cal" / "mpl_11735s.png"
    cat_path = repo / "data" / "catalog" / "catalog.json"
    require_local_paths(img_path, cat_path)

    prof = load_profile(repo / "profiles" / "mpl_id_s16_gf.yaml")
    resolver = HeroResolver.from_catalog(cat_path)
    pg = parse_postgame_frame(
        cv2.imread(str(img_path), cv2.IMREAD_COLOR),
        prof,
        resolver=resolver,
        hud_blue_kills=12,
        hud_red_kills=21,
    )
    assert pg.winner_side == "red"
    assert pg.blue_kills == 12 and pg.red_kills == 21
    assert pg.blue_gold == 57411 and pg.red_gold == 62683
    assert pg.reconciled_with_hud == 1
    assert [r.hero for r in pg.rows if r.side == "blue"] == ["Uranus", "Lancelot", "Pharsa", "Grock", "Harith"]
    assert [r.hero for r in pg.rows if r.side == "red"] == ["Yu Zhong", "Hayabusa", "Kimmy", "Khaleed", "Granger"]

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('mpl_g1', 'mpl_id_s16_gf')")
    save_postgame_to_db(conn, "mpl_g1", pg)
    m = conn.execute("SELECT winner_side, fp_picks, fp_unordered FROM vod_matches WHERE match_id='mpl_g1'").fetchone()
    assert m["winner_side"] == "red"
    assert m["fp_picks"] is not None and len(m["fp_picks"]) == 64
    assert m["fp_unordered"] is not None and len(m["fp_unordered"]) == 64
    conn.close()


def test_t0165_no_empty_rows_stored_and_hud_slot_alignment_prevents_player_swap():
    """T-0165: empty PostGameResult stores 0 rows; reversed/shuffled rows align via IGN + verified hud_slot, never swapping."""
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult, count_postgame_core_values

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m165', 'm6_world')")
    # 1. Saving an empty PostGameResult (e.g. MVP or transition screen) must store 0 rows (never 10 empty rows!).
    empty_pg = PostGameResult(
        rows=[PostGamePlayerRow(side, i) for side in ("blue", "red") for i in range(5)],
        blue_kills=None,
        red_kills=None,
        blue_gold=None,
        red_gold=None,
        winner_side=None,
        reconciled_with_hud=None,
    )
    assert count_postgame_core_values(empty_pg) == 0
    save_postgame_to_db(conn, "m165", empty_pg)
    assert conn.execute("SELECT COUNT(*) FROM vod_player_postgame WHERE match_id='m165'").fetchone()[0] == 0

    # 2. Reversed Red side (draft slot 0..4 = hud_slot 4..0): rows 3 & 4 have unread IGNs ->
    #    verified hud_slot order aligns row 3 -> Kaelen (slot 1) and row 4 -> Dorin (slot 0), never swapping!
    red_players = [
        (0, 4, "Dorin", "Hylos"),
        (1, 3, "Kaelen", "Hayabusa"),
        (2, 2, "solvik", "Lylia"),
        (3, 1, "Wexin", "Chou"),
        (4, 0, "Vexlor", "Granger"),
    ]
    for sl, hsl, ign, hero in red_players:
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, hud_slot, ign, ign_confidence, hero, hero_confidence) VALUES ('m165', 'red', ?, ?, ?, 0.95, ?, 0.9)",
            (sl, hsl, ign, hero),
        )
    conn.commit()

    pg_rev = PostGameResult(
        rows=[
            PostGamePlayerRow("red", 0, ign="VEXLOR", kills=2, deaths=3, assists=3, gold=10200, confidence=0.95),
            PostGamePlayerRow("red", 1, ign="WEXIN", kills=0, deaths=4, assists=4, gold=5200, confidence=0.95),
            PostGamePlayerRow("red", 2, ign="SOLVIK", kills=1, deaths=2, assists=5, gold=6500, confidence=0.95),
            PostGamePlayerRow("red", 3, ign=None, kills=3, deaths=3, assists=3, gold=8300, confidence=0.95),
            PostGamePlayerRow("red", 4, ign=None, kills=1, deaths=4, assists=3, gold=5400, confidence=0.95),
        ],
        blue_kills=None,
        red_kills=7,
        blue_gold=None,
        red_gold=35600,
        winner_side="blue",
        reconciled_with_hud=None,
    )
    save_postgame_to_db(conn, "m165", pg_rev, backfill_players=False)
    got = conn.execute(
        """
        SELECT p.ign, g.kills, g.deaths, g.assists, g.gold
        FROM vod_player_postgame g
        JOIN vod_players p ON p.match_id=g.match_id AND p.side=g.side AND p.slot=g.slot
        WHERE g.match_id='m165' AND g.side='red'
        ORDER BY g.slot
        """
    ).fetchall()
    assert [tuple(r) for r in got] == [
        ("Dorin", 1, 4, 3, 5400),
        ("Kaelen", 3, 3, 3, 8300),
        ("solvik", 1, 2, 5, 6500),
        ("Wexin", 0, 4, 4, 5200),
        ("Vexlor", 2, 3, 3, 10200),
    ]

    # 3. Opposite case: without hud_slot and with 2 unread IGNs, ambiguous rows are NOT swapped onto random slots!
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m165_amb', 'm6_world')")
    for sl, _, ign, hero in red_players:
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, hud_slot, ign, ign_confidence, hero, hero_confidence) VALUES ('m165_amb', 'red', ?, NULL, ?, 0.95, ?, 0.9)",
            (sl, ign, hero),
        )
    conn.commit()
    save_postgame_to_db(conn, "m165_amb", pg_rev, backfill_players=False)
    amb_igns = {
        r[0]
        for r in conn.execute(
            """
            SELECT p.ign FROM vod_player_postgame g
            JOIN vod_players p ON p.match_id=g.match_id AND p.side=g.side AND p.slot=g.slot
            WHERE g.match_id='m165_amb'
            """
        ).fetchall()
    }
    assert amb_igns == {"Vexlor", "Wexin", "solvik"}
    conn.close()


def test_t0170_clean_card_label_strips_leading_and_trailing_role_icon_noise():
    """T-0170 rule A: mirrored M6 cards have role icons on left (blue) and right (red) that OCR as symbols/codes."""
    from draftvision.ocr.postgame import _clean_card_label

    assert _clean_card_label("FZ1 MORVEN") == "MORVEN"
    assert _clean_card_label("F1 ZARO") == "ZARO"
    assert _clean_card_label("/ BRAMVEX") == "BRAMVEX"
    assert _clean_card_label("* K1NGRUN") == "K1NGRUN"
    assert _clean_card_label("KORN 21") == "KORN"
    assert _clean_card_label("ZYNX FA") == "ZYNX"
    assert _clean_card_label('DRAVENK "/') == "DRAVENK"
    assert _clean_card_label("VEXON -") == "VEXON"
    # Opposite case: normal multi-word IGN without role noise is preserved intact.
    assert _clean_card_label("Bram Vex") == "Bram Vex"


def test_t0170_match_postgame_ign_handles_trailing_role_icon_tokens():
    """T-0170 rule B: red-side postgame IGNs with trailing role-icon tokens match canonical team IGNs."""
    from draftvision.ocr.postgame import _match_postgame_ign_to_known

    candidates = [(0, "Nalo"), (1, "Korn"), (2, "Dravenk"), (3, "Taro"), (4, "Vexon")]
    assert _match_postgame_ign_to_known("KORN 21", candidates, used_slots=set()) == (1, "Korn")
    assert _match_postgame_ign_to_known('DRAVENK "/', candidates, used_slots=set()) == (2, "Dravenk")
    assert _match_postgame_ign_to_known("VEXON -", candidates, used_slots=set()) == (4, "Vexon")

    red_cands = [(0, "kranM"), (1, "Selyx"), (2, "Stornex"), (3, "ZynX"), (4, "Volaris")]
    assert _match_postgame_ign_to_known("ZYNX FA", red_cands, used_slots=set()) == (3, "ZynX")
    # Opposite case: unrelated OCR token stays unmatched (None, None).
    assert _match_postgame_ign_to_known("UNKNOWN 21", red_cands, used_slots=set()) == (None, None)


def test_t0170_mirrored_cards_rapidocr_fallback_reads_misread_k_gold_without_inventing_digits():
    """T-0170 rule C: when Vision misreads K-gold (e.g. Cyrillic '4.ЗК'), RapidOCR fallback recovers exact K precision."""
    from pathlib import Path
    import numpy as np
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    repo = Path(__file__).resolve().parent.parent
    prof = load_profile(repo / "profiles" / "m6_world.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _FakeVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            # Each mirrored_cards row crop is ~922x175; gold band for m6_world is [0.42, 0.60] -> x ~ 450.
            return {
                "blue_0": [
                    OCRBox("VELOR", 0.98, (260, 100, 120, 24)),
                    OCRBox("3/2/5", 0.99, (260, 55, 90, 24)),
                    OCRBox("7.8K", 0.95, (430, 55, 80, 24)),
                ],
                "blue_1": [
                    OCRBox("F1 ZARO", 0.92, (260, 100, 120, 24)),
                    OCRBox("1/3/4", 0.99, (260, 55, 90, 24)),
                    OCRBox("4.\u0417\u041a", 0.30, (430, 55, 80, 24)),  # Cyrillic misread of '4.3K'
                ],
                "blue_2": [
                    OCRBox("/ RENO", 0.95, (260, 100, 120, 24)),
                    OCRBox("1/3/5", 0.99, (260, 55, 90, 24)),
                    OCRBox("?.?X", 0.25, (430, 55, 80, 24)),  # unreadable even by fallback
                ],
            }

    class _FakeRapid:
        def __init__(self):
            self.calls = 0

        def read_line(self, crop):
            self.calls += 1
            # First fallback call is blue_1 ('4.3K'); second is blue_2 (non-K '7.8' -> must NOT invent K gold!).
            if self.calls == 1:
                return ("4.3K", 0.9965)
            return ("7.8", 0.85)

    rapid = _FakeRapid()
    pg = parse_postgame_frame(frame, prof, vision_engine=_FakeVision(), rapid_engine=rapid)
    assert rapid.calls == 2

    b0, b1, b2 = pg.rows[0], pg.rows[1], pg.rows[2]
    assert b0.gold == 7800 and b0.gold % 100 == 0
    assert b1.ign == "ZARO"
    assert b1.gold == 4300 and b1.gold % 100 == 0
    assert b1.field_confidences["gold"] == 0.9965
    # Opposite case: dropped-K '7.8' from fallback must stay None (no invented digits).
    assert b2.ign == "RENO"
    assert b2.gold is None


def test_t0170_save_postgame_handles_all_blank_placeholder_vod_players():
    """T-0170 rule D: 10 blank placeholder vod_players rows (no draft identity) must not discard all postgame rows."""
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m170_blank', 'm6_world')")
    for side in ("blue", "red"):
        for sl in range(5):
            conn.execute(
                "INSERT INTO vod_players (match_id, side, slot) VALUES ('m170_blank', ?, ?)",
                (side, sl),
            )
    conn.commit()

    pg = PostGameResult(
        rows=[
            PostGamePlayerRow(side, i, ign=f"{side.upper()}_{i}", kills=i, deaths=1, assists=2, gold=5000 + i * 100, confidence=0.95)
            for side in ("blue", "red")
            for i in range(5)
        ],
        blue_kills=10,
        red_kills=10,
        blue_gold=26000,
        red_gold=26000,
        winner_side="red",
        reconciled_with_hud=None,
    )
    save_postgame_to_db(conn, "m170_blank", pg)
    rows = conn.execute(
        "SELECT side, slot, kills, deaths, assists, gold FROM vod_player_postgame WHERE match_id='m170_blank' ORDER BY side, slot"
    ).fetchall()
    assert len(rows) == 10
    assert sum(sum(1 for v in r[2:6] if v is not None) for r in rows) == 40
    conn.close()


def test_t0170_save_postgame_binds_unmatched_rows_to_blank_placeholders_without_swapping_identified():
    """T-0170 rule E: 1 identified player + 4 blank placeholder slots stores all 5 rows (20/20, not 4/20)."""
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m170_part', 'm6_world')")
    # Slot 0 is identified ('VELOR'), slots 1..4 are blank placeholders from empty draft frames.
    conn.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence) VALUES ('m170_part', 'blue', 0, 'VELOR', 0.95)"
    )
    for sl in range(1, 5):
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot) VALUES ('m170_part', 'blue', ?)",
            (sl,),
        )
    conn.commit()

    pg = PostGameResult(
        rows=[
            PostGamePlayerRow("blue", 0, ign="VELOR", kills=3, deaths=2, assists=5, gold=7700, confidence=0.95),
            PostGamePlayerRow("blue", 1, ign="ZARO", kills=1, deaths=3, assists=4, gold=4300, confidence=0.95),
            PostGamePlayerRow("blue", 2, ign="RENO", kills=1, deaths=3, assists=5, gold=5200, confidence=0.95),
            PostGamePlayerRow("blue", 3, ign="SOVARIN", kills=2, deaths=4, assists=1, gold=6700, confidence=0.95),
            PostGamePlayerRow("blue", 4, ign="DARENNN", kills=1, deaths=4, assists=2, gold=4900, confidence=0.95),
        ],
        blue_kills=8,
        red_kills=None,
        blue_gold=28800,
        red_gold=None,
        winner_side="red",
        reconciled_with_hud=None,
    )
    save_postgame_to_db(conn, "m170_part", pg)
    rows = conn.execute(
        "SELECT slot, kills, deaths, assists, gold FROM vod_player_postgame WHERE match_id='m170_part' AND side='blue' ORDER BY slot"
    ).fetchall()
    assert [tuple(r) for r in rows] == [
        (0, 3, 2, 5, 7700),
        (1, 1, 3, 4, 4300),
        (2, 1, 3, 5, 5200),
        (3, 2, 4, 1, 6700),
        (4, 1, 4, 2, 4900),
    ]
    conn.close()


def test_t0170_k_gold_reread_rejects_values_outside_500_50000():
    """T-0170 range guard: a RapidOCR K-gold re-read outside 500..50000 is not a plausible post-game
    gold total and stays NULL; an in-range re-read is still stored. Removing the range check would
    invent gold 400 ('0.4K') and 60000 ('60K')."""
    from pathlib import Path
    import numpy as np
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    repo = Path(__file__).resolve().parent.parent
    prof = load_profile(repo / "profiles" / "m6_world.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _FakeVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            # Vision misreads every K-gold box (unreadable) so the RapidOCR re-read fires for each row.
            return {
                "blue_0": [
                    OCRBox("VELOR", 0.98, (260, 100, 120, 24)),
                    OCRBox("3/2/5", 0.99, (260, 55, 90, 24)),
                    OCRBox("?.?X", 0.25, (430, 55, 80, 24)),
                ],
                "blue_1": [
                    OCRBox("F1 ZARO", 0.92, (260, 100, 120, 24)),
                    OCRBox("1/3/4", 0.99, (260, 55, 90, 24)),
                    OCRBox("?.?X", 0.25, (430, 55, 80, 24)),
                ],
                "blue_2": [
                    OCRBox("/ RENO", 0.95, (260, 100, 120, 24)),
                    OCRBox("1/3/5", 0.99, (260, 55, 90, 24)),
                    OCRBox("?.?X", 0.25, (430, 55, 80, 24)),
                ],
            }

    class _FakeRapid:
        def __init__(self):
            self.calls = 0

        def read_line(self, crop):
            self.calls += 1
            return {1: ("0.4K", 0.9), 2: ("60K", 0.9), 3: ("4.3K", 0.9965)}[self.calls]

    pg = parse_postgame_frame(frame, prof, vision_engine=_FakeVision(), rapid_engine=_FakeRapid())
    b0, b1, b2 = pg.rows[0], pg.rows[1], pg.rows[2]
    assert b0.gold is None  # 400 < 500 -> not stored
    assert b1.gold is None  # 60000 > 50000 -> not stored
    assert b2.gold == 4300  # in-range re-read still recovered


def test_t0170_no_identity_side_keeps_postgame_rows_beyond_blank_placeholders():
    """T-0170 identity guard: when no vod_players row on a side has any identity, post-game rows are
    kept at their own slots even if blank placeholders cover fewer slots than the screen shows.
    Removing the guard runs the binding machinery, which drops the rows with no free placeholder."""
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m170_noid', 'm6_world')")
    # Only two blank placeholder slots exist on blue; none carries an ign/hero/hud identity.
    for sl in (0, 1):
        conn.execute("INSERT INTO vod_players (match_id, side, slot) VALUES ('m170_noid', 'blue', ?)", (sl,))
    conn.commit()

    pg = PostGameResult(
        rows=[
            PostGamePlayerRow("blue", i, ign=f"BLUE_{i}", kills=i, deaths=1, assists=2, gold=5000 + i * 100, confidence=0.95)
            for i in range(5)
        ],
        blue_kills=10,
        red_kills=None,
        blue_gold=26000,
        red_gold=None,
        winner_side="red",
        reconciled_with_hud=None,
    )
    save_postgame_to_db(conn, "m170_noid", pg)
    rows = conn.execute(
        "SELECT slot, kills, gold FROM vod_player_postgame WHERE match_id='m170_noid' AND side='blue' ORDER BY slot"
    ).fetchall()
    assert [tuple(r) for r in rows] == [(i, i, 5000 + i * 100) for i in range(5)]
    conn.close()


def test_t0170_match_postgame_ign_head_variant_strips_long_trailing_digit_token():
    """T-0170 head variant: a trailing digit token longer than the 1-3 digits _clean_card_label strips
    is removed by the head variant so the IGN still matches. Removing the head variant leaves only
    variants scoring < 0.72, so the row would stay unmatched."""
    from draftvision.ocr.postgame import _match_postgame_ign_to_known

    candidates = [(1, "MORVEN")]
    assert _match_postgame_ign_to_known("MORVEN 123456", candidates, used_slots=set()) == (1, "MORVEN")
    # Control: the bare IGN matches without any trailing token.
    assert _match_postgame_ign_to_known("MORVEN", candidates, used_slots=set()) == (1, "MORVEN")


def test_t0173_k_gold_reread_rejects_separate_non_ascii_digit():
    """T-0173 K-gold re-read guard: a RapidOCR re-read with a non-ASCII digit apart from the number
    stays NULL; without the guard the integer regex invents 12345. A clean ASCII re-read is kept."""
    from pathlib import Path
    import numpy as np
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    repo = Path(__file__).resolve().parent.parent
    prof = load_profile(repo / "profiles" / "m6_world.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _FakeVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            return {
                "blue_0": [
                    OCRBox("VELOR", 0.98, (260, 100, 120, 24)),
                    OCRBox("3/2/5", 0.99, (260, 55, 90, 24)),
                    OCRBox("?.?X", 0.25, (430, 55, 80, 24)),
                ],
                "blue_1": [
                    OCRBox("F1 ZARO", 0.92, (260, 100, 120, 24)),
                    OCRBox("1/3/4", 0.99, (260, 55, 90, 24)),
                    OCRBox("?.?X", 0.25, (430, 55, 80, 24)),
                ],
            }

    class _FakeRapid:
        def __init__(self):
            self.calls = 0

        def read_line(self, crop):
            self.calls += 1
            return {1: ("12345 ③", 0.9), 2: ("12345", 0.9)}[self.calls]

    pg = parse_postgame_frame(frame, prof, vision_engine=_FakeVision(), rapid_engine=_FakeRapid())
    b0, b1 = pg.rows[0], pg.rows[1]
    assert b0.gold is None  # separate circled digit -> unreadable, never 12345
    assert b1.gold == 12345  # clean ASCII integer re-read still recovered


def test_t0174_postgame_keeps_draft_ign_source_when_name_already_read():
    """T-0174 ign_source CASE: a name already read from the draft keeps source 'draft' when the
    results screen re-reads it. Forcing 'postgame' would mislabel the draft reading."""
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult, backfill_players_from_postgame

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m_src', 'm6_world')")
    conn.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_source, ign_confidence) "
        "VALUES ('m_src', 'blue', 0, 'Qx9', 'draft', 0.5)"
    )
    conn.commit()
    pg = PostGameResult(
        rows=[
            PostGamePlayerRow(
                "blue", 0, ign="Qx9", hero="Fanny", kills=1, deaths=2, assists=3, gold=5000,
                confidence=0.95, field_confidences={"hero": 0.9, "ign": 0.9},
            )
        ],
        blue_kills=1, red_kills=None, blue_gold=5000, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    backfill_players_from_postgame(conn, "m_src", pg)
    row = conn.execute(
        "SELECT ign, ign_source, ign_confidence FROM vod_players WHERE match_id='m_src' AND side='blue' AND slot=0"
    ).fetchone()
    assert tuple(row) == ("Qx9", "draft", 0.5)
    conn.close()


def test_t0177_postgame_portrait_matcher_fills_hero_when_text_absent_and_stays_null_on_low_score():
    """Portrait-only mirrored_cards results screens resolve hero via portrait_matcher and leave weak matches NULL (T-0177)."""
    from pathlib import Path
    import numpy as np
    from draftvision.ocr.engines import OCRBox
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    prof = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _FakeVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            return {
                "blue_0": [
                    OCRBox("VELOR", 0.98, (260, 100, 120, 24)),
                    OCRBox("3/1/5", 0.99, (260, 55, 90, 24)),
                    OCRBox("9.2K", 0.95, (430, 55, 80, 24)),
                ],
                "blue_1": [
                    OCRBox("KESTREL", 0.97, (260, 100, 120, 24)),
                    OCRBox("1/2/7", 0.98, (260, 55, 90, 24)),
                    OCRBox("7.5K", 0.95, (430, 55, 80, 24)),
                ],
            }

    class _FakeMatcher:
        def __init__(self):
            self.calls = 0

        def score_hud_portrait(self, crop, scales=(36, 46, 56, 64)):
            self.calls += 1
            if self.calls == 1:
                return {"Fanny": 0.88, "Ling": 0.62}  # clear winner >= 0.65 with margin >= 0.03
            if self.calls == 2:
                return {"Hylos": 0.61, "Tigreal": 0.59}  # below bar + ambiguous -> stays NULL
            return {}

    pg = parse_postgame_frame(frame, prof, vision_engine=_FakeVision(), portrait_matcher=_FakeMatcher())
    assert pg.rows[0].hero == "Fanny"
    assert pg.rows[0].hero_match_kind == "portrait_ncc"
    assert pg.rows[0].field_confidences["hero"] == 0.88
    assert pg.rows[1].hero is None


def test_t0249_results_portrait_requires_margin_team_pick_and_teammate_uniqueness(tmp_path):
    """T-0249: results-screen portrait matches must clear margin, belong to the team's draft picks,
    and never duplicate a hero already given to a teammate — tested with made-up synthetic portraits."""
    from pathlib import Path
    import cv2
    import numpy as np
    from draftvision.ocr.draft import HeroResolver, PortraitTemplateMatcher
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    # Build 6 distinct high-contrast made-up portraits on disk.
    heroes_dir = tmp_path / "heroes"
    heroes_dir.mkdir()
    made_up_heroes = ["Aerok", "Bramel", "Cirav", "Dornix", "Elyna", "Faelor"]

    def _draw_portrait(idx: int) -> np.ndarray:
        img = np.zeros((96, 96, 3), dtype=np.uint8)
        palettes = [
            ((220, 40, 40), (40, 230, 230)),
            ((40, 210, 50), (220, 50, 220)),
            ((40, 60, 230), (240, 220, 40)),
            ((230, 180, 30), (30, 60, 210)),
            ((210, 40, 190), (40, 220, 140)),
            ((30, 200, 210), (210, 90, 30)),
        ]
        c1, c2 = palettes[idx]
        img[:, :] = (25, 25, 25)
        if idx == 0:
            cv2.circle(img, (48, 48), 32, c1, -1)
            cv2.rectangle(img, (26, 26), (70, 44), c2, -1)
        elif idx == 1:
            cv2.rectangle(img, (16, 16), (80, 80), c1, -1)
            cv2.line(img, (16, 80), (80, 16), c2, 12)
        elif idx == 2:
            pts = np.array([[48, 12], [84, 80], [12, 80]], np.int32)
            cv2.fillPoly(img, [pts], c1)
            cv2.circle(img, (48, 56), 14, c2, -1)
        elif idx == 3:
            cv2.ellipse(img, (48, 48), (36, 18), 35, 0, 360, c1, -1)
            cv2.rectangle(img, (38, 16), (58, 80), c2, -1)
        elif idx == 4:
            for k in range(4):
                cv2.rectangle(img, (12 + k * 20, 12), (24 + k * 20, 84), c1 if k % 2 == 0 else c2, -1)
        else:
            cv2.circle(img, (34, 34), 22, c1, -1)
            cv2.circle(img, (64, 64), 22, c2, -1)
        return img

    portraits = {name: _draw_portrait(i) for i, name in enumerate(made_up_heroes)}
    for name, img in portraits.items():
        cv2.imwrite(str(heroes_dir / f"{name}.png"), img)

    resolver = HeroResolver(made_up_heroes)
    matcher = PortraitTemplateMatcher(heroes_dir, resolver)
    prof = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml")

    # Paint a synthetic 1080p results frame placing made-up portraits in blue slots 0..3.
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tx1, ty1, tx2, ty2 = prof.get("postgame", "stats_table").to_pixels(1920, 1080)
    th, tw = ty2 - ty1, tx2 - tx1
    mid = tw // 2

    def _place_blue_portrait(slot: int, p_img: np.ndarray) -> None:
        ry1 = ty1 + int(round(slot * th / 5.0))
        ry2 = ty1 + int(round((slot + 1) * th / 5.0))
        rh = ry2 - ry1
        px1, px2 = tx1, tx1 + int(mid * 0.13)
        py1, py2 = ry1 + int(rh * 0.04), ry1 + int(rh * 0.72)
        frame[py1:py2, px1:px2] = cv2.resize(p_img, (px2 - px1, py2 - py1), interpolation=cv2.INTER_AREA)

    _place_blue_portrait(0, portraits["Aerok"])   # in blue picks -> accepted
    _place_blue_portrait(1, portraits["Faelor"])  # NOT in blue picks -> must stay NULL
    _place_blue_portrait(2, portraits["Bramel"])  # same hero as teammate blue_3 -> must stay NULL
    _place_blue_portrait(3, portraits["Bramel"])  # blue_3 also has text OCR "Bramel" -> keeps Bramel

    class _FakeVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            return {
                "blue_0": [OCRBox("VELOR", 0.98, (260, 100, 120, 24)), OCRBox("3/1/5", 0.99, (260, 55, 90, 24))],
                "blue_1": [OCRBox("KESTREL", 0.98, (260, 100, 120, 24)), OCRBox("2/1/4", 0.99, (260, 55, 90, 24))],
                "blue_2": [OCRBox("SOLVIK", 0.98, (260, 100, 120, 24)), OCRBox("1/2/6", 0.99, (260, 55, 90, 24))],
                "blue_3": [
                    OCRBox("BRAMEL", 0.99, (260, 100, 120, 24)),
                    OCRBox("4/0/3", 0.99, (260, 55, 90, 24)),
                ],
                "blue_4": [OCRBox("TAROX", 0.98, (260, 100, 120, 24)), OCRBox("0/2/8", 0.99, (260, 55, 90, 24))],
            }

    blue_pool = ["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"]
    pg = parse_postgame_frame(
        frame,
        prof,
        vision_engine=_FakeVision(),
        resolver=resolver,
        portrait_matcher=matcher,
        blue_draft_pool=blue_pool,
        red_draft_pool=["Faelor"],
    )
    assert pg.rows[0].hero == "Aerok"
    assert pg.rows[1].hero is None  # Faelor not in blue picks -> NULL
    assert pg.rows[2].hero is None  # Bramel already given to teammate blue_3 -> NULL
    assert pg.rows[3].hero == "Bramel"


def test_t0249_results_portrait_rejects_low_margin_and_portrait_teammate_collision():
    """T-0249: low-margin matches (< 0.06), text-layout 0.665 hits, and portrait-vs-portrait teammate collisions stay NULL."""
    from pathlib import Path
    import numpy as np
    from draftvision.ocr.draft import HeroResolver
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    prof = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "m6_world.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resolver = HeroResolver(["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"])

    class _FakeVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            return {
                f"blue_{i}": [
                    OCRBox(f"PLR{i}", 0.98, (260, 100, 120, 24)),
                    OCRBox("1/1/1", 0.99, (260, 55, 90, 24)),
                ]
                for i in range(5)
            }

    class _FakeMatcher:
        def __init__(self):
            self.calls = 0

        def score_hud_portrait(self, crop, scales=(36, 46, 56, 64)):
            self.calls += 1
            if self.calls == 1:
                # High score but low margin (0.04 < 0.06) -> must stay NULL.
                return {"Aerok": 0.84, "Bramel": 0.80}
            if self.calls == 2:
                # Collides with slot 3 on Cirav within 0.02 -> both stay NULL.
                return {"Cirav": 0.85, "Dornix": 0.60}
            if self.calls == 3:
                return {"Cirav": 0.83, "Dornix": 0.60}
            if self.calls == 4:
                # Clear winner in pool with margin 0.20 -> accepted.
                return {"Dornix": 0.88, "Elyna": 0.68}
            return {}

    pg = parse_postgame_frame(
        frame,
        prof,
        vision_engine=_FakeVision(),
        resolver=resolver,
        portrait_matcher=_FakeMatcher(),
        blue_draft_pool=["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"],
    )
    assert pg.rows[0].hero is None  # margin 0.04 < 0.06
    assert pg.rows[1].hero is None  # ambiguous teammate collision on Cirav
    assert pg.rows[2].hero is None  # ambiguous teammate collision on Cirav
    assert pg.rows[3].hero == "Dornix"

    # Opposite case: when a broadcast prints hero names (text OCR read >=1 teammate hero),
    # a weak 0.665 portrait match on another slot is rejected -> NULL.
    class _TextVision(_FakeVision):
        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            m = super().read_crops_parallel(crops, max_workers=max_workers, upscale=upscale)
            m["blue_0"] = [OCRBox("AEROK", 0.99, (260, 100, 120, 24)), OCRBox("1/1/1", 0.99, (260, 55, 90, 24))]
            return m

    class _WeakHitMatcher:
        def score_hud_portrait(self, crop, scales=(36, 46, 56, 64)):
            return {"Bramel": 0.665}

    pg_text = parse_postgame_frame(
        frame,
        prof,
        vision_engine=_TextVision(),
        resolver=resolver,
        portrait_matcher=_WeakHitMatcher(),
        blue_draft_pool=["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"],
    )
    assert pg_text.rows[0].hero == "Aerok"
    assert pg_text.rows[1].hero is None  # 0.665 < 0.75 on text-printed results screen -> NULL


def test_t0251_reconcile_played_heroes_five_distinct_picks_and_results_wins():
    """T-0251: each side's 5 played heroes must be 5 distinct heroes from its draft picks;
    results beats HUD on disagreement, invalid/colliding heroes store NULL."""
    from draftvision.ocr.postgame import reconcile_played_heroes

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m251', 'mpl_id_s16_gf')")

    blue_picks = ["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"]
    red_picks = ["Faelor", "Gorin", "Halix", "Ivara", "Jorun"]

    # Blue: HUD shifted slot 1 onto Aerok (duplicate of slot 0!), and slot 2 onto enemy Faelor.
    # Results has the true distinct heroes for slots 0..3, and slot 4 has an invalid non-pick "Outsider".
    blue_hud = ["Aerok", "Aerok", "Faelor", "Dornix", "Elyna"]
    blue_pg = ["Aerok", "Bramel", "Cirav", "Dornix", "Outsider"]
    for i in range(5):
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, draft_hero, draft_hero_confidence, hero, hero_confidence) "
            "VALUES ('m251', 'blue', ?, ?, 0.99, ?, 0.95, ?, 0.85)",
            (i, f"BlueP{i}", blue_picks[i], blue_hud[i]),
        )
        conn.execute(
            "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, confidence) "
            "VALUES ('m251', 'blue', ?, ?, 2, 1, 3, 0.95)",
            (i, blue_pg[i]),
        )

    # Red: no results screen on slots 1..4; HUD collided slot 1 & slot 2 on Gorin; slot 3 collides with results slot 0 (Faelor).
    red_hud = ["Faelor", "Gorin", "Gorin", "Faelor", "Jorun"]
    for i in range(5):
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, draft_hero, draft_hero_confidence, hero, hero_confidence) "
            "VALUES ('m251', 'red', ?, ?, 0.99, ?, 0.95, ?, 0.85)",
            (i, f"RedP{i}", red_picks[i], red_hud[i]),
        )
    conn.execute(
        "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, confidence) "
        "VALUES ('m251', 'red', 0, 'Faelor', 5, 1, 4, 0.98)"
    )
    conn.commit()

    reconcile_played_heroes(conn, "m251")

    b_out = [
        r[0]
        for r in conn.execute(
            "SELECT hero FROM vod_players WHERE match_id='m251' AND side='blue' ORDER BY slot"
        ).fetchall()
    ]
    r_out = [
        r[0]
        for r in conn.execute(
            "SELECT hero FROM vod_players WHERE match_id='m251' AND side='red' ORDER BY slot"
        ).fetchall()
    ]
    conn.close()

    # Blue: results beat shifted HUD on slots 1-2; invalid non-pick "Outsider" on slot 4 -> NULL.
    assert b_out == ["Aerok", "Bramel", "Cirav", "Dornix", None]
    # Red: results slot 0 keeps Faelor while colliding HUD slot 3 -> NULL; HUD-vs-HUD collision on Gorin -> both NULL; Jorun kept.
    assert r_out == ["Faelor", None, None, None, "Jorun"]
    # Zero duplicates on either side!
    for side_out in (b_out, r_out):
        non_null = [h for h in side_out if h is not None]
        assert len(non_null) == len(set(non_null))


def test_t0251_backfill_uses_verified_slot_mapping_and_skips_ambiguous_rows():
    """T-0251: backfill_players_from_postgame must never write an unmatched row onto raw row.slot."""
    from draftvision.ocr.postgame import PostGamePlayerRow, PostGameResult

    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id, profile_name) VALUES ('m251_bf', 'mpl_id_s16_gf')")
    picks = ["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"]
    igns = ["Vexlor", "Kestrel", "Solvik", "Tarox", "Nolir"]
    for i in range(5):
        conn.execute(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, draft_hero, draft_hero_confidence, hero, hero_confidence) "
            "VALUES ('m251_bf', 'blue', ?, ?, 0.99, ?, 0.95, ?, 0.90)",
            (i, igns[i], picks[i], picks[i]),
        )
    conn.commit()

    # Post-game rows 0 and 1 have garbled IGNs and no unique hero match; rows 2..4 match IGNs.
    pg = PostGameResult(
        rows=[
            PostGamePlayerRow("blue", 0, ign="GARBLED_X", hero="Bramel", kills=1, deaths=1, assists=1, confidence=0.9),
            PostGamePlayerRow("blue", 1, ign="GARBLED_Y", hero="Bramel", kills=1, deaths=1, assists=1, confidence=0.9),
            PostGamePlayerRow("blue", 2, ign="Solvik", hero="Cirav", kills=2, deaths=1, assists=2, confidence=0.95),
            PostGamePlayerRow("blue", 3, ign="Tarox", hero="Dornix", kills=3, deaths=1, assists=2, confidence=0.95),
            PostGamePlayerRow("blue", 4, ign="Nolir", hero="Elyna", kills=4, deaths=1, assists=2, confidence=0.95),
        ],
        blue_kills=11, red_kills=None, blue_gold=None, red_gold=None,
        winner_side=None, reconciled_with_hud=None,
    )
    save_postgame_to_db(conn, "m251_bf", pg)
    b_out = [
        r[0]
        for r in conn.execute(
            "SELECT hero FROM vod_players WHERE match_id='m251_bf' AND side='blue' ORDER BY slot"
        ).fetchall()
    ]
    conn.close()
    # Zero duplicate Bramels across slots 0 and 1!
    non_null = [h for h in b_out if h is not None]
    assert len(non_null) == len(set(non_null))
    assert b_out[2:] == ["Cirav", "Dornix", "Elyna"]


def test_t0274_text_printed_results_card_enforces_075_portrait_floor():
    """T-0274 / T-0249 guard: on a text-printed results screen (>=1 text-read hero on that side),
    a sole non-colliding portrait candidate scoring 0.70 (between 0.65 and 0.75) with huge margin stays NULL."""
    from pathlib import Path
    import numpy as np
    from draftvision.ocr.draft import HeroResolver
    from draftvision.ocr.postgame import parse_postgame_frame
    from draftvision.profiles import load_profile

    repo = Path(__file__).resolve().parent.parent
    prof = load_profile(repo / "profiles" / "m6_world.yaml")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resolver = HeroResolver(["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"])

    class _TextCardVision:
        def read_boxes(self, crop, upscale=1.5):
            return []

        def read_crops_parallel(self, crops, max_workers=4, upscale=2.0):
            return {
                "blue_0": [OCRBox("AEROK", 0.99, (260, 100, 120, 24)), OCRBox("3/1/4", 0.99, (260, 55, 90, 24))],
                "blue_1": [OCRBox("ZARO", 0.98, (260, 100, 120, 24)), OCRBox("2/2/5", 0.99, (260, 55, 90, 24))],
            }

    class _Unique070Matcher:
        def __init__(self):
            self.calls = 0

        def score_hud_portrait(self, crop, scales=(36, 46, 56, 64)):
            self.calls += 1
            if self.calls == 1:  # blue_1 only: 0.70 (above 0.65, below 0.75) with 0.30 margin, zero collision!
                return {"Bramel": 0.70, "Cirav": 0.40}
            return {}

    pg = parse_postgame_frame(
        frame,
        prof,
        vision_engine=_TextCardVision(),
        resolver=resolver,
        portrait_matcher=_Unique070Matcher(),
        blue_draft_pool=["Aerok", "Bramel", "Cirav", "Dornix", "Elyna"],
    )
    assert pg.rows[0].hero == "Aerok"
    assert pg.rows[1].hero is None

