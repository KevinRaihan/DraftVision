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
        OCRBox("AeronnShikii", 0.95, (20, 20, 90, 20)),
        OCRBox("Zhuxin", 0.96, (125, 20, 60, 20)),
        OCRBox("2/2/6", 0.99, (220, 20, 50, 20)),
        OCRBox("10.2K", 0.97, (300, 20, 50, 20)),
        OCRBox("72%", 0.95, (380, 20, 40, 20)),
        OCRBox("7.4", 0.94, (430, 20, 30, 20)),

        # Slot 1: IGN "Fred" must NOT resolve to Fredrinn; dropped-K gold "13.1" in gold band must NOT become mvp_score!
        OCRBox("Fred", 0.95, (20, 120, 60, 20)),
        OCRBox("0/3/10", 0.99, (220, 120, 50, 20)),
        OCRBox("13.1", 0.90, (300, 120, 50, 20)),  # dropped K in gold band -> gold None AND mvp_score None!

        # Slot 2: IGN "Nathan" must stay IGN; missed gold must NOT shift hero_damage (45,200 at x=430) into gold!
        OCRBox("Nathan", 0.95, (20, 220, 70, 20)),
        OCRBox("3/1/7", 0.99, (220, 220, 50, 20)),
        OCRBox("45,200", 0.93, (420, 220, 60, 20)),

        OCRBox("Faviannn", 0.95, (20, 320, 80, 20)),
        OCRBox("6/3/2", 0.99, (220, 320, 50, 20)),
        OCRBox("11.0K", 0.97, (300, 320, 50, 20)),

        OCRBox("Aran", 0.95, (20, 420, 60, 20)),
        OCRBox("2/4/7", 0.99, (220, 420, 50, 20)),
        OCRBox("8.4K", 0.97, (300, 420, 50, 20)),

        # Red side (right half: x in 500..1000)
        OCRBox("VICTORY", 0.99, (700, 2, 80, 14)),
        OCRBox("Kelra", 0.98, (530, 20, 60, 20)),
        OCRBox("5/2/7", 0.99, (640, 20, 50, 20)),
        OCRBox("13.1K", 0.97, (740, 20, 50, 20)),
        OCRBox("MVP", 0.99, (845, 20, 35, 20)),
        OCRBox("10.8", 0.98, (885, 20, 35, 20)),
        OCRBox("85%", 0.96, (930, 20, 40, 20)),

        OCRBox("Brusko", 0.95, (530, 120, 60, 20)),
        OCRBox("3/6/8", 0.99, (640, 120, 50, 20)),
        OCRBox("8.5K", 0.97, (740, 120, 50, 20)),

        OCRBox("SuperFrince", 0.95, (530, 220, 90, 20)),
        OCRBox("1/3/9", 0.99, (640, 220, 50, 20)),
        OCRBox("9.0K", 0.97, (740, 220, 50, 20)),

        OCRBox("K1NGKONG", 0.95, (530, 320, 90, 20)),
        OCRBox("3/1/6", 0.99, (640, 320, 50, 20)),
        OCRBox("11.2K", 0.97, (740, 320, 50, 20)),

        OCRBox("Kirk", 0.95, (530, 420, 60, 20)),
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
    assert pg.rows[5].ign == "Kelra" and pg.rows[5].is_mvp == 1 and pg.rows[5].mvp_score == 10.8

    # Reconcile matching & mismatched HUD
    rec_ok = reconcile_postgame_with_hud(pg, hud_blue_kills=13, hud_red_kills=13, hud_red_gold=50500)
    assert rec_ok.reconciled_with_hud == 1
    assert reconcile_postgame_with_hud(pg, hud_blue_kills=5, hud_red_kills=13).reconciled_with_hud == 0
    assert reconcile_postgame_with_hud(pg, hud_blue_kills=None, hud_red_kills=None).reconciled_with_hud is None

    # Persist to SQLite
    conn = open_db(":memory:")
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('m6_g5')")
    save_postgame_to_db(conn, "m6_g5", rec_ok)
    assert conn.execute("SELECT COUNT(*) FROM vod_player_postgame WHERE match_id='m6_g5'").fetchone()[0] == 10
    assert conn.execute("SELECT reconciled_with_hud FROM vod_player_postgame WHERE side='red' AND slot=0").fetchone()[0] == 1
    conn.close()
