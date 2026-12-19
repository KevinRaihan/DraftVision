"""T-0174: the line-up screen stores only printed names (or NULL), never beats draft/HUD reads,
and every stored confidence comes from a reading."""
import sqlite3
import subprocess
import sys

import numpy as np

from draftvision.ocr.draft import (
    DraftResult,
    DraftSlot,
    HeroResolver,
    parse_lineup_frame,
    save_draft_to_db,
    save_lineup_to_db,
)
from draftvision.ocr.engines import OCRBox
from draftvision.profiles import ROI, LayoutProfile
from draftvision.schema import open_db

CAPS = ["TALEN", "MORVEN", "BRAMVEX", "K1NGRUN", "ORIN", "DORIN", "KAELEN", "SOLVIK", "WEXIN", "VEXLOR"]


def _profile() -> LayoutProfile:
    return LayoutProfile(
        name="t",
        description="",
        reference_resolution=(400, 200),
        groups={
            "lineup": {
                "blue_team_name": ROI(0.22, 0.06, 0.12, 0.03),
                "red_team_name": ROI(0.66, 0.06, 0.12, 0.03),
                "blue_cards": ROI(0.05, 0.20, 0.45, 0.65),
                "red_cards": ROI(0.55, 0.20, 0.45, 0.65),
            }
        },
    )


class _StubVision:
    def __init__(self, mapping):
        self.mapping = mapping

    def read_crops_parallel(self, crops, *, max_workers=4, upscale=1.0):
        return {k: list(self.mapping.get(k, ())) for k in crops}


def _caps_mapping():
    m = {}
    for i, name in enumerate(CAPS):
        side = "blue" if i < 5 else "red"
        m[f"{side}_ign_{i % 5}"] = [OCRBox(name, 1.0, (8.0, 2.0, 20.0, 8.0))]
    m["blue_team_name"] = [OCRBox("VEXA", 1.0, (2.0, 2.0, 30.0, 8.0))]
    m["red_team_name"] = [OCRBox("SOLA", 1.0, (2.0, 2.0, 30.0, 8.0))]
    return m


def _parse(mapping):
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    return parse_lineup_frame(
        frame,
        _profile(),
        HeroResolver(["Alpha"]),
        vision_engine=_StubVision(mapping),
    )


def _slot(side, i, ign=None, ign_conf=None, hero=None, hero_conf=None):
    return DraftSlot(side=side, slot=i, ign=ign, hero=hero, ign_confidence=ign_conf, hero_confidence=hero_conf)


def _result(blue, red, blue_team=None, red_team=None):
    return DraftResult(
        blue_team=blue_team,
        red_team=red_team,
        blue_picks=blue,
        red_picks=red,
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=None,
        fp_full=None,
    )


def test_lineup_non_ascii_script_name_is_unreadable():
    m = _caps_mapping()
    m["blue_ign_0"] = [OCRBox("ХРБУ", 0.3, (8.0, 2.0, 20.0, 8.0))]
    m["blue_team_name"] = [OCRBox("BRỌ", 0.9, (2.0, 2.0, 30.0, 8.0))]
    lu = _parse(m)
    assert lu.blue_picks[0].ign is None
    assert lu.blue_picks[0].ign_confidence is None
    assert lu.blue_team is None


def test_lineup_name_box_clipped_by_card_edge_is_a_bleed_not_a_name():
    m = _caps_mapping()
    m["blue_ign_0"] = [
        OCRBox("-ZORV", 0.9, (0.0, 2.0, 20.0, 8.0)),
        OCRBox("ZORV", 0.9, (8.0, 2.0, 20.0, 8.0)),
    ]
    lu = _parse(m)
    assert lu.blue_picks[0].ign == "ZORV"
    m["blue_ign_1"] = [OCRBox("ZORV-", 0.9, (16.0, 2.0, 20.0, 8.0))]
    lu = _parse(m)
    assert lu.blue_picks[1].ign is None


def test_lineup_title_case_fabrication_among_capitals_is_unreadable():
    m = _caps_mapping()
    m["blue_ign_0"] = [
        OCRBox("Zelmar", 0.5, (8.0, 2.0, 20.0, 8.0)),
        OCRBox("QX9", 1.0, (8.0, 2.0, 20.0, 8.0)),
    ]
    lu = _parse(m)
    assert lu.blue_picks[0].ign == "QX9"
    assert lu.blue_picks[0].ign_confidence == 1.0


def test_lineup_uniform_title_case_print_is_kept():
    m = {k: [OCRBox(b.text.title(), b.confidence, b.bbox) for b in v] for k, v in _caps_mapping().items()}
    lu = _parse(m)
    assert [s.ign for s in lu.blue_picks] == [n.title() for n in CAPS[:5]]


def test_lineup_confidence_comes_from_the_reading():
    m = _caps_mapping()
    m["blue_ign_0"] = [OCRBox("TALEN", 0.5, (8.0, 2.0, 20.0, 8.0))]
    lu = _parse(m)
    assert lu.blue_picks[0].ign_confidence == 0.5


def _db_with_players(tmp_path, ign, ign_conf):
    conn = open_db(tmp_path / "m.db")
    save_draft_to_db(
        conn,
        "m",
        _result([_slot("blue", 0, ign, ign_conf)], [_slot("red", i) for i in range(5)]),
        vod_time_s=10.0,
    )
    return conn


def test_lineup_hero_without_confidence_is_not_stored_with_a_fabricated_one(tmp_path):
    conn = _db_with_players(tmp_path, "Qx9", 0.9)
    save_lineup_to_db(
        conn,
        "m",
        _result(
            [_slot("blue", 0, "Qx9", 1.0, "Fanny", None)],
            [_slot("red", i) for i in range(5)],
        ),
        vod_time_s=20.0,
    )
    row = conn.execute("SELECT hero, hero_confidence FROM vod_players WHERE side='blue' AND slot=0").fetchone()
    assert tuple(row) == (None, None)
    conn.close()


def test_draft_read_beats_an_earlier_lineup_name_regardless_of_confidence(tmp_path):
    conn = open_db(tmp_path / "m.db")
    save_lineup_to_db(
        conn,
        "m",
        _result(
            [_slot("blue", 0, "Zelmar", 1.0, "Fanny", 0.9)],
            [_slot("red", i) for i in range(5)],
        ),
        vod_time_s=20.0,
    )
    save_draft_to_db(
        conn,
        "m",
        _result([_slot("blue", 0, "Qx9", 0.5)], [_slot("red", i) for i in range(5)]),
        vod_time_s=10.0,
    )
    row = conn.execute(
        "SELECT ign, ign_confidence, ign_source FROM vod_players WHERE side='blue' AND slot=0"
    ).fetchone()
    assert tuple(row) == ("Qx9", 0.5, "draft")
    conn.close()


def test_lineup_save_never_overwrites_a_name_already_read(tmp_path):
    conn = _db_with_players(tmp_path, "Qx9", 0.5)
    save_lineup_to_db(
        conn,
        "m",
        _result(
            [_slot("blue", 0, "Zelmar", 1.0, "Fanny", 0.9)],
            [_slot("red", i) for i in range(5)],
        ),
        vod_time_s=20.0,
    )
    row = conn.execute(
        "SELECT ign, ign_confidence, ign_source FROM vod_players WHERE side='blue' AND slot=0"
    ).fetchone()
    assert tuple(row) == ("Qx9", 0.5, "draft")
    conn.close()


def test_lineup_only_window_stores_names_with_lineup_source(tmp_path):
    conn = open_db(tmp_path / "m.db")
    save_lineup_to_db(
        conn,
        "m",
        _result(
            [_slot("blue", 0, "TALEN", 1.0, "Natan", 0.9)],
            [_slot("red", i) for i in range(5)],
        ),
        vod_time_s=20.0,
    )
    row = conn.execute(
        "SELECT ign, ign_source, hero, hero_confidence FROM vod_players WHERE side='blue' AND slot=0"
    ).fetchone()
    assert tuple(row) == ("TALEN", "lineup", "Natan", 0.9)
    conn.close()


def test_v8_database_gains_ign_source_and_keeps_rows(tmp_path):
    db = tmp_path / "v8.db"
    conn = open_db(db)
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('m')")
    conn.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence) VALUES ('m', 'blue', 0, 'Qx9', 0.9)"
    )
    conn.commit()
    conn.execute("ALTER TABLE vod_players DROP COLUMN ign_source")
    conn.execute("PRAGMA user_version = 8")
    conn.commit()
    conn.close()
    from draftvision.schema import SCHEMA_USER_VERSION
    reopened = open_db(db)
    assert reopened.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
    row = reopened.execute("SELECT ign, ign_source FROM vod_players WHERE match_id='m'").fetchone()
    assert tuple(row) == ("Qx9", None)
    reopened.close()


def test_kill_during_ign_source_migration_rolls_back_and_reopens_clean(tmp_path):
    db = tmp_path / "kill.db"
    conn = open_db(db)
    conn.execute("INSERT INTO vod_matches (match_id) VALUES ('m')")
    conn.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence) VALUES ('m', 'blue', 0, 'Qx9', 0.9)"
    )
    conn.commit()
    conn.execute("ALTER TABLE vod_players DROP COLUMN ign_source")
    conn.execute("PRAGMA user_version = 8")
    conn.commit()
    conn.close()
    killer = (
        "import os, sqlite3, draftvision.schema as S\n"
        "real = sqlite3.connect\n"
        "def con(*a, **k):\n"
        "    c = real(*a, **k)\n"
        "    c.set_trace_callback(lambda q: os._exit(9) if q.startswith('ALTER TABLE vod_players ADD COLUMN ign_source') else None)\n"
        "    return c\n"
        "S.sqlite3.connect = con\n"
        f"S.open_db({str(db)!r})\n"
    )
    proc = subprocess.run([sys.executable, "-c", killer])
    assert proc.returncode == 9
    raw = sqlite3.connect(str(db))
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 8
    assert raw.execute("SELECT COUNT(*) FROM vod_players").fetchone()[0] == 1
    raw.close()
    from draftvision.schema import SCHEMA_USER_VERSION
    reopened = open_db(db)
    assert reopened.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_USER_VERSION
    assert reopened.execute("SELECT ign FROM vod_players").fetchone()[0] == "Qx9"
    reopened.close()


def test_lineup_parser_drops_hero_without_confidence():
    """T-0174: parse_lineup_frame itself drops a matched hero whose confidence is None, so the
    draft-merge path never picks up a hero with no reading confidence (not just save_lineup_to_db)."""

    class _StubMatcher:
        def __init__(self):
            self.calls = 0

        def match_team_splashes(self, crops, candidate_heroes=None, scales=(46, 58, 70, 82)):
            self.calls += 1
            if self.calls == 1:  # blue side: a portrait matched with no confidence
                return [("Fanny", None)] + [(None, None)] * 4
            return [(None, None)] * 5

    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    lu = parse_lineup_frame(
        frame,
        _profile(),
        HeroResolver(["Fanny"]),
        matcher=_StubMatcher(),
        vision_engine=_StubVision(_caps_mapping()),
    )
    assert lu.blue_picks[0].hero is None
    assert lu.blue_picks[0].hero_confidence is None
