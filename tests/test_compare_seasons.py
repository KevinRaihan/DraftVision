"""Tests for scripts/compare_seasons.py (T-0305)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from draftvision.schema import open_db


def _load_compare_seasons() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "compare_seasons.py"
    spec = importlib.util.spec_from_file_location("compare_seasons", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_match(
    db_path: Path,
    *,
    winner: str = "blue",
    kills_p0: int = 5,
    hero_damage_p0: int | None = None,
    extra_post_end_hud: bool = False,
) -> None:
    conn = open_db(db_path)
    conn.execute(
        "INSERT INTO vod_matches (match_id, blue_team, red_team, winner_side, source_url, git_commit) "
        "VALUES ('m_cmp', 'SLW', 'LFX', ?, ?, ?)",
        (winner, str(db_path), "abc1234" if hero_damage_p0 is None else "def5678"),
    )
    conn.execute(
        "INSERT INTO vod_players (match_id, side, slot, ign, ign_confidence, hero, hero_confidence) "
        "VALUES ('m_cmp', 'blue', 0, 'Zelmar', 0.95, 'Starblade', 0.95)"
    )
    conn.execute(
        "INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, hero_damage, confidence) "
        "VALUES ('m_cmp', 'blue', 0, 'Starblade', ?, 1, 7, ?, 0.95)",
        (kills_p0, hero_damage_p0),
    )
    conn.execute(
        "INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid, game_clock_s, clock_confidence) "
        "VALUES ('m_cmp', 100, 1000.0, 'IN_GAME', 1, 900.0, 0.95)"
    )
    if extra_post_end_hud:
        conn.execute(
            "INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid, game_clock_s, clock_confidence) "
            "VALUES ('m_cmp', 120, 1200.0, 'IN_GAME', 1, 450.0, 0.90)"
        )
    conn.commit()
    conn.close()


def test_compare_seasons_identical_existing_with_postgame_and_replay_guard(tmp_path: Path) -> None:
    """Identical existing fields pass even when v6 adds new postgame fields and drops post-end replay HUD frames."""
    mod = _load_compare_seasons()
    dir_a = tmp_path / "season_v5"
    dir_b = tmp_path / "season_v6"
    (dir_a / "dbs").mkdir(parents=True)
    (dir_b / "dbs").mkdir(parents=True)

    _seed_match(dir_a / "dbs" / "m_cmp.db", winner="blue", kills_p0=5, hero_damage_p0=None, extra_post_end_hud=True)
    _seed_match(dir_b / "dbs" / "m_cmp.db", winner="blue", kills_p0=5, hero_damage_p0=64200, extra_post_end_hud=False)

    report = mod.compare_seasons(dir_a, dir_b)
    assert report["shared_matches"] == 1
    assert report["identical_existing_matches"] == 1
    assert report["field_diff_count"] == 0
    assert report["row_diff_count"] == 0
    assert report["replay_guard_drop_matches"] == 1
    assert report["replay_guard_drops"]["m_cmp"]["vod_hud_frames"]["count"] == 1
    assert mod.main(["--strict", str(dir_a), str(dir_b)]) == 0


def test_compare_seasons_catches_existing_field_and_inplay_row_diffs(tmp_path: Path) -> None:
    """Any change to an existing field or in-play HUD row is flagged and causes --strict to exit 1."""
    mod = _load_compare_seasons()
    dir_a = tmp_path / "season_a"
    dir_b = tmp_path / "season_b"
    (dir_a / "dbs").mkdir(parents=True)
    (dir_b / "dbs").mkdir(parents=True)

    _seed_match(dir_a / "dbs" / "m_cmp.db", winner="blue", kills_p0=5)
    _seed_match(dir_b / "dbs" / "m_cmp.db", winner="red", kills_p0=6)

    report = mod.compare_seasons(dir_a, dir_b)
    assert report["identical_existing_matches"] == 0
    assert report["field_diff_count"] == 2
    cols = {(d["table"], d["column"]) for d in report["field_diffs"]}
    assert cols == {("vod_matches", "winner_side"), ("vod_player_postgame", "kills")}
    assert mod.main(["--strict", str(dir_a), str(dir_b)]) == 1
