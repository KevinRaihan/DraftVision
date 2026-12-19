"""Unit tests for per-field accuracy scoring (T-0177) using made-up labels and DBs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from draftvision.accuracy import evaluate_accuracy_dir
from draftvision.schema import open_db


def _sample_label(match_id: str = "cup_g1", *, include_results: bool = True, include_draft: bool = True) -> dict:
    players = [
        {"side": "blue", "slot": 0, "ign": "Kestrel", "printed_names": ["Kestrel", "KESTREL"], "played_hero": "Terizla"},
        {"side": "blue", "slot": 1, "ign": "Vex7", "printed_names": ["Vex7", "VEX7"], "played_hero": "Fanny"},
        {"side": "blue", "slot": 2, "ign": "Morrow", "printed_names": ["Morrow", "MORROW"], "played_hero": "Valentina"},
        {"side": "blue", "slot": 3, "ign": "Talin", "printed_names": ["Talin", "TALIN"], "played_hero": "Harith"},
        {"side": "blue", "slot": 4, "ign": "Bram", "printed_names": ["Bram", "BRAM"], "played_hero": "Hylos"},
        {"side": "red", "slot": 0, "ign": "Orin", "printed_names": ["Orin", "ORIN"], "played_hero": "Phoveus"},
        {"side": "red", "slot": 1, "ign": "Rye0", "printed_names": ["Rye0", "RYE0"], "played_hero": "Suyou"},
        {"side": "red", "slot": 2, "ign": "Sable", "printed_names": ["Sable", "SABLE"], "played_hero": "Aurora"},
        {"side": "red", "slot": 3, "ign": "Niko", "printed_names": ["Niko", "NIKO"], "played_hero": "Bruno"},
        {"side": "red", "slot": 4, "ign": "Dune", "printed_names": ["Dune", "DUNE"], "played_hero": "Tigreal"},
    ]
    results = [
        {"side": "blue", "slot": 0, "ign": "Kestrel", "hero": "Terizla", "kills": 2, "deaths": 1, "assists": 9, "gold": 11240},
        {"side": "blue", "slot": 1, "ign": "Vex7", "hero": "Fanny", "kills": 7, "deaths": 2, "assists": 4, "gold": 13910},
        {"side": "blue", "slot": 2, "ign": "Morrow", "hero": "Valentina", "kills": 2, "deaths": 1, "assists": 10, "gold": 10850},
        {"side": "blue", "slot": 3, "ign": "Talin", "hero": "Harith", "kills": 3, "deaths": 1, "assists": 6, "gold": 13120},
        {"side": "blue", "slot": 4, "ign": "Bram", "hero": "Hylos", "kills": 0, "deaths": 2, "assists": 11, "gold": 8420},
        {"side": "red", "slot": 0, "ign": "Orin", "hero": "Phoveus", "kills": 1, "deaths": 3, "assists": 3, "gold": 9110},
        {"side": "red", "slot": 1, "ign": "Rye0", "hero": "Suyou", "kills": 3, "deaths": 3, "assists": 2, "gold": 10940},
        {"side": "red", "slot": 2, "ign": "Sable", "hero": "Aurora", "kills": 1, "deaths": 2, "assists": 4, "gold": 9320},
        {"side": "red", "slot": 3, "ign": "Niko", "hero": "Bruno", "kills": 2, "deaths": 3, "assists": 2, "gold": 10450},
        {"side": "red", "slot": 4, "ign": "Dune", "hero": "Tigreal", "kills": 0, "deaths": 3, "assists": 5, "gold": 7180},
    ]
    return {
        "match_id": match_id,
        "video": f"outputs/full_matches/{match_id}.mp4",
        "profile": "m6_world",
        "play_window": [200.0, 1200.0],
        "teams": {"blue": "ALP", "red": "BET"},
        "winner": "blue",
        "final_counts": {
            "blue": {"kills": 14, "turrets": 8, "lords": 2, "turtles": 2},
            "red": {"kills": 7, "turrets": 2, "lords": 0, "turtles": 1},
        },
        "draft": (
            {
                "blue_picks": ["Terizla", "Fanny", "Valentina", "Harith", "Hylos"],
                "red_picks": ["Phoveus", "Suyou", "Aurora", "Bruno", "Tigreal"],
                "blue_bans": ["Ling", "Zhuxin", "Hilda", "Yve", "Moskov"],
                "red_bans": ["Joy", "Chip", "Chou", "Arlott", "Wanwan"],
            }
            if include_draft
            else None
        ),
        "players": players,
        "results_screen": results if include_results else None,
    }


def _populate_perfect_db(db_path: Path, label: dict) -> None:
    conn = open_db(db_path)
    mid = label["match_id"]
    with conn:
        conn.execute(
            """
            INSERT INTO vod_matches (
                match_id, profile_name, blue_team, red_team,
                blue_team_confidence, red_team_confidence, winner_side
            ) VALUES (?, ?, ?, ?, 0.95, 0.94, ?)
            """,
            (mid, label["profile"], label["teams"]["blue"], label["teams"]["red"], label["winner"]),
        )
        fc = label["final_counts"]
        conn.execute(
            """
            INSERT INTO vod_hud_frames (
                match_id, frame_idx, vod_time_s, scene, is_valid,
                game_clock_s, clock_confidence,
                blue_kills, red_kills, kills_confidence,
                blue_gold, red_gold, gold_confidence,
                blue_turrets, red_turrets, turrets_confidence,
                blue_turtles, red_turtles, turtles_confidence,
                blue_lords, red_lords, lords_confidence
            ) VALUES (?, 1000, 1180.0, 'IN_GAME', 1, 980.0, 0.95, ?, ?, 0.95, 50000, 42000, 0.95, ?, ?, 0.95, ?, ?, 0.95, ?, ?, 0.95)
            """,
            (
                mid,
                fc["blue"]["kills"],
                fc["red"]["kills"],
                fc["blue"]["turrets"],
                fc["red"]["turrets"],
                fc["blue"]["turtles"],
                fc["red"]["turtles"],
                fc["blue"]["lords"],
                fc["red"]["lords"],
            ),
        )
        for p in label["players"]:
            conn.execute(
                """
                INSERT INTO vod_players (
                    match_id, side, slot, ign, ign_source, ign_confidence,
                    draft_hero, draft_hero_confidence, hero, hero_confidence
                ) VALUES (?, ?, ?, ?, 'postgame', 0.95, ?, 0.95, ?, 0.95)
                """,
                (mid, p["side"], p["slot"], p["ign"], p["played_hero"], p["played_hero"]),
            )
        if label["results_screen"]:
            for r in label["results_screen"]:
                conn.execute(
                    """
                    INSERT INTO vod_player_postgame (
                        match_id, side, slot, hero, kills, deaths, assists, gold, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.95)
                    """,
                    (mid, r["side"], r["slot"], r["hero"], r["kills"], r["deaths"], r["assists"], r["gold"]),
                )
        if label["draft"]:
            for side in ("blue", "red"):
                for idx, h in enumerate(label["draft"][f"{side}_picks"]):
                    conn.execute(
                        """
                        INSERT INTO vod_events (
                            match_id, event_type, vod_time_s, side, actor_slot, actor_hero, confidence, dedup_key
                        ) VALUES (?, 'DRAFT_PICK', 50.0, ?, ?, ?, 0.95, ?)
                        """,
                        (mid, side, idx, h, f"draft_pick:{side}:{idx}"),
                    )
                for idx, h in enumerate(label["draft"][f"{side}_bans"]):
                    conn.execute(
                        """
                        INSERT INTO vod_events (
                            match_id, event_type, vod_time_s, side, actor_slot, actor_hero, confidence, dedup_key
                        ) VALUES (?, 'DRAFT_BAN', 50.0, ?, ?, ?, 0.95, ?)
                        """,
                        (mid, side, idx, h, f"draft_ban:{side}:{idx}"),
                    )
    conn.close()


def test_t0177_perfect_match_scores_100_percent_and_zero_invented(tmp_path):
    labels_dir = tmp_path / "labels"
    dbs_dir = tmp_path / "dbs"
    labels_dir.mkdir()
    dbs_dir.mkdir()

    lbl = _sample_label("cup_g1")
    (labels_dir / "cup_g1.json").write_text(json.dumps(lbl), encoding="utf-8")
    _populate_perfect_db(dbs_dir / "cup_g1.db", lbl)

    summary = evaluate_accuracy_dir(labels_dir, dbs_dir)
    assert summary.games_evaluated == 1
    assert summary.missing_dbs == []
    assert summary.total_invented == 0
    assert summary.wrong_player_rows == 0
    assert summary.kills_within_1_right == 2
    assert summary.kills_within_1_total == 2
    assert summary.fields["teams"].right == 2 and summary.fields["teams"].wrong == 0
    assert summary.fields["winner"].right == 1 and summary.fields["winner"].wrong == 0
    assert summary.fields["final_counts_all"].right == 8 and summary.fields["final_counts_all"].wrong == 0
    assert summary.fields["results_fields_all"].right == 50 and summary.fields["results_fields_all"].wrong == 0
    assert summary.fields["played_hero"].right == 10
    assert summary.fields["draft_picks"].right == 10
    assert summary.fields["draft_bans"].right == 10
    assert summary.fields["player_names"].right == 10


def test_t0177_counts_wrong_null_invented_outside_window_and_wrong_player(tmp_path):
    labels_dir = tmp_path / "labels"
    dbs_dir = tmp_path / "dbs"
    labels_dir.mkdir()
    dbs_dir.mkdir()

    lbl = _sample_label("cup_g2")
    (labels_dir / "cup_g2.json").write_text(json.dumps(lbl), encoding="utf-8")
    db = dbs_dir / "cup_g2.db"
    _populate_perfect_db(db, lbl)

    conn = open_db(db)
    with conn:
        # 1. Wrong red team, NULL winner
        conn.execute("UPDATE vod_matches SET red_team = 'ZZZ', winner_side = NULL WHERE match_id = 'cup_g2'")
        # 2. Blue kills off by 1 (13 vs 14 -> wrong, still within 1); red kills off by 3 (10 vs 7 -> not within 1);
        #    blue lords NULL
        conn.execute(
            "UPDATE vod_hud_frames SET blue_kills = 13, red_kills = 10, blue_lords = NULL WHERE match_id = 'cup_g2'"
        )
        # 3. Player names: slot 0 exact alt-printed uppercase (wrong, NOT invented),
        #    slot 1 hallucinated unprinted name (wrong AND invented), slot 2 NULL.
        conn.execute("UPDATE vod_players SET ign = 'KESTREL' WHERE match_id = 'cup_g2' AND side = 'blue' AND slot = 0")
        conn.execute("UPDATE vod_players SET ign = 'Ghost99' WHERE match_id = 'cup_g2' AND side = 'blue' AND slot = 1")
        conn.execute("UPDATE vod_players SET ign = NULL, ign_confidence = NULL WHERE match_id = 'cup_g2' AND side = 'blue' AND slot = 2")
        # 4. Wrong-player attribution: swap red slot 0's postgame stats to match red slot 1's exact stats.
        conn.execute(
            """
            UPDATE vod_player_postgame
            SET kills = 3, deaths = 3, assists = 2, gold = 10940
            WHERE match_id = 'cup_g2' AND side = 'red' AND slot = 0
            """
        )
        # 5. NULL gold on blue slot 4.
        conn.execute(
            "UPDATE vod_player_postgame SET gold = NULL WHERE match_id = 'cup_g2' AND side = 'blue' AND slot = 4"
        )
        # 6. Draft ban: 1 wrong + 1 extra invented ban on blue side.
        conn.execute(
            "UPDATE vod_events SET actor_hero = 'Layla' WHERE match_id = 'cup_g2' AND dedup_key = 'draft_ban:blue:0'"
        )
        conn.execute(
            """
            INSERT INTO vod_events (match_id, event_type, vod_time_s, side, actor_slot, actor_hero, confidence, dedup_key)
            VALUES ('cup_g2', 'DRAFT_BAN', 55.0, 'blue', 4, 'Miya', 0.90, 'draft_ban:blue:extra')
            """
        )
        # 7. Invented rows outside play_window [200, 1200]:
        #    1 valid HUD frame at t=10s, 1 KILL at t=1300s, 1 spell at t=50s, 1 item at t=1250s.
        conn.execute(
            """
            INSERT INTO vod_hud_frames (match_id, frame_idx, vod_time_s, scene, is_valid, game_clock_s, clock_confidence)
            VALUES ('cup_g2', 10, 10.0, 'IN_GAME', 1, 5.0, 0.90)
            """
        )
        conn.execute(
            """
            INSERT INTO vod_events (match_id, event_type, vod_time_s, side, confidence, dedup_key)
            VALUES ('cup_g2', 'KILL', 1300.0, 'blue', 0.90, 'kill:out_of_window')
            """
        )
        conn.execute(
            """
            INSERT INTO vod_spell_events (match_id, side, slot, spell_name, event_type, vod_time_s, confidence, dedup_key)
            VALUES ('cup_g2', 'blue', 0, 'Flicker', 'SPELL_USED', 50.0, 0.90, 'spell:out_of_window')
            """
        )
        conn.execute(
            """
            INSERT INTO vod_item_purchases (match_id, side, slot, equip_id, item_name, action, source, vod_time_s, confidence, dedup_key)
            VALUES ('cup_g2', 'blue', 0, 101, 'Blade of Despair', 'bought', 'toast', 1250.0, 0.90, 'item:out_of_window')
            """
        )
    conn.close()

    summary = evaluate_accuracy_dir(labels_dir, dbs_dir)
    assert summary.fields["teams"].right == 1 and summary.fields["teams"].wrong == 1
    assert summary.fields["winner"].null == 1
    assert summary.fields["final_kills"].wrong == 2
    assert summary.kills_within_1_right == 1 and summary.kills_within_1_total == 2
    assert summary.fields["final_lords"].null == 1 and summary.fields["final_lords"].right == 1
    assert summary.fields["player_names"].right == 7
    assert summary.fields["player_names"].wrong == 2
    assert summary.fields["player_names"].null == 1
    assert summary.fields["player_names"].invented == 1  # Ghost99 only (KESTREL is in printed_names)
    assert summary.wrong_player_rows == 1
    assert summary.fields["results_gold"].null == 1
    assert summary.fields["draft_bans"].right == 9
    assert summary.fields["draft_bans"].wrong == 1
    assert summary.fields["draft_bans"].invented == 1
    assert summary.fields["outside_play_window"].invented == 4
    assert summary.total_invented == 6  # 1 unprinted name + 1 extra ban + 4 outside window


def test_t0177_no_results_screen_flags_stored_postgame_as_invented(tmp_path):
    labels_dir = tmp_path / "labels"
    dbs_dir = tmp_path / "dbs"
    labels_dir.mkdir()
    dbs_dir.mkdir()

    lbl = _sample_label("cup_no_pg", include_results=False, include_draft=False)
    (labels_dir / "cup_no_pg.json").write_text(json.dumps(lbl), encoding="utf-8")
    _populate_perfect_db(dbs_dir / "cup_no_pg.db", lbl)

    # Clean case: 0 postgame rows, 0 draft events -> 0 invented.
    clean = evaluate_accuracy_dir(labels_dir, dbs_dir)
    assert clean.total_invented == 0

    # Inject a fabricated postgame row and draft pick -> counted as invented.
    conn = open_db(dbs_dir / "cup_no_pg.db")
    with conn:
        conn.execute(
            """
            INSERT INTO vod_player_postgame (match_id, side, slot, hero, kills, deaths, assists, gold, confidence)
            VALUES ('cup_no_pg', 'blue', 0, 'Terizla', 1, 0, 2, 5000, 0.90)
            """
        )
        conn.execute(
            """
            INSERT INTO vod_events (match_id, event_type, vod_time_s, side, actor_slot, actor_hero, confidence, dedup_key)
            VALUES ('cup_no_pg', 'DRAFT_PICK', 10.0, 'blue', 0, 'Terizla', 0.90, 'draft_pick:blue:0')
            """
        )
    conn.close()

    dirty = evaluate_accuracy_dir(labels_dir, dbs_dir)
    assert dirty.fields["results_fields_all"].invented == 1
    assert dirty.fields["draft_picks"].invented == 1
    assert dirty.total_invented == 2


def test_t0177_cli_accuracy_subcommand_prints_table_and_reports_missing_db(tmp_path):
    labels_dir = tmp_path / "labels"
    dbs_dir = tmp_path / "dbs"
    labels_dir.mkdir()
    dbs_dir.mkdir()

    lbl = _sample_label("cup_cli")
    (labels_dir / "cup_cli.json").write_text(json.dumps(lbl), encoding="utf-8")
    _populate_perfect_db(dbs_dir / "cup_cli.db", lbl)

    proc = subprocess.run(
        [sys.executable, "-m", "draftvision.cli", "accuracy", "--labels", str(labels_dir), "--db", str(dbs_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DraftVision Accuracy (1 games evaluated, 0 missing DBs)" in proc.stdout
    assert "player_names" in proc.stdout
    assert "total_invented=0" in proc.stdout

    # Missing DB returns exit code 1 and names the missing game.
    lbl_missing = _sample_label("cup_missing")
    (labels_dir / "cup_missing.json").write_text(json.dumps(lbl_missing), encoding="utf-8")
    proc2 = subprocess.run(
        [sys.executable, "-m", "draftvision.cli", "accuracy", "--labels", str(labels_dir), "--db", str(dbs_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 1
    assert "missing_dbs: cup_missing" in proc2.stdout


def test_t0177_aligns_players_when_draft_order_differs_from_results_screen_order(tmp_path):
    """When vod_players/vod_player_postgame use draft pick order while labels use lane order, alignment still scores 100%."""
    labels_dir = tmp_path / "labels"
    dbs_dir = tmp_path / "dbs"
    labels_dir.mkdir()
    dbs_dir.mkdir()

    lbl = _sample_label("cup_reordered")
    (labels_dir / "cup_reordered.json").write_text(json.dumps(lbl), encoding="utf-8")

    # Populate DB with blue & red slots reversed (slot -> 4 - slot) in BOTH vod_players and vod_player_postgame.
    db_path = dbs_dir / "cup_reordered.db"
    _populate_perfect_db(db_path, lbl)
    conn = open_db(db_path)
    with conn:
        players = conn.execute("SELECT * FROM vod_players WHERE match_id = 'cup_reordered'").fetchall()
        pgs = conn.execute("SELECT * FROM vod_player_postgame WHERE match_id = 'cup_reordered'").fetchall()
        conn.execute("DELETE FROM vod_players WHERE match_id = 'cup_reordered'")
        conn.execute("DELETE FROM vod_player_postgame WHERE match_id = 'cup_reordered'")
        for p in players:
            conn.execute(
                """
                INSERT INTO vod_players (
                    match_id, side, slot, ign, ign_source, ign_confidence,
                    draft_hero, draft_hero_confidence, hero, hero_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (p[0], p[1], 4 - p[2], p[4], p[5], p[13], p[6], p[7], p[8], p[12]),
            )
        for r in pgs:
            conn.execute(
                """
                INSERT INTO vod_player_postgame (
                    match_id, side, slot, hero, kills, deaths, assists, gold, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (r[0], r[1], 4 - r[2], r[3], r[4], r[5], r[6], r[7], r[17]),
            )
    conn.close()

    summary = evaluate_accuracy_dir(labels_dir, dbs_dir)
    assert summary.fields["results_fields_all"].right == 50
    assert summary.fields["played_hero"].right == 10
    assert summary.fields["player_names"].right == 10
    assert summary.wrong_player_rows == 0
    assert summary.total_invented == 0


def test_t0300_accuracy_scores_postgame_screens_items_damage_level_and_mvp(tmp_path):
    """T-0300: accuracy.py scores pg_screens, pg_items, pg_item_empty, pg_damage, pg_team_stats, pg_level, pg_mvp, pg_mvp_stats."""
    labels_dir = tmp_path / "labels"
    dbs_dir = tmp_path / "dbs"
    labels_dir.mkdir()
    dbs_dir.mkdir()

    lbl = {
        "match_id": "cup_pg_v10",
        "profile": "mpl_id_s16",
        "screens": {"scoreboard": "shown", "damage": "not_shown", "mvp": "shown"},
        "postgame_team_stats": {
            "blue": {"towers": 8, "turtles": 2, "lords": 1, "orange_buffs": 9, "purple_buffs": 10},
            "red": {"towers": 3, "turtles": 1, "lords": 0, "orange_buffs": 6, "purple_buffs": 5},
        },
        "postgame_players": [
            {
                "side": "blue",
                "slot": 0,
                "hero": "Terizla",
                "level": 15,
                "hero_damage": 51200,
                "damage_taken": 120400,
                "is_mvp": 1,
                "gpm": 680,
                "teamfight_participation": 74,
                "items": [
                    {"slot": 0, "state": "item", "name": "Tough Boots", "base_name": "Tough Boots"},
                    {"slot": 1, "state": "item", "name": "War Axe"},
                    {"slot": 2, "state": "empty"},
                ],
            },
            {
                "side": "red",
                "slot": 0,
                "hero": "Yu Zhong",
                "level": 14,
                "hero_damage": 41000,
                "damage_taken": 98000,
                "is_mvp": 0,
                "items": [
                    {"slot": 0, "state": "item", "name": "Dominance Ice"},
                    {"slot": 1, "state": "empty"},
                ],
            },
        ],
    }
    (labels_dir / "cup_pg_v10.json").write_text(json.dumps(lbl), encoding="utf-8")

    db_path = dbs_dir / "cup_pg_v10.db"
    conn = open_db(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO vod_matches (
                match_id, profile_name,
                pg_scoreboard_state, pg_damage_state, pg_mvp_state,
                pg_blue_towers, pg_blue_turtles, pg_blue_lords, pg_blue_orange_buffs, pg_blue_purple_buffs,
                pg_red_towers, pg_red_turtles, pg_red_lords, pg_red_orange_buffs, pg_red_purple_buffs
            ) VALUES (
                'cup_pg_v10', 'mpl_id_s16',
                'read', 'not_shown', 'read',
                8, 2, 1, 9, NULL,
                4, 1, 0, 6, 5
            )
            """
        )
        items_b0 = json.dumps(
            [
                {"slot": 0, "state": "item", "name": "Tough Boots", "base_name": "Tough Boots"},
                {"slot": 1, "state": "unread"},
                {"slot": 2, "state": "empty"},
            ]
        )
        items_r0 = json.dumps(
            [
                {"slot": 0, "state": "item", "name": "Antique Cuirass"},  # wrong item
                {"slot": 1, "state": "item", "name": "Oracle"},  # item where empty expected
            ]
        )
        conn.execute(
            """
            INSERT INTO vod_player_postgame (
                match_id, side, slot, hero, kills, deaths, assists, gold,
                gpm, hero_damage, damage_taken, teamfight_participation, is_mvp,
                final_items_json, confidence, level
            ) VALUES
                ('cup_pg_v10', 'blue', 0, 'Terizla', 4, 1, 7, 10200, 680.0, 51200, 120400, 74, 1, ?, 0.95, 15),
                ('cup_pg_v10', 'red', 0, 'Yu Zhong', 2, 4, 3, 7900, NULL, 41000, 99999, NULL, 0, ?, 0.95, 13)
            """,
            (items_b0, items_r0),
        )
    conn.close()

    summary = evaluate_accuracy_dir(labels_dir, dbs_dir)
    assert summary.fields["pg_screens"].right == 3 and summary.fields["pg_screens"].wrong == 0
    assert summary.fields["pg_team_stats"].right == 8
    assert summary.fields["pg_team_stats"].wrong == 1  # red towers 4 vs 3
    assert summary.fields["pg_team_stats"].null == 1  # blue purple_buffs NULL
    assert summary.fields["pg_level"].right == 1 and summary.fields["pg_level"].wrong == 1
    assert summary.fields["pg_damage"].right == 3 and summary.fields["pg_damage"].wrong == 1
    assert summary.fields["pg_mvp"].right == 2 and summary.fields["pg_mvp"].wrong == 0
    assert summary.fields["pg_mvp_stats"].right == 2 and summary.fields["pg_mvp_stats"].wrong == 0
    assert summary.fields["pg_items"].right == 1 and summary.fields["pg_items"].null == 1 and summary.fields["pg_items"].wrong == 1
    assert summary.fields["pg_item_empty"].right == 1 and summary.fields["pg_item_empty"].wrong == 1
