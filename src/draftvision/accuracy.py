"""Per-field accuracy measurement against eye-labelled full-match JSON manifests (T-0177)."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from draftvision.ocr.draft import normalise_hero_key

FIELD_ORDER: Tuple[str, ...] = (
    "teams",
    "winner",
    "final_kills",
    "final_turrets",
    "final_lords",
    "final_turtles",
    "final_counts_all",
    "results_hero",
    "results_kills",
    "results_deaths",
    "results_assists",
    "results_gold",
    "results_fields_all",
    "played_hero",
    "draft_picks",
    "draft_bans",
    "player_names",
    "outside_play_window",
    "pg_screens",
    "pg_items",
    "pg_item_empty",
    "pg_damage",
    "pg_team_stats",
    "pg_level",
    "pg_mvp",
    "pg_mvp_stats",
)


@dataclass
class FieldCounts:
    right: int = 0
    wrong: int = 0
    null: int = 0
    invented: int = 0

    def add(self, other: "FieldCounts") -> None:
        self.right += other.right
        self.wrong += other.wrong
        self.null += other.null
        self.invented += other.invented

    @property
    def total(self) -> int:
        return self.right + self.wrong + self.null

    @property
    def accuracy(self) -> Optional[float]:
        return (self.right / self.total) if self.total > 0 else None


@dataclass
class GameAccuracyReport:
    match_id: str
    label_path: str
    db_path: Optional[str]
    missing_db: bool = False
    profile_expected: Optional[str] = None
    profile_stored: Optional[str] = None
    fields: Dict[str, FieldCounts] = field(
        default_factory=lambda: {name: FieldCounts() for name in FIELD_ORDER}
    )
    kills_within_1_right: int = 0
    kills_within_1_total: int = 0
    wrong_player_rows: int = 0
    issues: List[str] = field(default_factory=list)


@dataclass
class AccuracySummary:
    games_evaluated: int
    missing_dbs: List[str]
    fields: Dict[str, FieldCounts]
    kills_within_1_right: int
    kills_within_1_total: int
    wrong_player_rows: int
    total_invented: int
    games: List[GameAccuracyReport]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "games_evaluated": self.games_evaluated,
            "missing_dbs": list(self.missing_dbs),
            "fields": {k: asdict(v) for k, v in self.fields.items()},
            "kills_within_1_right": self.kills_within_1_right,
            "kills_within_1_total": self.kills_within_1_total,
            "wrong_player_rows": self.wrong_player_rows,
            "total_invented": self.total_invented,
            "games": [
                {
                    "match_id": g.match_id,
                    "label_path": g.label_path,
                    "db_path": g.db_path,
                    "missing_db": g.missing_db,
                    "profile_expected": g.profile_expected,
                    "profile_stored": g.profile_stored,
                    "fields": {k: asdict(v) for k, v in g.fields.items()},
                    "kills_within_1_right": g.kills_within_1_right,
                    "kills_within_1_total": g.kills_within_1_total,
                    "wrong_player_rows": g.wrong_player_rows,
                    "issues": list(g.issues),
                }
                for g in self.games
            ],
        }


def _norm_tag(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = "".join(ch for ch in str(value).strip().upper() if ch.isalnum())
    return cleaned or None


def _resolve_db_for_label(
    db_root: Path, match_id: str, label_stem: str
) -> Tuple[Optional[Path], Optional[str]]:
    """Locate SQLite DB and stored match_id for a label file."""
    if db_root.is_file():
        conn = sqlite3.connect(f"file:{db_root.resolve()}?mode=ro", uri=True)
        try:
            for cand_id in (match_id, label_stem):
                row = conn.execute(
                    "SELECT match_id FROM vod_matches WHERE match_id = ?", (cand_id,)
                ).fetchone()
                if row is not None:
                    return (db_root, str(row[0]))
            rows = conn.execute("SELECT match_id FROM vod_matches").fetchall()
            if len(rows) == 1:
                return (db_root, str(rows[0][0]))
        finally:
            conn.close()
        return (None, None)

    candidates = [
        db_root / f"{match_id}.db",
        db_root / f"{label_stem}.db",
        db_root / "dbs" / f"{match_id}.db",
        db_root / "dbs" / f"{label_stem}.db",
    ]
    for path in candidates:
        if path.is_file():
            conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
            try:
                for cand_id in (match_id, label_stem):
                    row = conn.execute(
                        "SELECT match_id FROM vod_matches WHERE match_id = ?", (cand_id,)
                    ).fetchone()
                    if row is not None:
                        return (path, str(row[0]))
                rows = conn.execute("SELECT match_id FROM vod_matches").fetchall()
                if len(rows) == 1:
                    return (path, str(rows[0][0]))
            finally:
                conn.close()
            return (path, None)
    return (None, None)


def _extract_expected_players(label: Dict[str, Any]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Build per-(side, slot) ground truth combining `players` and `results_screen`."""
    expected: Dict[Tuple[str, int], Dict[str, Any]] = {}
    results = label.get("results_screen")
    if isinstance(results, list):
        for entry in results:
            key = (str(entry["side"]).lower(), int(entry["slot"]))
            ign = entry.get("ign")
            printed = list(entry.get("printed_names") or [])
            if ign and ign not in printed:
                printed.append(ign)
            expected[key] = {
                "ign": ign,
                "printed_names": printed,
                "played_hero": entry.get("hero"),
            }

    players = label.get("players")
    if isinstance(players, list):
        for entry in players:
            key = (str(entry["side"]).lower(), int(entry["slot"]))
            cur = expected.setdefault(
                key, {"ign": None, "printed_names": [], "played_hero": None}
            )
            if entry.get("ign") is not None:
                cur["ign"] = entry["ign"]
                if entry["ign"] not in cur["printed_names"]:
                    cur["printed_names"].append(entry["ign"])
            for p in entry.get("printed_names") or []:
                if p and p not in cur["printed_names"]:
                    cur["printed_names"].append(p)
            if entry.get("played_hero") is not None:
                cur["played_hero"] = entry["played_hero"]
            elif entry.get("hero") is not None and cur["played_hero"] is None:
                cur["played_hero"] = entry["hero"]
    return expected


def _score_multiset(
    truth_items: Sequence[str],
    stored_items: Sequence[str],
    fc: FieldCounts,
    *,
    label_prefix: str,
    issues: List[str],
) -> None:
    truth_norm = Counter(normalise_hero_key(h) for h in truth_items if h)
    stored_norm = Counter(normalise_hero_key(h) for h in stored_items if h)
    right = sum((truth_norm & stored_norm).values())
    extra = stored_norm - truth_norm
    missing = truth_norm - stored_norm
    n_truth = sum(truth_norm.values())
    n_stored = sum(stored_norm.values())
    extra_count = sum(extra.values())
    if n_stored > n_truth:
        invented = n_stored - n_truth
        wrong = max(0, extra_count - invented)
    else:
        invented = 0
        wrong = extra_count
    null_count = max(0, n_truth - right - wrong)
    fc.right += right
    fc.wrong += wrong
    fc.null += null_count
    fc.invented += invented
    if wrong or invented or null_count:
        issues.append(
            f"{label_prefix}: right={right}/{n_truth} wrong={wrong} null={null_count} invented={invented} "
            f"(missing={sorted(missing.elements())}, extra={sorted(extra.elements())})"
        )


def _fold_ign_for_align(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = "".join(ch for ch in str(value).lower() if ch.isalnum())
    return cleaned.translate(str.maketrans("1i0", "llo")) or None


def _align_side_players(
    truth_players: List[Tuple[int, Dict[str, Any]]],
    stored_players: Dict[int, sqlite3.Row],
    stored_pg: Dict[int, sqlite3.Row],
) -> Dict[int, Optional[int]]:
    """Map each truth player index `t_idx` on one side to its corresponding stored `vod_players.slot`.

    Broadcast drafts (pick order) and results screens (lane order) often use different
    0..4 orderings. DraftVision aligns `vod_player_postgame.slot` to `vod_players.slot`.
    Match stored slots to truth players by: (1) exact/folded printed IGN, (2) played hero
    (when IGN is unreadable/garbled), (3) same slot number, (4) remaining unmatched slot.
    """
    all_stored_slots = sorted(set(stored_players.keys()) | set(stored_pg.keys()))
    mapping: Dict[int, Optional[int]] = {}
    used_stored: set[int] = set()

    # Pass 1: exact or case-insensitive IGN match against any printed name
    for t_idx, exp in truth_players:
        names_lower = {
            str(n).strip().lower()
            for n in [exp.get("ign"), *(exp.get("printed_names") or ())]
            if n
        }
        if not names_lower:
            continue
        for s_slot in all_stored_slots:
            if s_slot in used_stored:
                continue
            p_row = stored_players.get(s_slot)
            s_ign = str(p_row["ign"]).strip().lower() if (p_row is not None and p_row["ign"]) else None
            if s_ign and s_ign in names_lower:
                mapping[t_idx] = s_slot
                used_stored.add(s_slot)
                break

    # Pass 2: lookalike-folded IGN match (so e.g. 'VexI' aligns to 'Vex1' and scores wrong, not misaligned)
    for t_idx, exp in truth_players:
        if t_idx in mapping:
            continue
        names_folded = {
            _fold_ign_for_align(n)
            for n in [exp.get("ign"), *(exp.get("printed_names") or ())]
            if _fold_ign_for_align(n)
        }
        if not names_folded:
            continue
        for s_slot in all_stored_slots:
            if s_slot in used_stored:
                continue
            p_row = stored_players.get(s_slot)
            s_fold = _fold_ign_for_align(p_row["ign"]) if p_row is not None else None
            if s_fold and s_fold in names_folded:
                mapping[t_idx] = s_slot
                used_stored.add(s_slot)
                break

    # Pass 3: unique hero match (from vod_players.hero or vod_player_postgame.hero)
    for t_idx, exp in truth_players:
        if t_idx in mapping:
            continue
        exp_hero = exp.get("played_hero") or exp.get("hero")
        if not exp_hero:
            continue
        t_hkey = normalise_hero_key(str(exp_hero))
        for s_slot in all_stored_slots:
            if s_slot in used_stored:
                continue
            p_row = stored_players.get(s_slot)
            pg_row = stored_pg.get(s_slot)
            s_hero = (
                p_row["hero"]
                if (p_row is not None and p_row["hero"])
                else (pg_row["hero"] if (pg_row is not None and pg_row["hero"]) else None)
            )
            if s_hero and normalise_hero_key(str(s_hero)) == t_hkey:
                mapping[t_idx] = s_slot
                used_stored.add(s_slot)
                break

    # Pass 4: exact same slot index if still unused, then remaining slots in order
    for t_idx, _ in truth_players:
        if t_idx in mapping:
            continue
        if t_idx in all_stored_slots and t_idx not in used_stored:
            mapping[t_idx] = t_idx
            used_stored.add(t_idx)
    remaining_stored = [s for s in all_stored_slots if s not in used_stored]
    for t_idx, _ in truth_players:
        if t_idx in mapping:
            continue
        if remaining_stored:
            s_slot = remaining_stored.pop(0)
            mapping[t_idx] = s_slot
            used_stored.add(s_slot)
        else:
            mapping[t_idx] = None

    return mapping


def evaluate_game_accuracy(
    label: Dict[str, Any],
    conn: sqlite3.Connection,
    stored_match_id: str,
    *,
    label_path: str = "",
    db_path: Optional[str] = None,
    window_tolerance_s: float = 2.0,
) -> GameAccuracyReport:
    """Evaluate one labelled full game against a DraftVision SQLite connection."""
    conn.row_factory = sqlite3.Row
    match_id = str(label.get("match_id") or stored_match_id)
    rep = GameAccuracyReport(
        match_id=match_id,
        label_path=label_path,
        db_path=db_path,
        profile_expected=label.get("profile"),
    )

    m_row = conn.execute(
        "SELECT * FROM vod_matches WHERE match_id = ?",
        (stored_match_id,),
    ).fetchone()
    if m_row is None:
        rep.missing_db = True
        rep.issues.append(f"No vod_matches row for match_id={stored_match_id!r}")
        return rep

    rep.profile_stored = m_row["profile_name"]
    if rep.profile_expected and rep.profile_stored and rep.profile_expected != rep.profile_stored:
        rep.issues.append(
            f"profile mismatch: expected={rep.profile_expected} stored={rep.profile_stored}"
        )

    # 1. Teams
    teams = label.get("teams") or {}
    for side, col in (("blue", "blue_team"), ("red", "red_team")):
        truth_team = teams.get(side)
        if truth_team is None:
            continue
        stored_team = m_row[col]
        if stored_team is None:
            rep.fields["teams"].null += 1
            rep.issues.append(f"teams.{side}: NULL (expected {truth_team})")
        elif _norm_tag(stored_team) == _norm_tag(truth_team):
            rep.fields["teams"].right += 1
        else:
            rep.fields["teams"].wrong += 1
            rep.issues.append(f"teams.{side}: stored={stored_team!r} expected={truth_team!r}")

    # 2. Winner
    truth_winner = label.get("winner")
    if truth_winner is not None:
        stored_winner = m_row["winner_side"]
        if stored_winner is None:
            rep.fields["winner"].null += 1
            rep.issues.append(f"winner: NULL (expected {truth_winner})")
        elif str(stored_winner).lower() == str(truth_winner).lower():
            rep.fields["winner"].right += 1
        else:
            rep.fields["winner"].wrong += 1
            rep.issues.append(f"winner: stored={stored_winner!r} expected={truth_winner!r}")

    # 3. Final counts per side (kills, turrets, lords, turtles)
    final_counts = label.get("final_counts") or {}
    hud_rows = conn.execute(
        """
        SELECT blue_kills, red_kills, blue_turrets, red_turrets,
               blue_lords, red_lords, blue_turtles, red_turtles
        FROM vod_hud_frames
        WHERE match_id = ? AND is_valid = 1
        ORDER BY frame_idx DESC
        """,
        (stored_match_id,),
    ).fetchall()

    def _last_non_null(col_name: str) -> Optional[int]:
        for r in hud_rows:
            val = r[col_name]
            if val is not None:
                return int(val)
        return None

    for counter_name, field_key in (
        ("kills", "final_kills"),
        ("turrets", "final_turrets"),
        ("lords", "final_lords"),
        ("turtles", "final_turtles"),
    ):
        for side in ("blue", "red"):
            side_truth = final_counts.get(side) or {}
            truth_val = side_truth.get(counter_name)
            if truth_val is None:
                continue
            truth_int = int(truth_val)
            stored_val = _last_non_null(f"{side}_{counter_name}")
            if counter_name == "kills":
                rep.kills_within_1_total += 1
            if stored_val is None:
                rep.fields[field_key].null += 1
                rep.fields["final_counts_all"].null += 1
                rep.issues.append(f"final.{side}.{counter_name}: NULL (expected {truth_int})")
            elif stored_val == truth_int:
                rep.fields[field_key].right += 1
                rep.fields["final_counts_all"].right += 1
                if counter_name == "kills":
                    rep.kills_within_1_right += 1
            else:
                rep.fields[field_key].wrong += 1
                rep.fields["final_counts_all"].wrong += 1
                if counter_name == "kills" and abs(stored_val - truth_int) <= 1:
                    rep.kills_within_1_right += 1
                rep.issues.append(
                    f"final.{side}.{counter_name}: stored={stored_val} expected={truth_int}"
                )

    # Load vod_players and vod_player_postgame
    stored_players: Dict[Tuple[str, int], sqlite3.Row] = {
        (str(r["side"]).lower(), int(r["slot"])): r
        for r in conn.execute(
            "SELECT side, slot, ign, draft_hero, hero FROM vod_players WHERE match_id = ?",
            (stored_match_id,),
        ).fetchall()
    }
    stored_pg: Dict[Tuple[str, int], sqlite3.Row] = {
        (str(r["side"]).lower(), int(r["slot"])): r
        for r in conn.execute(
            "SELECT side, slot, hero, kills, deaths, assists, gold FROM vod_player_postgame WHERE match_id = ?",
            (stored_match_id,),
        ).fetchall()
    }

    # Align truth players to stored canonical slots per side (handles pick-order vs lane-order differences).
    expected_players = _extract_expected_players(label)
    results_truth = label.get("results_screen")
    truth_pg_by_key: Dict[Tuple[str, int], Dict[str, Any]] = (
        {(str(r["side"]).lower(), int(r["slot"])): r for r in results_truth}
        if isinstance(results_truth, list)
        else {}
    )
    truth_to_stored_slot: Dict[Tuple[str, int], Optional[int]] = {}
    used_stored_keys: set[Tuple[str, int]] = set()
    for side in ("blue", "red"):
        side_truth_keys = sorted(
            {sl for (s, sl) in expected_players if s == side}
            | {sl for (s, sl) in truth_pg_by_key if s == side}
        )
        side_truth_list: List[Tuple[int, Dict[str, Any]]] = []
        for sl in side_truth_keys:
            merged_info: Dict[str, Any] = dict(expected_players.get((side, sl), {}))
            if (side, sl) in truth_pg_by_key:
                r = truth_pg_by_key[(side, sl)]
                merged_info.setdefault("ign", r.get("ign"))
                merged_info.setdefault("played_hero", r.get("hero"))
            side_truth_list.append((sl, merged_info))
        side_sp = {sl: row for (s, sl), row in stored_players.items() if s == side}
        side_pg = {sl: row for (s, sl), row in stored_pg.items() if s == side}
        aligned = _align_side_players(side_truth_list, side_sp, side_pg)
        for t_sl, s_sl in aligned.items():
            truth_to_stored_slot[(side, t_sl)] = s_sl
            if s_sl is not None:
                used_stored_keys.add((side, s_sl))

    # 4. Results screen (postgame)
    if "results_screen" in label and results_truth is None:
        if stored_pg:
            rep.fields["results_fields_all"].invented += len(stored_pg)
            rep.issues.append(
                f"results_screen is null in label but {len(stored_pg)} vod_player_postgame rows were stored"
            )
    elif isinstance(results_truth, list):
        # Any stored postgame row on an unaligned slot is invented.
        for key in stored_pg:
            if key not in used_stored_keys:
                rep.fields["results_fields_all"].invented += 1
                rep.issues.append(f"postgame.{key[0]}[{key[1]}]: unexpected row stored")

        for key, t_row in sorted(truth_pg_by_key.items()):
            side, t_slot = key
            s_slot = truth_to_stored_slot.get(key)
            pg_row = stored_pg.get((side, s_slot)) if s_slot is not None else None

            # Wrong-player attribution: stored postgame stats on this player's canonical slot
            # match a DIFFERENT truth player on the same side while mismatching this player.
            if pg_row is not None:
                stored_stats = (pg_row["kills"], pg_row["deaths"], pg_row["assists"], pg_row["gold"])
                self_stats = (t_row.get("kills"), t_row.get("deaths"), t_row.get("assists"), t_row.get("gold"))
                if all(v is not None for v in stored_stats) and stored_stats != self_stats:
                    for (os_, oslot), o_truth in truth_pg_by_key.items():
                        if os_ == side and oslot != t_slot:
                            o_stats = (
                                o_truth.get("kills"),
                                o_truth.get("deaths"),
                                o_truth.get("assists"),
                                o_truth.get("gold"),
                            )
                            if stored_stats == o_stats:
                                rep.wrong_player_rows += 1
                                rep.issues.append(
                                    f"postgame.{side}[{t_slot}]: stats on slot {s_slot} belong to player slot {oslot}"
                                )
                                break

            for col_name, field_key, is_hero in (
                ("hero", "results_hero", True),
                ("kills", "results_kills", False),
                ("deaths", "results_deaths", False),
                ("assists", "results_assists", False),
                ("gold", "results_gold", False),
            ):
                t_val = t_row.get(col_name)
                if t_val is None:
                    continue
                s_val = pg_row[col_name] if pg_row is not None else None
                if s_val is None:
                    rep.fields[field_key].null += 1
                    rep.fields["results_fields_all"].null += 1
                    rep.issues.append(f"postgame.{side}[{t_slot}].{col_name}: NULL (expected {t_val})")
                else:
                    matched = (
                        normalise_hero_key(str(s_val)) == normalise_hero_key(str(t_val))
                        if is_hero
                        else int(s_val) == int(t_val)
                    )
                    if matched:
                        rep.fields[field_key].right += 1
                        rep.fields["results_fields_all"].right += 1
                    else:
                        rep.fields[field_key].wrong += 1
                        rep.fields["results_fields_all"].wrong += 1
                        rep.issues.append(
                            f"postgame.{side}[{t_slot}].{col_name}: stored={s_val!r} expected={t_val!r}"
                        )

    # 5. Played hero per player & player names
    for key, exp in sorted(expected_players.items()):
        side, t_slot = key
        s_slot = truth_to_stored_slot.get(key)
        p_row = stored_players.get((side, s_slot)) if s_slot is not None else None
        # Played hero
        exp_hero = exp.get("played_hero")
        if exp_hero is not None:
            s_hero = p_row["hero"] if p_row is not None else None
            if s_hero is None:
                rep.fields["played_hero"].null += 1
                rep.issues.append(f"played_hero.{side}[{t_slot}]: NULL (expected {exp_hero})")
            elif normalise_hero_key(str(s_hero)) == normalise_hero_key(str(exp_hero)):
                rep.fields["played_hero"].right += 1
            else:
                rep.fields["played_hero"].wrong += 1
                rep.issues.append(
                    f"played_hero.{side}[{t_slot}]: stored={s_hero!r} expected={exp_hero!r}"
                )

        # Player name (exact printed case + digits; invented if no screen prints it)
        exp_ign = exp.get("ign")
        printed_names = set(exp.get("printed_names") or [])
        if exp_ign is not None:
            printed_names.add(str(exp_ign))
            s_ign = p_row["ign"] if p_row is not None else None
            if s_ign is None:
                rep.fields["player_names"].null += 1
                rep.issues.append(f"player_name.{side}[{t_slot}]: NULL (expected {exp_ign!r})")
            elif str(s_ign) == str(exp_ign):
                rep.fields["player_names"].right += 1
            elif str(s_ign) in printed_names:
                rep.fields["player_names"].wrong += 1
                rep.issues.append(
                    f"player_name.{side}[{t_slot}]: stored={s_ign!r} (printed alt, expected {exp_ign!r})"
                )
            else:
                rep.fields["player_names"].wrong += 1
                rep.fields["player_names"].invented += 1
                rep.issues.append(
                    f"player_name.{side}[{t_slot}]: INVENTED/UNPRINTED stored={s_ign!r} (printed={sorted(printed_names)})"
                )

    # Any stored player name on an unaligned slot counts as invented (only when players are labelled).
    if expected_players:
        for key, p_row in stored_players.items():
            if key not in used_stored_keys and p_row["ign"] is not None:
                rep.fields["player_names"].invented += 1
                rep.issues.append(f"player_name.{key[0]}[{key[1]}]: unexpected stored ign={p_row['ign']!r}")

    # 6. Draft picks and bans
    draft_truth = label.get("draft")
    draft_events = conn.execute(
        "SELECT event_type, side, actor_hero FROM vod_events WHERE match_id = ? AND event_type IN ('DRAFT_PICK', 'DRAFT_BAN')",
        (stored_match_id,),
    ).fetchall()
    if "draft" in label and draft_truth is None:
        n_inv_picks = sum(1 for r in draft_events if r["event_type"] == "DRAFT_PICK")
        n_inv_bans = sum(1 for r in draft_events if r["event_type"] == "DRAFT_BAN")
        if n_inv_picks:
            rep.fields["draft_picks"].invented += n_inv_picks
            rep.issues.append(f"draft is null in label but {n_inv_picks} DRAFT_PICK events stored")
        if n_inv_bans:
            rep.fields["draft_bans"].invented += n_inv_bans
            rep.issues.append(f"draft is null in label but {n_inv_bans} DRAFT_BAN events stored")
    elif isinstance(draft_truth, dict):
        for side in ("blue", "red"):
            t_picks = draft_truth.get(f"{side}_picks")
            if isinstance(t_picks, list):
                s_picks = [
                    str(r["actor_hero"])
                    for r in draft_events
                    if r["event_type"] == "DRAFT_PICK"
                    and str(r["side"]).lower() == side
                    and r["actor_hero"]
                ]
                if not s_picks:
                    s_picks = [
                        str(p["draft_hero"])
                        for (ps, _), p in sorted(stored_players.items())
                        if ps == side and p["draft_hero"]
                    ]
                _score_multiset(
                    t_picks,
                    s_picks,
                    rep.fields["draft_picks"],
                    label_prefix=f"draft_picks.{side}",
                    issues=rep.issues,
                )

            t_bans = draft_truth.get(f"{side}_bans")
            if isinstance(t_bans, list):
                s_bans = [
                    str(r["actor_hero"])
                    for r in draft_events
                    if r["event_type"] == "DRAFT_BAN"
                    and str(r["side"]).lower() == side
                    and r["actor_hero"]
                ]
                _score_multiset(
                    t_bans,
                    s_bans,
                    rep.fields["draft_bans"],
                    label_prefix=f"draft_bans.{side}",
                    issues=rep.issues,
                )

    # 7. Invented rows outside play_window
    play_window = label.get("play_window")
    if isinstance(play_window, (list, tuple)) and len(play_window) == 2:
        lo = float(play_window[0]) - window_tolerance_s
        hi = float(play_window[1]) + window_tolerance_s

        bad_hud = conn.execute(
            """
            SELECT COUNT(*) FROM vod_hud_frames
            WHERE match_id = ? AND is_valid = 1 AND (vod_time_s < ? OR vod_time_s > ?)
            """,
            (stored_match_id, lo, hi),
        ).fetchone()[0]
        bad_ev = conn.execute(
            """
            SELECT COUNT(*) FROM vod_events
            WHERE match_id = ?
              AND event_type NOT IN ('DRAFT_PICK', 'DRAFT_BAN')
              AND (vod_time_s < ? OR vod_time_s > ?)
            """,
            (stored_match_id, lo, hi),
        ).fetchone()[0]
        bad_sp = conn.execute(
            """
            SELECT COUNT(*) FROM vod_spell_events
            WHERE match_id = ? AND (vod_time_s < ? OR vod_time_s > ?)
            """,
            (stored_match_id, lo, hi),
        ).fetchone()[0]
        bad_it = conn.execute(
            """
            SELECT COUNT(*) FROM vod_item_purchases
            WHERE match_id = ? AND (vod_time_s < ? OR vod_time_s > ?)
            """,
            (stored_match_id, lo, hi),
        ).fetchone()[0]
        total_out = int(bad_hud) + int(bad_ev) + int(bad_sp) + int(bad_it)
        if total_out > 0:
            rep.fields["outside_play_window"].invented += total_out
            rep.issues.append(
                f"outside_play_window [{play_window[0]:.1f}, {play_window[1]:.1f}]: "
                f"hud={bad_hud} events={bad_ev} spells={bad_sp} items={bad_it}"
            )

    # 8. Postgame sprint fields (T-0300..T-0303): screens, final items, damage, team stats, level, MVP
    match_cols = {r[1] for r in conn.execute("PRAGMA table_info(vod_matches)")}
    pg_cols = {r[1] for r in conn.execute("PRAGMA table_info(vod_player_postgame)")}

    screens_truth = label.get("screens")
    if isinstance(screens_truth, dict) and m_row is not None:
        fc_sc = rep.fields["pg_screens"]
        for scr_key, col in (
            ("scoreboard", "pg_scoreboard_state"),
            ("damage", "pg_damage_state"),
            ("mvp", "pg_mvp_state"),
        ):
            if scr_key not in screens_truth:
                continue
            exp_s = str(screens_truth[scr_key]).lower()
            got_s = m_row[col] if col in match_cols else None
            if exp_s == "shown":
                if got_s in ("read", "shown_unread"):
                    fc_sc.right += 1
                elif got_s is None:
                    fc_sc.null += 1
                else:
                    fc_sc.wrong += 1
                    rep.issues.append(f"pg_screens.{scr_key}: expected shown, got {got_s!r}")
            elif exp_s == "not_shown":
                if got_s == "not_shown":
                    fc_sc.right += 1
                elif got_s is None:
                    fc_sc.null += 1
                else:
                    fc_sc.invented += 1
                    rep.issues.append(f"pg_screens.{scr_key}: expected not_shown, got {got_s!r}")
            elif exp_s == "unknown":
                if got_s is None:
                    fc_sc.right += 1
                elif got_s == "not_shown":
                    fc_sc.wrong += 1
                    rep.issues.append(f"pg_screens.{scr_key}: expected unknown(NULL), got 'not_shown'")
                else:
                    fc_sc.invented += 1
                    rep.issues.append(f"pg_screens.{scr_key}: expected unknown(NULL), got {got_s!r}")

    team_stats_truth = label.get("postgame_team_stats")
    if isinstance(team_stats_truth, dict) and m_row is not None:
        fc_ts = rep.fields["pg_team_stats"]
        for side in ("blue", "red"):
            side_t = team_stats_truth.get(side)
            if not isinstance(side_t, dict):
                continue
            for stat_k in ("towers", "turtles", "lords", "orange_buffs", "purple_buffs"):
                if stat_k not in side_t or side_t[stat_k] is None:
                    continue
                col = f"pg_{side}_{stat_k}"
                exp_v = int(side_t[stat_k])
                got_v = m_row[col] if col in match_cols else None
                if got_v is None:
                    fc_ts.null += 1
                elif int(got_v) == exp_v:
                    fc_ts.right += 1
                else:
                    fc_ts.wrong += 1
                    rep.issues.append(f"pg_team_stats.{side}.{stat_k}: expected {exp_v}, got {got_v}")

    pg_players_truth = label.get("postgame_players")
    if isinstance(pg_players_truth, list) and pg_players_truth:
        stored_pg_rows = list(
            conn.execute(
                """
                SELECT pg.*, COALESCE(pg.hero, pl.hero) AS resolved_hero
                FROM vod_player_postgame pg
                LEFT JOIN vod_players pl
                  ON pl.match_id = pg.match_id AND pl.side = pg.side AND pl.slot = pg.slot
                WHERE pg.match_id = ?
                """,
                (stored_match_id,),
            )
        )
        by_hero: Dict[Tuple[str, str], sqlite3.Row] = {}
        by_slot: Dict[Tuple[str, int], sqlite3.Row] = {}
        for pg_r in stored_pg_rows:
            s = str(pg_r["side"]).lower()
            by_slot[(s, int(pg_r["slot"]))] = pg_r
            rh = pg_r["resolved_hero"]
            if rh:
                by_hero[(s, normalise_hero_key(str(rh)))] = pg_r

        for entry in pg_players_truth:
            side = str(entry["side"]).lower()
            slot_val = entry.get("slot")
            hero_val = entry.get("hero")
            srow = None
            if hero_val:
                srow = by_hero.get((side, normalise_hero_key(str(hero_val))))
            if srow is None and slot_val is not None:
                srow = by_slot.get((side, int(slot_val)))

            # Level
            if entry.get("level") is not None:
                fc_lv = rep.fields["pg_level"]
                got_lv = srow["level"] if (srow is not None and "level" in pg_cols) else None
                if got_lv is None:
                    fc_lv.null += 1
                elif int(got_lv) == int(entry["level"]):
                    fc_lv.right += 1
                else:
                    fc_lv.wrong += 1
                    rep.issues.append(f"pg_level {side}/{hero_val or slot_val}: expected {entry['level']}, got {got_lv}")

            # Hero damage & damage taken
            for dk in ("hero_damage", "damage_taken"):
                if entry.get(dk) is not None:
                    fc_dm = rep.fields["pg_damage"]
                    got_d = srow[dk] if (srow is not None and dk in pg_cols) else None
                    if got_d is None:
                        fc_dm.null += 1
                    elif int(got_d) == int(entry[dk]):
                        fc_dm.right += 1
                    else:
                        fc_dm.wrong += 1
                        rep.issues.append(f"pg_damage.{dk} {side}/{hero_val or slot_val}: expected {entry[dk]}, got {got_d}")

            # MVP flag & card stats (GPM, TP%)
            if entry.get("is_mvp") is not None:
                fc_mv = rep.fields["pg_mvp"]
                got_m = srow["is_mvp"] if (srow is not None and "is_mvp" in pg_cols) else None
                if got_m is None:
                    fc_mv.null += 1
                elif int(got_m) == int(entry["is_mvp"]):
                    fc_mv.right += 1
                else:
                    fc_mv.wrong += 1
                    rep.issues.append(f"pg_mvp {side}/{hero_val or slot_val}: expected {entry['is_mvp']}, got {got_m}")

            for mk in ("gpm", "teamfight_participation"):
                if entry.get(mk) is not None:
                    fc_ms = rep.fields["pg_mvp_stats"]
                    got_v = srow[mk] if (srow is not None and mk in pg_cols) else None
                    if got_v is None:
                        fc_ms.null += 1
                    elif abs(float(got_v) - float(entry[mk])) <= 0.5:
                        fc_ms.right += 1
                    else:
                        fc_ms.wrong += 1
                        rep.issues.append(f"pg_mvp_stats.{mk} {side}/{hero_val or slot_val}: expected {entry[mk]}, got {got_v}")

            # Final 6 item slots
            exp_items = entry.get("items")
            if isinstance(exp_items, list):
                fc_it = rep.fields["pg_items"]
                fc_em = rep.fields["pg_item_empty"]
                raw_json = srow["final_items_json"] if (srow is not None and "final_items_json" in pg_cols) else None
                got_items: Dict[int, Dict[str, Any]] = {}
                if raw_json:
                    try:
                        parsed = json.loads(str(raw_json))
                        if isinstance(parsed, list):
                            for it_obj in parsed:
                                if isinstance(it_obj, dict) and "slot" in it_obj:
                                    got_items[int(it_obj["slot"])] = it_obj
                    except json.JSONDecodeError:
                        pass
                for ei in exp_items:
                    islot = int(ei["slot"])
                    estate = str(ei["state"]).lower()
                    gi = got_items.get(islot)
                    gstate = str(gi.get("state") or "unread").lower() if gi else "unread"
                    if estate == "empty":
                        if gstate == "empty":
                            fc_em.right += 1
                        elif gstate == "unread":
                            fc_em.null += 1
                        else:
                            fc_em.wrong += 1
                            rep.issues.append(
                                f"pg_item_empty {side}/{hero_val or slot_val} slot {islot}: expected empty, got {gi}"
                            )
                    elif estate == "item":
                        if gstate == "unread":
                            fc_it.null += 1
                        elif gstate == "empty":
                            fc_em.wrong += 1
                            fc_it.wrong += 1
                            rep.issues.append(
                                f"pg_item_empty {side}/{hero_val or slot_val} slot {islot}: expected item {ei.get('name')}, got empty"
                            )
                        else:
                            exp_names = {
                                str(x).strip().lower()
                                for x in (ei.get("name"), ei.get("base_name"))
                                if x
                            }
                            got_name = str(gi.get("name") or "").strip().lower() if gi else ""
                            exp_id = ei.get("equip_id")
                            got_id = gi.get("equip_id") if gi else None
                            exp_base = ei.get("base_equip_id")
                            got_base = gi.get("base_equip_id") if gi else None
                            matched_item = bool(
                                (exp_id is not None and got_id is not None and int(exp_id) == int(got_id))
                                or (exp_base is not None and got_base is not None and int(exp_base) == int(got_base))
                                or (bool(got_name) and got_name in exp_names)
                            )
                            if matched_item:
                                fc_it.right += 1
                            else:
                                fc_it.wrong += 1
                                rep.issues.append(
                                    f"pg_items {side}/{hero_val or slot_val} slot {islot}: expected {ei.get('name')}, got {gi}"
                                )

    return rep


def evaluate_accuracy_dir(
    labels_path: Path | str,
    db_path: Path | str,
    *,
    window_tolerance_s: float = 2.0,
) -> AccuracySummary:
    """Evaluate all label JSON files in `labels_path` against DBs in `db_path`."""
    l_root = Path(labels_path)
    d_root = Path(db_path)
    label_files = [l_root] if l_root.is_file() else sorted(l_root.glob("*.json"))

    totals: Dict[str, FieldCounts] = {name: FieldCounts() for name in FIELD_ORDER}
    missing_dbs: List[str] = []
    game_reports: List[GameAccuracyReport] = []
    kills_w1_right = 0
    kills_w1_total = 0
    wrong_player_rows = 0

    for lf in label_files:
        label = json.loads(lf.read_text(encoding="utf-8"))
        match_id = str(label.get("match_id") or lf.stem)
        resolved_db, stored_mid = _resolve_db_for_label(d_root, match_id, lf.stem)
        if resolved_db is None or stored_mid is None:
            missing_dbs.append(match_id)
            rep = GameAccuracyReport(
                match_id=match_id,
                label_path=str(lf),
                db_path=str(resolved_db) if resolved_db else None,
                missing_db=True,
                profile_expected=label.get("profile"),
                issues=[f"Missing DB or vod_matches row for {match_id!r} under {d_root}"],
            )
            game_reports.append(rep)
            continue

        conn = sqlite3.connect(f"file:{resolved_db.resolve()}?mode=ro", uri=True)
        try:
            rep = evaluate_game_accuracy(
                label,
                conn,
                stored_mid,
                label_path=str(lf),
                db_path=str(resolved_db),
                window_tolerance_s=window_tolerance_s,
            )
        finally:
            conn.close()

        game_reports.append(rep)
        kills_w1_right += rep.kills_within_1_right
        kills_w1_total += rep.kills_within_1_total
        wrong_player_rows += rep.wrong_player_rows
        for name in FIELD_ORDER:
            totals[name].add(rep.fields[name])

    # Avoid double-counting aggregate rows in total_invented.
    leaf_invented_keys = (
        "teams",
        "winner",
        "final_kills",
        "final_turrets",
        "final_lords",
        "final_turtles",
        "results_fields_all",
        "played_hero",
        "draft_picks",
        "draft_bans",
        "player_names",
        "outside_play_window",
        "pg_screens",
        "pg_items",
        "pg_item_empty",
        "pg_damage",
        "pg_team_stats",
        "pg_level",
        "pg_mvp",
        "pg_mvp_stats",
    )
    total_invented = sum(totals[k].invented for k in leaf_invented_keys)
    evaluated = sum(1 for g in game_reports if not g.missing_db)

    return AccuracySummary(
        games_evaluated=evaluated,
        missing_dbs=missing_dbs,
        fields=totals,
        kills_within_1_right=kills_w1_right,
        kills_within_1_total=kills_w1_total,
        wrong_player_rows=wrong_player_rows,
        total_invented=total_invented,
        games=game_reports,
    )


def format_accuracy_table(summary: AccuracySummary, *, verbose: bool = False) -> str:
    """Format a human-readable per-field accuracy table."""
    lines: List[str] = [
        f"DraftVision Accuracy ({summary.games_evaluated} games evaluated, {len(summary.missing_dbs)} missing DBs)",
        "",
        f"{'field':<22} {'right':>6} {'wrong':>6} {'NULL':>6} {'invented':>9} {'rate':>8}",
        "-" * 63,
    ]
    for name in FIELD_ORDER:
        fc = summary.fields[name]
        rate_str = f"{fc.accuracy * 100.0:6.1f}%" if fc.accuracy is not None else "     n/a"
        lines.append(
            f"{name:<22} {fc.right:>6} {fc.wrong:>6} {fc.null:>6} {fc.invented:>9} {rate_str:>8}"
        )
    lines.append("-" * 63)
    k_rate = (
        f"{summary.kills_within_1_right}/{summary.kills_within_1_total}"
        if summary.kills_within_1_total
        else "n/a"
    )
    lines.append(
        f"kills_within_1={k_rate}  wrong_player_rows={summary.wrong_player_rows}  total_invented={summary.total_invented}"
    )
    if summary.missing_dbs:
        lines.append(f"missing_dbs: {', '.join(summary.missing_dbs)}")
    if verbose:
        lines.append("")
        for g in summary.games:
            status = "MISSING_DB" if g.missing_db else (f"{len(g.issues)} issue(s)" if g.issues else "CLEAN")
            lines.append(f"[{g.match_id}] profile={g.profile_stored} ({status})")
            for iss in g.issues:
                lines.append(f"  - {iss}")
    return "\n".join(lines)
