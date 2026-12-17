"""Isolated DraftPicks mlbb.db bridge joining VOD telemetry via canonical draft fingerprints (T-0093)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from draftvision.schema import DDL, TABLE_NAMES, draft_fingerprints, open_db

_REGION_CODES = frozenset(
    {
        "id",
        "ph",
        "my",
        "sg",
        "kh",
        "mm",
        "na",
        "br",
        "tr",
        "eu",
        "cn",
        "jp",
        "vn",
        "th",
        "la",
        "latam",
        "mena",
        "cis",
        "sea",
        "ru",
    }
)
_GENERIC_ORG_WORDS = frozenset({"team", "esports", "esport", "gaming", "pro", "club", "official"})

_OCR_NOISE_TOKEN_RE = re.compile(r"^(?:[a-z]+\d+|\d+[a-z]+)$")


def _team_tokens(raw: str) -> List[str]:
    """Tokenize a team name/tag, normalizing obvious OCR lookalikes (e.g. '1D' -> 'id') and dropping noise prefixes."""
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", raw.strip()) if p]
    if not parts:
        return []
    # Drop mixed-digit noise prefix tokens like 'n03' when real alphabetic tokens are present.
    alpha_parts = [p for p in parts if not _OCR_NOISE_TOKEN_RE.match(p)]
    if alpha_parts and any(any(ch.isalpha() for ch in p) for p in alpha_parts):
        # Keep short digit-letter region lookalikes like '1D' -> 'id', drop lowercase+digits like 'n03'.
        cleaned_parts: List[str] = []
        for p in parts:
            pl = p.lower()
            if pl == "1d":
                cleaned_parts.append("id")
            elif _OCR_NOISE_TOKEN_RE.match(p) and any(ch.islower() for ch in p):
                continue
            else:
                cleaned_parts.append(pl)
        parts = cleaned_parts
    else:
        parts = ["id" if p.lower() == "1d" else p.lower() for p in parts]
    return parts


def _team_generated_tags(team_words: Sequence[str]) -> Set[str]:
    """Derive generic broadcast abbreviation tags from a full team name without hardcoded team tables."""
    tags: Set[str] = set()
    non_generic = [w for w in team_words if w not in _GENERIC_ORG_WORDS]
    if len(team_words) >= 2:
        tags.add("".join(w[0] for w in team_words))
        if len(non_generic) >= 2:
            tags.add("".join(w[0] for w in non_generic))
            # Prefix-2 + prefix-2 for two-word names (e.g. 'Alpha Bravo' -> 'albr').
            if len(non_generic) == 2 and len(non_generic[0]) >= 2 and len(non_generic[1]) >= 2:
                tags.add(non_generic[0][:2] + non_generic[1][:2])
        # Prefix-2 + initials for multi-word names.
        if len(team_words[0]) >= 2:
            tags.add(team_words[0][:2] + "".join(w[0] for w in team_words[1:]))
        # Leading word initials + trailing region code.
        if team_words[-1] in _REGION_CODES and len(team_words) >= 3:
            tags.add("".join(w[0] for w in team_words[:-1]) + team_words[-1])
        # Initials skipping short connector words (e.g. 'in', 'of', 'the').
        no_conn = [w for w in team_words if w not in {"in", "of", "the", "and"}]
        if len(no_conn) >= 2:
            tags.add("".join(w[0] for w in no_conn))
    # Word-level first-letter + trailing digits (e.g. 'Cloud9' -> 'c9').
    for w in non_generic:
        m = re.match(r"^([a-z])[a-z]+(\d+)$", w)
        if m:
            tags.add(m.group(1) + m.group(2))
    return {t for t in tags if len(t) >= 2 and t not in _REGION_CODES}


def _is_word_abbreviation(tag: str, word: str) -> bool:
    """Return True when `tag` is a generic single-word broadcast abbreviation of `word`.

    Matches:
    - 4+ char suffix of a longer word (e.g. 'nova' for 'supernova'), or
    - 3-5 char ordered letter subsequence sharing the first letter (e.g. 'flcn' for 'falcons').
    """
    if len(word) <= len(tag) or len(tag) < 3 or len(tag) > 5:
        return False
    if len(tag) >= 4 and word.endswith(tag):
        return True
    if tag[0] != word[0]:
        return False
    it = iter(word)
    return all(ch in it for ch in tag)


def _team_matches_hint(hint: str, team_name: str) -> bool:
    """Return True if broadcast team hint `hint` refers to DraftPicks full name `team_name` (T-0144)."""
    h_toks = _team_tokens(hint)
    t_toks = _team_tokens(team_name)
    if not h_toks or not t_toks:
        return False

    h_alnum = "".join(h_toks)
    if len(h_alnum) < 2:
        return False

    h_regions = {w for w in h_toks if w in _REGION_CODES}
    t_regions = {w for w in t_toks if w in _REGION_CODES}
    h_core = [w for w in h_toks if w not in _REGION_CODES and w not in _GENERIC_ORG_WORDS]
    t_core = [w for w in t_toks if w not in _REGION_CODES and w not in _GENERIC_ORG_WORDS]

    # Bare region codes ('ID', 'PH') or generic words alone NEVER match a team.
    if not h_core:
        return False

    # Contradicting explicit region codes (e.g. 'Team Alpha PH' vs 'Team Alpha ID').
    if h_regions and t_regions and not (h_regions & t_regions):
        return False

    # Single-token tag check: generated multi-word tags or single-word abbreviation.
    if len(h_toks) == 1:
        tag = h_toks[0]
        if tag in _team_generated_tags(t_toks):
            return True
        if any(_is_word_abbreviation(tag, w) for w in t_core):
            return True

    # Token-level core overlap: every core hint token appears in team tokens, or vice versa.
    h_set = set(h_core)
    t_set = set(t_core)
    if h_set and t_set:
        if h_set <= t_set or t_set <= h_set:
            return True
    return False


def strict_tag_matches_team(tag: str, team_name: str) -> bool:
    """Strict directional check: True iff broadcast tag `tag` validly abbreviates or names `team_name` (T-0248).

    Unlike `_team_matches_hint`, this rejects extra glued sponsor tokens (e.g. 'TAG SPONSOR' vs 'TAG')
    and trailing split fragments of a multi-word name (e.g. second word alone of a two-word team).
    """
    h_toks = _team_tokens(tag)
    t_toks = _team_tokens(team_name)
    if not h_toks or not t_toks:
        return False
    if len("".join(h_toks)) < 2:
        return False

    h_regions = {w for w in h_toks if w in _REGION_CODES}
    t_regions = {w for w in t_toks if w in _REGION_CODES}
    h_core = [w for w in h_toks if w not in _REGION_CODES and w not in _GENERIC_ORG_WORDS]
    t_core = [w for w in t_toks if w not in _REGION_CODES and w not in _GENERIC_ORG_WORDS]
    if not h_core or not t_core:
        return False
    if h_regions and t_regions and not (h_regions & t_regions):
        return False

    if len(h_toks) == 1:
        t0 = h_toks[0]
        if t0 in _team_generated_tags(t_toks):
            return True
        if any(_is_word_abbreviation(t0, w) for w in t_core):
            return True
        if t0 == t_core[0] and (len(t0) >= 3 or len(t_core) == 1):
            return True
        return False

    return set(h_core) <= set(t_core) and (len(h_core) == len(t_core) or h_core[0] == t_core[0])


def load_competition_teams_from_db(
    dp_conn: sqlite3.Connection,
    *,
    tournament_hint: Optional[str] = None,
) -> Set[str]:
    """Read the per-competition team name list from a DraftPicks DB (read-only, T-0248)."""
    sql = "SELECT DISTINCT team1, team2 FROM game"
    params: List[object] = []
    if tournament_hint:
        sql += " WHERE lower(COALESCE(tournament, '')) LIKE ?"
        params.append(f"%{tournament_hint.strip().lower()}%")
    teams: Set[str] = set()
    for t1, t2 in dp_conn.execute(sql, params):
        if t1 and str(t1).strip():
            teams.add(str(t1).strip())
        if t2 and str(t2).strip():
            teams.add(str(t2).strip())
    if not teams and tournament_hint:
        for t1, t2 in dp_conn.execute("SELECT DISTINCT team1, team2 FROM game"):
            if t1 and str(t1).strip():
                teams.add(str(t1).strip())
            if t2 and str(t2).strip():
                teams.add(str(t2).strip())
    return teams


def _hint_should_veto_when_unmatched(hint: str, all_db_teams: Set[str]) -> bool:
    """Return True if an unmatched hint is a real contradiction (or invalid bare region/1-char noise).

    An unknown 2-5 char broadcast tag not matching any known team in the database
    is treated as neutral so unseen tournament tags do not veto unique fingerprint joins.
    """
    h_toks = _team_tokens(hint)
    if not h_toks:
        return True
    h_alnum = "".join(h_toks)
    if len(h_alnum) < 2:
        return True
    h_core = [w for w in h_toks if w not in _REGION_CODES and w not in _GENERIC_ORG_WORDS]
    if not h_core:
        return True
    if len(h_toks) >= 2:
        return True
    tag = h_toks[0]
    if len(tag) >= 6:
        return True
    if any(_team_matches_hint(hint, known) for known in all_db_teams):
        return True
    return False


@dataclass(frozen=True)
class BridgeMatchResult:
    game_key: Optional[str]
    match_method: Optional[str]  # 'fp_full' | 'fp_picks' | 'fp_unordered' | None
    candidate_count: int
    tournament: Optional[str] = None
    date: Optional[str] = None
    blue_team_name: Optional[str] = None
    red_team_name: Optional[str] = None
    side_known: Optional[int] = None


@dataclass(frozen=True)
class BridgeExportSummary:
    match_id: str
    draftpicks_game_key: Optional[str]
    match_method: Optional[str]
    rows_exported: Dict[str, int]
    refusal: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class VodExportSummary:
    dst_db: str
    matches_exported: int
    matches_joined: int
    rows_exported: Dict[str, int]
    refusal: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _safe_json_list(raw: Optional[str]) -> List[Optional[str]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return list(parsed) if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def find_draftpicks_game_key(
    dp_conn: sqlite3.Connection,
    *,
    fp_picks: Optional[str],
    fp_full: Optional[str] = None,
    fp_unordered: Optional[str] = None,
    tournament_hint: Optional[str] = None,
    team_hints: Sequence[Optional[str]] = (),
) -> BridgeMatchResult:
    """Resolve a DraftVision match onto a unique `game.game_key` in DraftPicks `mlbb.db`.

    Checks `fp_full` -> `fp_picks` -> `fp_unordered` (for `side_known=0` rows). Returns
    `game_key=None` on ambiguity (> 1 candidate) to enforce ADR-0007. A `side_known=1`
    game whose picks only match unordered means the VOD sides contradict DraftPicks:
    no key, method `swapped_sides`. Team hints veto candidates they contradict (T-0130).
    """
    if not any((fp_full, fp_picks, fp_unordered)):
        return BridgeMatchResult(None, None, 0)

    sql = (
        "SELECT game_key, tournament, date, team1, team2, side_known, blue_team_index, "
        "team1_picks, team2_picks, team1_bans, team2_bans FROM game"
    )
    params: List[object] = []
    if tournament_hint:
        sql += " WHERE lower(COALESCE(tournament, '')) LIKE ?"
        params.append(f"%{tournament_hint.strip().lower()}%")

    full_hits: List[Tuple[str, Optional[str], Optional[str], str, str, int]] = []
    picks_hits: List[Tuple[str, Optional[str], Optional[str], str, str, int]] = []
    unord_hits: List[Tuple[str, Optional[str], Optional[str], str, str, int]] = []
    swap_hits: List[Tuple[str, Optional[str], Optional[str], str, str, int]] = []

    for row in dp_conn.execute(sql, params):
        (
            game_key_raw,
            tournament_raw,
            date_raw,
            team1_raw,
            team2_raw,
            side_known_raw,
            b_idx,
            t1_p_raw,
            t2_p_raw,
            t1_b_raw,
            t2_b_raw,
        ) = row
        t1_p = _safe_json_list(t1_p_raw)
        t2_p = _safe_json_list(t2_p_raw)
        t1_b = _safe_json_list(t1_b_raw)
        t2_b = _safe_json_list(t2_b_raw)
        if len(t1_p) != 5 or len(t2_p) != 5:
            continue

        side_known = int(side_known_raw or 0)
        if side_known == 1 and b_idx == 2:
            bp, rp, bb, rb = t2_p, t1_p, t2_b, t1_b
            b_team, r_team = str(team2_raw or ""), str(team1_raw or "")
        else:
            bp, rp, bb, rb = t1_p, t2_p, t1_b, t2_b
            b_team, r_team = str(team1_raw or ""), str(team2_raw or "")

        fps = draft_fingerprints(bp, rp, bb, rb)
        rec = (str(game_key_raw), tournament_raw, date_raw, b_team, r_team, side_known)

        if side_known == 1 and fp_full and fps.fp_full == fp_full:
            full_hits.append(rec)
        if side_known == 1 and fp_picks and fps.fp_picks == fp_picks:
            picks_hits.append(rec)
        if fp_unordered and fps.fp_unordered == fp_unordered:
            if side_known == 0:
                unord_hits.append(rec)
            elif not (fp_picks and fps.fp_picks == fp_picks):
                swap_hits.append(rec)

    clean_teams = [t.strip() for t in team_hints if t and t.strip()]
    all_db_teams: Set[str] = set()
    if clean_teams:
        for t1_r, t2_r in dp_conn.execute("SELECT DISTINCT team1, team2 FROM game"):
            if t1_r:
                all_db_teams.add(str(t1_r))
            if t2_r:
                all_db_teams.add(str(t2_r))

    def _vetoed(candidates: List[Tuple[str, Optional[str], Optional[str], str, str, int]]):
        if not clean_teams:
            return candidates
        kept = []
        for c in candidates:
            names = (c[3], c[4])
            ok = True
            for th in clean_teams:
                if any(_team_matches_hint(th, nm) for nm in names if nm):
                    continue
                if _hint_should_veto_when_unmatched(th, all_db_teams):
                    ok = False
                    break
            if ok:
                kept.append(c)
        return kept

    full_hits = _vetoed(full_hits)
    picks_hits = _vetoed(picks_hits)
    unord_hits = _vetoed(unord_hits)

    def _narrow(
        candidates: List[Tuple[str, Optional[str], Optional[str], str, str, int]],
        method: str,
    ) -> Optional[BridgeMatchResult]:
        if not candidates:
            return None
        if len(candidates) == 1:
            g = candidates[0]
            return BridgeMatchResult(g[0], method, 1, g[1], g[2], g[3] or None, g[4] or None, g[5])
        if clean_teams:
            filtered = [
                c for c in candidates
                if any(_team_matches_hint(th, c[3]) or _team_matches_hint(th, c[4]) for th in clean_teams)
            ]
            if len(filtered) == 1:
                g = filtered[0]
                return BridgeMatchResult(g[0], method, 1, g[1], g[2], g[3] or None, g[4] or None, g[5])
        return BridgeMatchResult(None, None, len(candidates))

    for hits, method in ((full_hits, "fp_full"), (picks_hits, "fp_picks"), (unord_hits, "fp_unordered")):
        res = _narrow(hits, method)
        if res is not None:
            return res
    if swap_hits:
        return BridgeMatchResult(None, "swapped_sides", len(swap_hits))
    return BridgeMatchResult(None, None, 0)


def export_to_draftpicks_db(
    src_conn: sqlite3.Connection,
    dst_db_path: Path | str,
    match_id: str,
    *,
    tournament_hint: Optional[str] = None,
) -> BridgeExportSummary:
    """Export one `match_id` from a DraftVision DB into isolated `vod_*` tables on DraftPicks `mlbb.db`.

    Never modifies DraftPicks's native `game`, `hero`, `hero_change`, `ingest_run`, or `patch` tables.
    """
    src_conn.row_factory = sqlite3.Row
    match_row = src_conn.execute("SELECT * FROM vod_matches WHERE match_id = ?", (match_id,)).fetchone()
    if match_row is None:
        raise ValueError(f"match_id {match_id!r} not found in source DraftVision database")

    dst_path = Path(dst_db_path)
    if not dst_path.exists():
        return BridgeExportSummary(
            match_id,
            None,
            None,
            {},
            refusal="destination database does not exist; refusing to create one",
        )
    dst_conn = sqlite3.connect(str(dst_path))
    dst_conn.row_factory = sqlite3.Row
    dst_conn.execute("PRAGMA foreign_keys = ON")

    try:
        has_game_table = (
            dst_conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='game'").fetchone()
            is not None
        )
        if not has_game_table:
            return BridgeExportSummary(
                match_id,
                None,
                None,
                {},
                refusal="destination has no game table; not a DraftPicks database",
            )
        # Ensure isolated vod_* tables exist without touching native DraftPicks tables or PRAGMA user_version.
        dst_conn.executescript(DDL)

        # Always recompute draftpicks_game_key from current fingerprints/team hints on every export
        # so corrected or withdrawn drafts never keep a stale cached key (T-0144).
        bridge_match = find_draftpicks_game_key(
            dst_conn,
            fp_picks=match_row["fp_picks"],
            fp_full=match_row["fp_full"],
            fp_unordered=match_row["fp_unordered"],
            tournament_hint=tournament_hint,
            team_hints=(match_row["blue_team"], match_row["red_team"]),
        )

        rows_exported: Dict[str, int] = {}

        # Replace every stored row of this match so corrections and deletions carry over (T-0130).
        for table in TABLE_NAMES:
            if table != "vod_matches":
                dst_conn.execute(f"DELETE FROM {table} WHERE match_id = ?", (match_id,))

        # 1. vod_matches row with the joined draftpicks_game_key; a NULL key overwrites a stale one.
        m_dict = dict(match_row)
        m_dict["draftpicks_game_key"] = bridge_match.game_key
        cols = list(m_dict.keys())
        placeholders = ", ".join("?" for _ in cols)
        update_clause = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "match_id")
        dst_conn.execute(
            f"INSERT INTO vod_matches ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(match_id) DO UPDATE SET {update_clause}",
            tuple(m_dict[c] for c in cols),
        )
        rows_exported["vod_matches"] = 1

        # 2. Export all 7 child vod_* tables (skipping autoincrement PKs so the tables assign fresh ids).
        auto_pk = {
            "vod_events": "event_id",
            "vod_item_purchases": "purchase_id",
            "vod_spell_events": "spell_event_id",
        }

        for table in TABLE_NAMES:
            if table == "vod_matches":
                continue
            src_rows = list(src_conn.execute(f"SELECT * FROM {table} WHERE match_id = ?", (match_id,)))
            if not src_rows:
                rows_exported[table] = 0
                continue
            skip_col = auto_pk.get(table)
            t_cols = [c for c in src_rows[0].keys() if c != skip_col]
            ph = ", ".join("?" for _ in t_cols)
            count = 0
            for r in src_rows:
                cur = dst_conn.execute(
                    f"INSERT INTO {table} ({', '.join(t_cols)}) VALUES ({ph})",
                    tuple(r[c] for c in t_cols),
                )
                count += cur.rowcount
            rows_exported[table] = count

        dst_conn.commit()
    except BaseException:
        dst_conn.rollback()
        raise
    finally:
        dst_conn.close()

    return BridgeExportSummary(
        match_id=match_id,
        draftpicks_game_key=bridge_match.game_key,
        match_method=bridge_match.match_method,
        rows_exported=rows_exported,
    )


def _is_protected_mlbb_target(dst_path: Path) -> Optional[str]:
    """Return a refusal reason if `dst_path` is mlbb.db or holds DraftPicks's native `game` table."""
    if dst_path.name.lower() == "mlbb.db":
        return "refusing to write into mlbb.db; export into a separate vod.db instead"
    if dst_path.exists():
        ro: Optional[sqlite3.Connection] = None
        try:
            ro = sqlite3.connect(f"file:{dst_path.resolve()}?mode=ro", uri=True)
            has_game = (
                ro.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='game'").fetchone()
                is not None
            )
            if has_game:
                return "destination database contains a native `game` table; refusing to write into DraftPicks mlbb.db"
        except sqlite3.Error:
            return None
        finally:
            if ro is not None:
                ro.close()
    return None


def export_to_vod_db(
    src_path: Path | str,
    dst_vod_db: Path | str,
    *,
    match_id: Optional[str] = None,
    draftpicks_db: Optional[Path | str] = None,
    tournament_hint: Optional[str] = None,
) -> VodExportSummary:
    """Export one or more DraftVision SQLite DBs into a standalone `vod.db` (T-0159).

    Creates `dst_vod_db` if absent, NEVER writes into `mlbb.db` (refuses by filename or presence
    of a native `game` table), and opens any optional `draftpicks_db` strictly read-only (`mode=ro`)
    for `draftpicks_game_key`, `tournament`, and `match_date` enrichment.
    """
    dst_path = Path(dst_vod_db)
    refusal = _is_protected_mlbb_target(dst_path)
    if refusal is not None:
        return VodExportSummary(str(dst_path), 0, 0, {}, refusal=refusal)

    src = Path(src_path)
    if not src.exists():
        return VodExportSummary(str(dst_path), 0, 0, {}, refusal=f"source path does not exist: {src}")
    if src.is_dir():
        db_files = sorted(p for p in src.glob("*.db") if p.is_file())
    else:
        db_files = [src]
    if not db_files:
        return VodExportSummary(str(dst_path), 0, 0, {}, refusal=f"no .db files found under {src}")

    ro_dp: Optional[sqlite3.Connection] = None
    if draftpicks_db is not None:
        dp_path = Path(draftpicks_db)
        if not dp_path.exists():
            return VodExportSummary(
                str(dst_path), 0, 0, {}, refusal=f"draftpicks_db does not exist: {dp_path}"
            )
        ro_dp = sqlite3.connect(f"file:{dp_path.resolve()}?mode=ro", uri=True)
        ro_dp.row_factory = sqlite3.Row

    dst_conn = open_db(dst_path)
    dst_conn.execute("CREATE INDEX IF NOT EXISTS idx_vod_players_ign_lower ON vod_players(lower(ign))")
    dst_conn.execute("CREATE INDEX IF NOT EXISTS idx_vod_players_hero ON vod_players(hero)")
    dst_conn.commit()

    auto_pk = {
        "vod_events": "event_id",
        "vod_item_purchases": "purchase_id",
        "vod_spell_events": "spell_event_id",
    }
    rows_exported: Dict[str, int] = {t: 0 for t in TABLE_NAMES}
    matches_exported = 0
    matches_joined = 0

    comp_teams: Set[str] = (
        load_competition_teams_from_db(ro_dp, tournament_hint=tournament_hint)
        if ro_dp is not None
        else set()
    )

    try:
        for db_file in db_files:
            src_conn = sqlite3.connect(f"file:{db_file.resolve()}?mode=ro", uri=True)
            src_conn.row_factory = sqlite3.Row
            try:
                if match_id is not None:
                    match_rows = src_conn.execute(
                        "SELECT * FROM vod_matches WHERE match_id = ?", (match_id,)
                    ).fetchall()
                else:
                    match_rows = src_conn.execute(
                        "SELECT * FROM vod_matches ORDER BY match_id ASC"
                    ).fetchall()

                for m_row in match_rows:
                    mid = str(m_row["match_id"])
                    m_dict = dict(m_row)
                    from draftvision.ocr.draft import is_concise_team_tag

                    # T-0275: Keep `blue_team`/`red_team` strictly as concise tags; move any longer
                    # printed full team name into `blue_team_name`/`red_team_name` (never guess a tag).
                    for col_t, col_n in (("blue_team", "blue_team_name"), ("red_team", "red_team_name")):
                        raw_t = m_dict.get(col_t)
                        if raw_t and not is_concise_team_tag(str(raw_t)):
                            if not m_dict.get(col_n):
                                m_dict[col_n] = str(raw_t).strip()
                            m_dict[col_t] = None

                    if ro_dp is not None:
                        # T-0248 / T-0275: Reject stored team tags/names that do not match any known team
                        # in the competition (store NULL rather than a misread or sponsor-glued value).
                        if comp_teams:
                            for col_t, col_n, col_c in (
                                ("blue_team", "blue_team_name", "blue_team_confidence"),
                                ("red_team", "red_team_name", "red_team_confidence"),
                            ):
                                raw_t = m_dict.get(col_t)
                                if raw_t and not any(strict_tag_matches_team(str(raw_t), kt) for kt in comp_teams):
                                    m_dict[col_t] = None
                                raw_n = m_dict.get(col_n)
                                if raw_n and not any(strict_tag_matches_team(str(raw_n), kt) for kt in comp_teams):
                                    m_dict[col_n] = None
                                if not m_dict.get(col_t) and not m_dict.get(col_n) and col_c in m_dict:
                                    m_dict[col_c] = None

                        bm = find_draftpicks_game_key(
                            ro_dp,
                            fp_picks=m_row["fp_picks"],
                            fp_full=m_row["fp_full"],
                            fp_unordered=m_row["fp_unordered"],
                            tournament_hint=tournament_hint,
                            team_hints=(
                                m_dict.get("blue_team") or m_dict.get("blue_team_name"),
                                m_dict.get("red_team") or m_dict.get("red_team_name"),
                            ),
                        )
                        m_dict["draftpicks_game_key"] = bm.game_key
                        if bm.game_key is not None:
                            matches_joined += 1
                            if not m_dict.get("tournament") and bm.tournament:
                                m_dict["tournament"] = bm.tournament
                            if not m_dict.get("match_date") and bm.date:
                                m_dict["match_date"] = bm.date
                            # Verify stored team tags/names also agree with the joined game's actual teams (T-0248, T-0275).
                            game_pair = [t for t in (bm.blue_team_name, bm.red_team_name) if t]
                            if game_pair:
                                for col_t, col_n, col_c, expected_side_team in (
                                    ("blue_team", "blue_team_name", "blue_team_confidence", bm.blue_team_name),
                                    ("red_team", "red_team_name", "red_team_confidence", bm.red_team_name),
                                ):
                                    allowed = (
                                        [expected_side_team]
                                        if (bm.side_known == 1 and expected_side_team)
                                        else game_pair
                                    )
                                    cur_t = m_dict.get(col_t)
                                    if cur_t and not any(strict_tag_matches_team(str(cur_t), kt) for kt in allowed):
                                        m_dict[col_t] = None
                                    cur_n = m_dict.get(col_n)
                                    if cur_n and not any(strict_tag_matches_team(str(cur_n), kt) for kt in allowed):
                                        m_dict[col_n] = None
                                    if not m_dict.get(col_t) and not m_dict.get(col_n) and col_c in m_dict:
                                        m_dict[col_c] = None

                    with dst_conn:
                        for table in TABLE_NAMES:
                            if table != "vod_matches":
                                dst_conn.execute(f"DELETE FROM {table} WHERE match_id = ?", (mid,))

                        cols = list(m_dict.keys())
                        placeholders = ", ".join("?" for _ in cols)
                        update_clause = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "match_id")
                        dst_conn.execute(
                            f"INSERT INTO vod_matches ({', '.join(cols)}) VALUES ({placeholders}) "
                            f"ON CONFLICT(match_id) DO UPDATE SET {update_clause}",
                            tuple(m_dict[c] for c in cols),
                        )
                        rows_exported["vod_matches"] += 1

                        for table in TABLE_NAMES:
                            if table == "vod_matches":
                                continue
                            src_rows = list(
                                src_conn.execute(f"SELECT * FROM {table} WHERE match_id = ?", (mid,))
                            )
                            if not src_rows:
                                continue
                            skip_col = auto_pk.get(table)
                            t_cols = [c for c in src_rows[0].keys() if c != skip_col]
                            ph = ", ".join("?" for _ in t_cols)
                            dst_conn.executemany(
                                f"INSERT INTO {table} ({', '.join(t_cols)}) VALUES ({ph})",
                                [tuple(r[c] for c in t_cols) for r in src_rows],
                            )
                            rows_exported[table] += len(src_rows)
                        from draftvision.ocr.postgame import reconcile_played_heroes

                        reconcile_played_heroes(dst_conn, mid, commit=False)
                    matches_exported += 1
            finally:
                src_conn.close()
    finally:
        dst_conn.close()
        if ro_dp is not None:
            ro_dp.close()

    if match_id is not None and matches_exported == 0:
        return VodExportSummary(
            str(dst_path),
            0,
            0,
            rows_exported,
            refusal=f"match_id {match_id!r} not found in {src}",
        )

    return VodExportSummary(
        dst_db=str(dst_path),
        matches_exported=matches_exported,
        matches_joined=matches_joined,
        rows_exported=rows_exported,
    )
