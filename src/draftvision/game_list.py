"""Build batch game lists from the official game database and its cached wiki pages (T-0319).

Each official game names its page, match number and game number, and the page's `vod=` field for that
game holds the broadcast link. The join is by position, so it is only trusted while the cached page is
the same revision the database was built from. Reads only: no network, and the database is opened `mode=ro`.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Collection, Dict, Iterator, List, Optional, Sequence, Tuple

SINGLE = "single_video"  # the video is linked by this game only, with no start time
TIMED = "timed_stream"  # the link carries this game's start time inside a longer video
SHARED = "shared_no_time"  # several games link the same video (or the same moment) and nothing tells them apart
TIME_CONFLICT = "time_conflict"  # the next game would start before this one could have finished
MATCH_ONLY = "match_link_only"  # only the whole match has a link
NO_LINK = "no_link"
OTHER_SITE = "other_site"
PAGE_CHANGED = "page_missing_or_changed"
PLAYABLE: Tuple[str, ...] = (SINGLE, TIMED)

_VIDEO_ID_RE = re.compile(r"(?:youtu\.be/+|[?&]v=|/live/|/embed/|/shorts/)([\w-]{11})(?![\w-])")
_START_RE = re.compile(r"[?&#](?:t|start)=(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?(?![\w])")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_VOD_RE = re.compile(r"\|\s*vod\s*=\s*([^|}\s]*)", re.IGNORECASE)


@dataclass(frozen=True)
class GameLink:
    match_id: str
    source: Optional[str]
    title: str
    status: str
    game_key: str
    tournament: str
    tier: Optional[int]
    date: Optional[str]
    start_s: Optional[int]
    next_start_s: Optional[int]  # where the next linked game in the same video starts
    duration_s: Optional[int]


def parse_video_link(url: str) -> Tuple[Optional[str], Optional[int]]:
    """Return `(video id, start second)` of a YouTube link; `None` for a part the link does not carry."""
    vid = _VIDEO_ID_RE.search(url)
    if vid is None:
        return (None, None)
    start = _START_RE.search(url)
    if start is None or not any(start.groups()):
        return (vid.group(1), None)
    hours, minutes, seconds = (int(g) if g else 0 for g in start.groups())
    return (vid.group(1), hours * 3600 + minutes * 60 + seconds)


def _templates(text: str, name: str) -> Iterator[str]:
    """Yield each `{{name ...}}` outside another one of the same name, braces balanced.

    A name counts when a pipe, brace or space follows it: the official database numbers its matches that way.
    """
    opening = re.compile(r"\{\{" + name + r"(?=[|}\s])", re.IGNORECASE)
    pos = 0
    while (found := opening.search(text, pos)) is not None:
        depth, i = 0, found.start()
        while i < len(text):
            pair = text[i : i + 2]
            if pair in ("{{", "}}"):
                depth += 1 if pair == "{{" else -1
                i += 2
                if depth == 0:
                    break
            else:
                i += 1
        if depth != 0:
            return
        yield text[found.start() : i]
        pos = i


def page_links(content: str) -> Dict[Tuple[int, int], Tuple[str, bool]]:
    """Map `(match number, game number)` to `(link, True when only the match carries it)`; both count from 1."""
    links: Dict[Tuple[int, int], Tuple[str, bool]] = {}
    for match_no, match in enumerate(_templates(content, "Match"), start=1):
        games = list(_templates(match, "Map"))
        rest = match
        for game in games:
            rest = rest.replace(game, "", 1)
        of_match = _VOD_RE.search(_COMMENT_RE.sub("", rest))
        for game_no, game in enumerate(games, start=1):
            own = _VOD_RE.search(_COMMENT_RE.sub("", game))
            if own is not None and own.group(1):
                links[(match_no, game_no)] = (own.group(1), False)
            elif of_match is not None and of_match.group(1):
                links[(match_no, game_no)] = (of_match.group(1), True)
            else:
                links[(match_no, game_no)] = ("", False)
    return links


def _load_pages(pages_dir: Path) -> Dict[Tuple[str, int], str]:
    pages: Dict[Tuple[str, int], str] = {}
    for path in sorted(pages_dir.glob("*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        pages[(str(page["title"]), int(page["revid"]))] = str(page["content"])
    return pages


def build_game_list(
    official_db: Path | str, pages_dir: Path | str, *, tiers: Sequence[int] = (1, 2)
) -> List[GameLink]:
    """Return one `GameLink` per official game of `tiers`, linked or not, in database order."""
    pages = _load_pages(Path(pages_dir))
    conn = sqlite3.connect(f"file:{Path(official_db).resolve()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT game_key, source_page, source_revid, series_id, game_number, tournament, tier, date, "
            "duration_seconds, team1, team2 FROM game"
        ).fetchall()
    finally:
        conn.close()

    by_page: Dict[Tuple[str, int], Dict[Tuple[int, int], Tuple[str, bool]]] = {}
    found: List[Tuple[tuple, str, Optional[str], Optional[int], Optional[str]]] = []
    for row in rows:
        page_key = (row[1], row[2])
        status: Optional[str] = None
        vid: Optional[str] = None
        start: Optional[int] = None
        link: Optional[Tuple[str, bool]] = None
        if page_key in pages:
            if page_key not in by_page:
                by_page[page_key] = page_links(pages[page_key])
            link = by_page[page_key].get((int(str(row[3]).rsplit("#M", 1)[1]), int(row[4])))
        if link is None:
            status = PAGE_CHANGED
        elif not link[0]:
            status = NO_LINK
        else:
            vid, start = parse_video_link(link[0])
            if vid is None:
                status = OTHER_SITE
            elif link[1]:
                status = MATCH_ONLY
        found.append((row, link[0] if link else "", vid, start, status))

    # Every tier counts here: a lower-tier game can sit in the same stream as one we keep.
    starts: Dict[str, List[Optional[int]]] = defaultdict(list)
    for _, _, vid, start, status in found:
        if vid is not None and status is None:
            starts[vid].append(start)

    out: List[GameLink] = []
    for row, _, vid, start, status in found:
        if row[6] not in tiers:
            continue
        following: Optional[int] = None
        if vid is not None and status is None:
            others = starts[vid]
            if start is None:
                status = SINGLE if len(others) == 1 else SHARED
            else:
                status = TIMED if others.count(start) == 1 else SHARED
                following = min((s for s in others if s is not None and s > start), default=None)
                if status == TIMED and following is not None and row[8] and following - start < int(row[8]):
                    status = TIME_CONFLICT
        assert status is not None
        out.append(
            GameLink(
                match_id=re.sub(r"[^A-Za-z0-9]+", "_", str(row[0])).strip("_"),
                source=f"https://www.youtube.com/watch?v={vid}" if vid else None,
                title=f"{row[9] or '?'} vs {row[10] or '?'} | {row[5]} | Game {row[4]}",
                status=status,
                game_key=row[0],
                tournament=row[5],
                tier=row[6],
                date=row[7],
                start_s=start,
                next_start_s=following,
                duration_s=row[8],
            )
        )
    return out


def write_game_list(games: Sequence[GameLink], out_path: Path | str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in fields(GameLink)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows([getattr(g, n) for n in names] for g in games)
    return path


def summarize_game_list(games: Sequence[GameLink]) -> Dict[str, object]:
    stages: Dict[str, Counter[str]] = defaultdict(Counter)
    for g in games:
        stages[g.tournament][g.status] += 1
    playable = sum(1 for g in games if g.status in PLAYABLE)
    return {
        "games": len(games),
        "playable": playable,
        "by_status": dict(Counter(g.status for g in games).most_common()),
        "stages": len(stages),
        "stages_with_a_playable_game": sum(1 for c in stages.values() if any(c[s] for s in PLAYABLE)),
        "duplicate_match_ids": len(games) - len({g.match_id for g in games}),
    }


def sample_games(
    list_path: Path | str,
    out_path: Path | str,
    *,
    share: float,
    at_least: int,
    seed: str,
    exclude: Collection[Path | str] = (),
) -> Dict[str, int]:
    """Write a random sample of the playable games to `out_path`; return the number drawn per stage (T-0320).

    Each stage is cut into equal stretches of time with one game drawn from each, so a sample always spans the
    whole stage. The same seed gives the same sample. Games in the `exclude` lists are never drawn.
    """
    taken = {row["match_id"] for path in exclude for row in _read_rows(path)}
    rows = _read_rows(list_path)
    stages: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["status"] in PLAYABLE:
            stages[row["tournament"]].append(row)
    drawn: List[Dict[str, str]] = []
    counts: Dict[str, int] = {}
    for stage, games in stages.items():
        rng = random.Random(f"{seed}:{stage}")
        wanted = max(at_least, round(share * len(games)))
        free = sorted(
            (g for g in games if g["match_id"] not in taken),
            key=lambda g: (g["date"], g["source"], int(g["start_s"] or 0), g["match_id"]),
        )
        n = min(wanted, len(free))
        drawn += [free[rng.randrange(i * len(free) // n, (i + 1) * len(free) // n)] for i in range(n)]
        counts[stage] = n
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [f.name for f in fields(GameLink)])
        writer.writeheader()
        writer.writerows(drawn)
    return counts


def _read_rows(path: Path | str) -> List[Dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
