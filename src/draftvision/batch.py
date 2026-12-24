"""Resumable, disk-safe batch VOD runner for processing full tournament seasons (T-0154)."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from draftvision.pipeline import MatchAnalysisSummary, analyze_match
from draftvision.profiles import profiles_for_stage
from draftvision.video_slice import NoIndexError, fetch_slice, http_reader, remux

TABLE_NAMES: Tuple[str, ...] = (
    "vod_matches",
    "vod_players",
    "vod_hud_frames",
    "vod_events",
    "vod_player_postgame",
    "vod_spell_events",
    "vod_item_purchases",
    "vod_minimap_tracks",
)

DEFAULT_MIN_FREE_GB = 15.0
MAX_DOWNLOADED_VIDEOS_ON_DISK = 2
DEFAULT_RATE_LIMIT_MAX_RETRIES = 4
DEFAULT_RATE_LIMIT_BACKOFF_BASE_S = 30.0
DEFAULT_RATE_LIMIT_BACKOFF_MAX_S = 600.0
DEFAULT_DOWNLOAD_MAX_RETRIES = 3
DEFAULT_DOWNLOAD_BACKOFF_BASE_S = 5.0
DEFAULT_MAX_CONSECUTIVE_DOWNLOAD_FAILURES = 3
SLICE_LEAD_S = 300.0
SLICE_SLACK_S = 2400.0
SLICE_UNKNOWN_GAME_S = 2400.0
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RATE_LIMIT_RE = re.compile(
    r"(?:http\s+error\s+429|\b429\b|too\s+many\s+requests|sign\s+in\s+to\s+confirm|not\s+a\s+bot|rate[\s-]*limit)",
    re.IGNORECASE,
)
_TRANSIENT_DOWNLOAD_RE = re.compile(
    r"(?:more\s+expected|connection\s+reset|timed?\s*out|temporary\s+failure|eof\s+occurred|"
    r"incomplete\s+read|unable\s+to\s+download\s+video\s+data|broken\s+pipe|remote\s+end\s+closed|"
    r"http\s+error\s+(?:403|500|502|503|504)|fragment|giving\s+up\s+after)",
    re.IGNORECASE,
)


def is_rate_limit_error(err: BaseException | str) -> bool:
    """Return True if a download error indicates HTTP 429 or an anti-bot rate-limit check (T-0272)."""
    return bool(_RATE_LIMIT_RE.search(str(err)))


def is_transient_download_error(err: BaseException | str) -> bool:
    """Return True if a download error is a broken-off or transient network transfer failure (T-0272)."""
    text = str(err)
    return (not is_rate_limit_error(text)) and bool(_TRANSIENT_DOWNLOAD_RE.search(text))


@dataclass(frozen=True)
class BatchMatchEntry:
    match_id: str
    source: str
    profile: str = "auto"
    title: Optional[str] = None
    competition: Optional[str] = None
    region: Optional[str] = None
    season: Optional[str] = None
    start_s: Optional[float] = None  # where this game is linked inside a longer video (T-0334)
    next_start_s: Optional[float] = None
    duration_s: Optional[float] = None
    stage: Optional[str] = None  # tournament stage, which names the broadcast layout (T-0322)
    played_on: Optional[str] = None  # the day of the game, which rules out heroes released later (T-0338)

    @property
    def window(self) -> Optional[Tuple[float, float]]:
        return slice_window(self.start_s, self.next_start_s, self.duration_s) if self.start_s is not None else None


def slice_window(
    start_s: float, next_start_s: Optional[float], duration_s: Optional[float]
) -> Tuple[float, float]:
    """Return the `(from, to)` seconds of a longer video that hold one game (T-0334).

    Published start times fall anywhere in the draft, so the slice opens before it. The slack holds the rest of the
    draft, pauses and the end screens. A slice never reaches the next game's start time.
    """
    length = duration_s if duration_s is not None else SLICE_UNKNOWN_GAME_S
    end = start_s + length + SLICE_SLACK_S
    if next_start_s is not None:
        end = min(end, next_start_s)
    return (max(0.0, start_s - SLICE_LEAD_S), end)


@dataclass
class BatchGameResult:
    match_id: str
    source: str
    profile: str
    title: Optional[str]
    status: str  # "ok" | "failed" | "incomplete"
    error: Optional[str] = None
    db_path: Optional[str] = None
    elapsed_s: float = 0.0
    row_counts: Dict[str, int] = field(default_factory=dict)
    git_commit: Optional[str] = None
    git_dirty: Optional[int] = None
    vision_timeouts: int = 0
    unknown_layout: bool = False
    last_clock_s: Optional[float] = None

    def as_dict(self) -> Dict:
        return asdict(self)


@dataclass
class BatchRunSummary:
    total: int
    ok: int
    failed: int
    incomplete: int
    pending: int
    skipped_existing: int
    stopped_low_disk: bool
    free_gb: float
    elapsed_s: float
    rows_per_table: Dict[str, int]
    failed_games: List[Dict[str, Optional[str]]]
    out_dir: str
    stopped_rate_limit: bool = False
    stopped_network_down: bool = False
    stop_reason: Optional[str] = None
    commits: Dict[str, int] = field(default_factory=dict)
    vision_timeouts: int = 0
    unknown_layouts: Dict[str, List[str]] = field(default_factory=dict)  # stage -> games no profile could read
    # Stored games whose clock ends over 10 s away from the published length: [last clock, published length] (T-0335).
    wrong_length: Dict[str, List[float]] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return asdict(self)


def is_remote_url(source: str) -> bool:
    parsed = urlparse(source.strip())
    return parsed.scheme.lower() in ("http", "https")


def sanitize_match_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid empty match_id: {raw!r}")
    return cleaned


def _optional_seconds(raw: Optional[str]) -> Optional[float]:
    return float(raw) if raw else None


def load_match_list(list_path: Path | str) -> List[BatchMatchEntry]:
    """Load a batch match list from CSV, JSON, or JSONL."""
    path = Path(list_path)
    text = path.read_text(encoding="utf-8")
    raw_rows: List[Dict[str, object]] = []
    suffix = path.suffix.lower()

    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict) and isinstance(payload.get("matches"), list):
            raw_rows = [dict(r) for r in payload["matches"]]
        elif isinstance(payload, list):
            raw_rows = [dict(r) for r in payload]
        else:
            raise ValueError(f"Unsupported JSON match list structure in {path}")
    elif suffix in (".jsonl", ".ndjson"):
        for line in text.splitlines():
            s = line.strip()
            if s:
                raw_rows.append(dict(json.loads(s)))
    else:
        reader = csv.DictReader(line for line in text.splitlines() if line.strip())
        raw_rows = [dict(r) for r in reader]

    entries: List[BatchMatchEntry] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(raw_rows):
        norm = {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in row.items()}
        source = norm.get("source") or norm.get("url") or norm.get("video") or norm.get("vod") or ""
        if not source:
            raise ValueError(f"Row {idx + 1} in {path} is missing source/url/video")
        raw_id = norm.get("match_id") or norm.get("id") or f"match_{idx + 1:04d}"
        mid = sanitize_match_id(raw_id)
        if mid in seen_ids:
            raise ValueError(f"Duplicate match_id {mid!r} in {path}")
        seen_ids.add(mid)
        profile = norm.get("profile") or "auto"
        title = norm.get("title") or None
        competition = norm.get("competition") or None
        region = norm.get("region") or None
        season = norm.get("season") or None
        entries.append(
            BatchMatchEntry(
                match_id=mid,
                source=source,
                profile=profile,
                title=title,
                competition=competition,
                region=region,
                season=season,
                start_s=_optional_seconds(norm.get("start_s")),
                next_start_s=_optional_seconds(norm.get("next_start_s")),
                duration_s=_optional_seconds(norm.get("duration_s")),
                stage=norm.get("tournament") or None,
                played_on=norm.get("date") or None,
            )
        )
    return entries


def count_db_rows(db_path: Path) -> Dict[str, int]:
    """Count stored rows per core DraftVision table in a match SQLite DB."""
    counts = {t: 0 for t in TABLE_NAMES}
    if not db_path.exists() or db_path.stat().st_size == 0:
        return counts
    conn = sqlite3.connect(str(db_path))
    try:
        existing_tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for table in TABLE_NAMES:
            if table in existing_tables:
                counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()
    return counts


def _read_db_provenance(db_path: Path, match_id: str) -> Tuple[Optional[str], Optional[int]]:
    """Read `(git_commit, git_dirty)` from a finished match DB's `vod_matches` row (T-0273)."""
    if not db_path.exists() or db_path.stat().st_size == 0:
        return (None, None)
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(vod_matches)").fetchall()}
            if "git_commit" not in cols:
                return (None, None)
            if "git_dirty" in cols:
                row = conn.execute(
                    "SELECT git_commit, git_dirty FROM vod_matches WHERE match_id = ? LIMIT 1",
                    (match_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT git_commit, NULL FROM vod_matches WHERE match_id = ? LIMIT 1",
                    (match_id,),
                ).fetchone()
            if row is None:
                return (None, None)
            gc = str(row[0]) if row[0] else None
            gd = int(row[1]) if row[1] is not None else None
            return (gc, gd)
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return (None, None)


def _format_commit_key(git_commit: Optional[str], git_dirty: Optional[int]) -> str:
    if not git_commit:
        return "unknown"
    return f"{git_commit}-dirty" if git_dirty == 1 else git_commit


def _is_valid_finished_db(db_path: Path, match_id: str) -> bool:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT 1 FROM vod_matches WHERE match_id = ? LIMIT 1",
                (match_id,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return False


def _last_clock_s(db_path: Path) -> Optional[float]:
    """Return the highest game clock stored for live play, or None."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT MAX(game_clock_s) FROM vod_hud_frames WHERE is_valid = 1").fetchone()[0]
    finally:
        conn.close()


def _default_yt_dlp_bin() -> str:
    candidate = Path(sys.executable).parent / "yt-dlp"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("yt-dlp")
    return found or "yt-dlp"


def _yt_dlp_access_args(cookies_file: Optional[Path | str], cookies_from_browser: Optional[str]) -> List[str]:
    args = ["--no-playlist", "--js-runtimes", "node", "--remote-components", "ejs:github"]
    if cookies_file:
        args.extend(["--cookies", str(cookies_file)])
    elif cookies_from_browser:
        args.extend(["--cookies-from-browser", str(cookies_from_browser)])
    return args


def download_slice(
    url: str,
    downloads_dir: Path,
    match_id: str,
    window: Tuple[float, float],
    *,
    yt_dlp_bin: Optional[str] = None,
    cookies_file: Optional[Path | str] = None,
    cookies_from_browser: Optional[str] = None,
) -> Tuple[Path, float]:
    """Download `window` seconds of an online video; return the file and the second it starts at (T-0334)."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    cmd = [yt_dlp_bin or _default_yt_dlp_bin(), *_yt_dlp_access_args(cookies_file, cookies_from_browser)]
    # Without an indexed MP4 the second choice is described instead, and falls through to the slow route below.
    cmd += ["-f", "bestvideo[vcodec^=avc1][height<=1080][protocol=https][ext=mp4]/bestvideo[height<=1080]", "-J", url]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp exited {proc.returncode}: {' | '.join(proc.stderr.strip().splitlines()[-3:])}")
    info = json.loads(proc.stdout)
    out = downloads_dir / f"{match_id}.mp4"
    raw = downloads_dir / f"{match_id}.raw.part"
    # The site refuses a file that is asked for sooner than this.
    time.sleep(max(0.0, float(info.get("available_at") or 0) - time.time()))
    try:
        starts_at = fetch_slice(http_reader(info["url"], info["http_headers"]), window, raw)
        remux(raw, out)
        return out, starts_at
    except NoIndexError:
        path = download_video_yt_dlp(
            url,
            downloads_dir,
            match_id,
            yt_dlp_bin=yt_dlp_bin,
            cookies_file=cookies_file,
            cookies_from_browser=cookies_from_browser,
            window=window,
        )
        return path, window[0]
    finally:
        raw.unlink(missing_ok=True)


def download_video_yt_dlp(
    url: str,
    downloads_dir: Path,
    match_id: str,
    *,
    yt_dlp_bin: Optional[str] = None,
    cookies_file: Optional[Path | str] = None,
    cookies_from_browser: Optional[str] = None,
    timeout_s: int = 1800,
    window: Optional[Tuple[float, float]] = None,
) -> Path:
    """Download one video, or only `window` seconds of it, via yt-dlp (H.264 1080p preferred, opt-in cookies only)."""
    downloads_dir.mkdir(parents=True, exist_ok=True)
    exe = yt_dlp_bin or _default_yt_dlp_bin()
    out_template = str(downloads_dir / f"{match_id}.%(ext)s")
    cmd = [
        exe,
        *_yt_dlp_access_args(cookies_file, cookies_from_browser),
        "--continue",
        "--retries",
        "5",
        "--fragment-retries",
        "5",
    ]
    if window is not None:
        cmd.extend(["--download-sections", f"*{window[0]:.0f}-{window[1]:.0f}"])
    cmd.extend(
        [
            "-f",
            "bestvideo[vcodec^=avc1][height<=1080]/bestvideo[height<=1080]",
            "-o",
            out_template,
            url,
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError(f"yt-dlp exited {proc.returncode}: {' | '.join(err_tail)}")

    matches = sorted(
        p
        for p in downloads_dir.glob(f"{match_id}.*")
        if p.is_file() and not p.name.endswith((".part", ".ytdl", ".tmp"))
    )
    if not matches:
        raise RuntimeError(f"yt-dlp succeeded but no output video found for {match_id}")
    return matches[0]


def _cleanup_download_files(downloads_dir: Path, match_id: str) -> int:
    """Delete downloaded video and partial sidecars for `match_id` strictly inside `downloads_dir`."""
    removed = 0
    if not downloads_dir.exists():
        return 0
    root_resolved = downloads_dir.resolve()
    for p in list(downloads_dir.glob(f"{match_id}.*")):
        try:
            if p.is_file() and p.resolve().parent == root_resolved:
                p.unlink(missing_ok=True)
                removed += 1
        except OSError:
            pass
    return removed


def _list_downloaded_videos(downloads_dir: Path) -> List[Path]:
    if not downloads_dir.exists():
        return []
    return sorted(
        p
        for p in downloads_dir.iterdir()
        if p.is_file() and not p.name.endswith((".part", ".ytdl", ".tmp"))
    )


def _atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_manifest(manifest_path: Path) -> Dict[str, Dict]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        games = data.get("games") if isinstance(data, dict) else None
        if isinstance(games, dict):
            return {str(k): dict(v) for k, v in games.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def _build_summary(
    entries: Sequence[BatchMatchEntry],
    manifest: Dict[str, Dict],
    *,
    out_dir: Path,
    skipped_existing: int,
    stopped_low_disk: bool,
    stopped_rate_limit: bool,
    stopped_network_down: bool,
    stop_reason: Optional[str],
    free_gb: float,
    elapsed_s: float,
) -> BatchRunSummary:
    ok = failed = incomplete = pending = 0
    rows_per_table = {t: 0 for t in TABLE_NAMES}
    failed_games: List[Dict[str, Optional[str]]] = []
    commits: Dict[str, int] = {}
    total_vision_timeouts = 0
    unknown_layouts: Dict[str, List[str]] = {}
    wrong_length: Dict[str, List[float]] = {}

    for entry in entries:
        rec = manifest.get(entry.match_id)
        if not rec or str(rec.get("status") or "") == "pending":
            pending += 1
            continue
        total_vision_timeouts += int(rec.get("vision_timeouts") or 0)
        if rec.get("unknown_layout"):
            unknown_layouts.setdefault(entry.stage or "unknown stage", []).append(entry.match_id)
        st = str(rec.get("status") or "")
        if st == "ok":
            ok += 1
            last_clock_s = rec.get("last_clock_s")
            if entry.duration_s and last_clock_s is not None and abs(last_clock_s - entry.duration_s) > 10.0:
                wrong_length[entry.match_id] = [last_clock_s, entry.duration_s]
            rc = rec.get("row_counts") or {}
            for t in TABLE_NAMES:
                rows_per_table[t] += int(rc.get(t, 0))
            ck = _format_commit_key(
                rec.get("git_commit"),
                int(rec["git_dirty"]) if rec.get("git_dirty") is not None else None,
            )
            commits[ck] = commits.get(ck, 0) + 1
        elif st == "incomplete":
            incomplete += 1
            failed_games.append(
                {"match_id": entry.match_id, "status": "incomplete", "error": rec.get("error")}
            )
        else:
            failed += 1
            failed_games.append(
                {"match_id": entry.match_id, "status": st or "failed", "error": rec.get("error")}
            )

    return BatchRunSummary(
        total=len(entries),
        ok=ok,
        failed=failed,
        incomplete=incomplete,
        pending=pending,
        skipped_existing=skipped_existing,
        stopped_low_disk=stopped_low_disk,
        stopped_rate_limit=stopped_rate_limit,
        stopped_network_down=stopped_network_down,
        stop_reason=stop_reason,
        free_gb=round(free_gb, 2),
        elapsed_s=round(elapsed_s, 2),
        rows_per_table=rows_per_table,
        failed_games=failed_games,
        out_dir=str(out_dir),
        commits=dict(sorted(commits.items())),
        vision_timeouts=total_vision_timeouts,
        unknown_layouts=unknown_layouts,
        wrong_length=wrong_length,
    )


def _is_download_failure_record(rec: Dict) -> bool:
    return str(rec.get("status") or "") == "failed" and str(rec.get("error") or "").startswith("download_error:")


def run_batch(
    list_path: Path | str,
    out_dir: Path | str,
    *,
    fps: float = 0.25,
    profiles_dir: Path | str = "profiles",
    catalog_path: Path | str = "data/catalog/catalog.json",
    heroes_dir: Path | str = "data/assets/heroes",
    spells_dir: Path | str = "data/assets/spells",
    items_dir: Path | str = "data/assets/items",
    keep_videos: bool = False,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    max_videos_on_disk: int = MAX_DOWNLOADED_VIDEOS_ON_DISK,
    retry_failed: bool = False,
    prefetch: bool = False,
    yt_dlp_bin: Optional[str] = None,
    cookies_file: Optional[Path | str] = None,
    cookies_from_browser: Optional[str] = None,
    rate_limit_max_retries: int = DEFAULT_RATE_LIMIT_MAX_RETRIES,
    rate_limit_backoff_base_s: float = DEFAULT_RATE_LIMIT_BACKOFF_BASE_S,
    rate_limit_backoff_max_s: float = DEFAULT_RATE_LIMIT_BACKOFF_MAX_S,
    download_max_retries: int = DEFAULT_DOWNLOAD_MAX_RETRIES,
    download_backoff_base_s: float = DEFAULT_DOWNLOAD_BACKOFF_BASE_S,
    max_consecutive_download_failures: int = DEFAULT_MAX_CONSECUTIVE_DOWNLOAD_FAILURES,
    sleep_fn: Optional[Callable[[float], None]] = None,
    runner_fn: Optional[Callable[..., MatchAnalysisSummary]] = None,
    downloader_fn: Optional[Callable[[str, Path, str], Path]] = None,
    slice_downloader_fn: Optional[Callable[[str, Path, str, Tuple[float, float]], Tuple[Path, float]]] = None,
    free_bytes_fn: Optional[Callable[[Path], int]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> BatchRunSummary:
    """Process a match list sequentially with atomic DB writes, rate-limit backoff, resumability, and disk safety."""
    t0 = time.perf_counter()
    entries = load_match_list(list_path)
    out_root = Path(out_dir)
    dbs_dir = out_root / "dbs"
    downloads_dir = out_root / "downloads"
    dbs_dir.mkdir(parents=True, exist_ok=True)
    downloads_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_root / "manifest.json"
    summary_path = out_root / "summary.json"
    manifest = _load_manifest(manifest_path)

    # Clean stale partial DB temp files left behind by an interrupted previous run.
    for stale_tmp in dbs_dir.glob(".*.db.tmp*"):
        stale_tmp.unlink(missing_ok=True)

    analyze_fn = runner_fn or analyze_match
    dl_fn = downloader_fn or (
        lambda url, ddir, mid: download_video_yt_dlp(
            url,
            ddir,
            mid,
            yt_dlp_bin=yt_dlp_bin,
            cookies_file=cookies_file,
            cookies_from_browser=cookies_from_browser,
        )
    )

    slice_fn = slice_downloader_fn or (
        lambda url, ddir, mid, window: download_slice(
            url,
            ddir,
            mid,
            window,
            yt_dlp_bin=yt_dlp_bin,
            cookies_file=cookies_file,
            cookies_from_browser=cookies_from_browser,
        )
    )

    def _fetch(entry: BatchMatchEntry) -> Tuple[Path, Optional[float]]:
        """Return the downloaded file and, for a slice, the second of the broadcast it starts at."""
        if entry.window is None:
            return Path(dl_fn(entry.source, downloads_dir, entry.match_id)), None
        return slice_fn(entry.source, downloads_dir, entry.match_id, entry.window)

    disk_free_fn = free_bytes_fn or (lambda p: int(shutil.disk_usage(p).free))
    wait_fn = sleep_fn or time.sleep

    min_free_bytes = int(max(0.0, float(min_free_gb)) * (1024**3))
    max_vids = max(1, int(max_videos_on_disk))
    rl_retries = max(0, int(rate_limit_max_retries))
    dl_retries = max(0, int(download_max_retries))
    max_consec_dl_fails = max(0, int(max_consecutive_download_failures))

    # Reconcile manifest against actual DB files on disk: any "ok" entry without a valid DB is redone,
    # and backfill git_commit/git_dirty from existing DBs when missing from manifest (T-0273).
    for entry in entries:
        rec = manifest.get(entry.match_id)
        if rec and rec.get("status") == "ok":
            db_file = dbs_dir / f"{entry.match_id}.db"
            if not _is_valid_finished_db(db_file, entry.match_id):
                manifest.pop(entry.match_id, None)
            elif "git_commit" not in rec or rec.get("git_commit") is None:
                db_gc, db_gd = _read_db_provenance(db_file, entry.match_id)
                if db_gc is not None:
                    rec["git_commit"] = db_gc
                    rec["git_dirty"] = db_gd

    skipped_existing = 0
    stopped_low_disk = False
    stopped_rate_limit = False
    stopped_network_down = False
    stop_reason: Optional[str] = None
    consecutive_download_failures = 0

    def _persist_state() -> BatchRunSummary:
        free_gb_now = disk_free_fn(downloads_dir) / (1024**3)
        summary = _build_summary(
            entries,
            manifest,
            out_dir=out_root,
            skipped_existing=skipped_existing,
            stopped_low_disk=stopped_low_disk,
            stopped_rate_limit=stopped_rate_limit,
            stopped_network_down=stopped_network_down,
            stop_reason=stop_reason,
            free_gb=free_gb_now,
            elapsed_s=time.perf_counter() - t0,
        )
        _atomic_write_json(manifest_path, {"games": manifest})
        _atomic_write_json(summary_path, summary.as_dict())
        return summary

    def _should_skip(entry: BatchMatchEntry) -> bool:
        rec = manifest.get(entry.match_id)
        if rec is None:
            return False
        st = str(rec.get("status") or "")
        if st == "ok":
            return True
        if st == "pending":
            return False
        # Always pick up previous download failures on resume; skip non-download analysis failures unless retry_failed=True.
        if _is_download_failure_record(rec):
            return False
        if not retry_failed and st in ("failed", "incomplete"):
            return True
        return False

    todo_entries: List[BatchMatchEntry] = []
    for entry in entries:
        if _should_skip(entry):
            skipped_existing += 1
        else:
            todo_entries.append(entry)

    known_match_ids = {e.match_id for e in entries}

    # Clean leftover downloads from any crashed previous run of this batch (never unrelated files).
    if not keep_videos:
        for mid in known_match_ids:
            _cleanup_download_files(downloads_dir, mid)

    prefetch_pool = ThreadPoolExecutor(max_workers=1) if (prefetch and not keep_videos and max_vids >= 2) else None
    prefetched: Dict[str, Future] = {}

    def _maybe_start_prefetch(next_entry: BatchMatchEntry) -> None:
        if prefetch_pool is None or not is_remote_url(next_entry.source):
            return
        if next_entry.match_id in prefetched:
            return
        # Never exceed max_videos_on_disk (at most 1 current + 1 prefetched = 2) and obey min_free_bytes.
        if len(_list_downloaded_videos(downloads_dir)) + len(prefetched) >= max_vids:
            return
        if disk_free_fn(downloads_dir) < min_free_bytes:
            return
        prefetched[next_entry.match_id] = prefetch_pool.submit(_fetch, next_entry)

    def _download_with_backoff(
        entry: BatchMatchEntry,
        *,
        idx: int,
        total_todo: int,
        initial_exc: Optional[Exception] = None,
    ) -> Tuple[Optional[Tuple[Path, Optional[float]]], Optional[Exception], bool]:
        """Download `entry` with growing backoff on 429/bot checks and resume/retry on broken transfers (T-0272).

        Returns `(download, final_exc, hit_rate_limit_stop)`:
        - On success: `(what _fetch returned, None, False)`.
        - On exhausted rate-limit/bot-check retries: `(None, last_exc, True)` — caller leaves match pending & stops.
        - On permanent non-rate-limit download failure: `(None, last_exc, False)`.
        """
        rl_attempt = 0
        dl_attempt = 0
        pending_exc = initial_exc
        while True:
            if pending_exc is None:
                try:
                    return (_fetch(entry), None, False)
                except Exception as exc:
                    pending_exc = exc

            cur_exc = pending_exc
            pending_exc = None
            if is_rate_limit_error(cur_exc):
                if rl_attempt >= rl_retries:
                    return (None, cur_exc, True)
                delay = min(float(rate_limit_backoff_max_s), float(rate_limit_backoff_base_s) * (2**rl_attempt))
                rl_attempt += 1
                if on_progress:
                    on_progress(
                        f"[{idx}/{total_todo}] RATE-LIMIT {entry.match_id}: waiting {delay:.1f}s before retry "
                        f"({rl_attempt}/{rl_retries})..."
                    )
                wait_fn(delay)
                continue

            if is_transient_download_error(cur_exc) and dl_attempt < dl_retries:
                delay = min(60.0, float(download_backoff_base_s) * (2**dl_attempt))
                dl_attempt += 1
                if on_progress:
                    on_progress(
                        f"[{idx}/{total_todo}] RETRY download {entry.match_id} after interrupted transfer "
                        f"({dl_attempt}/{dl_retries}, waiting {delay:.1f}s)..."
                    )
                wait_fn(delay)
                continue

            return (None, cur_exc, False)

    try:
        for pos, entry in enumerate(todo_entries):
            idx = pos + 1
            total_todo = len(todo_entries)
            game_t0 = time.perf_counter()
            final_db = dbs_dir / f"{entry.match_id}.db"
            tmp_db = dbs_dir / f".{entry.match_id}.db.tmp"
            tmp_db.unlink(missing_ok=True)
            for wal_ext in ("-wal", "-shm"):
                Path(f"{tmp_db}{wal_ext}").unlink(missing_ok=True)

            download: Optional[Tuple[Path, Optional[float]]] = None
            downloaded_path: Optional[Path] = None
            slice_start_s: Optional[float] = None
            vod_path: Optional[str] = None
            remote = is_remote_url(entry.source)

            if remote:
                dl_exc: Optional[Exception] = None
                hit_rl_stop = False
                fut = prefetched.pop(entry.match_id, None)
                if fut is not None:
                    try:
                        download = fut.result()
                    except Exception as exc:
                        # Retry rate-limit or broken-off prefetch cleanly before deciding to stop/fail.
                        download, dl_exc, hit_rl_stop = _download_with_backoff(
                            entry, idx=idx, total_todo=total_todo, initial_exc=exc
                        )
                else:
                    if keep_videos:
                        existing_vids = _list_downloaded_videos(downloads_dir)
                        if len(existing_vids) >= max_vids:
                            for old in existing_vids[: len(existing_vids) - max_vids + 1]:
                                old.unlink(missing_ok=True)
                    else:
                        for mid in known_match_ids:
                            if mid not in prefetched and mid != entry.match_id:
                                _cleanup_download_files(downloads_dir, mid)

                    free_now = disk_free_fn(downloads_dir)
                    if free_now < min_free_bytes:
                        stopped_low_disk = True
                        stop_reason = (
                            f"Low free disk space ({free_now / (1024**3):.2f} GB < {min_free_gb:.1f} GB) "
                            f"before downloading {entry.match_id}"
                        )
                        if on_progress:
                            on_progress(f"[STOP] {stop_reason}; exiting cleanly (resumable).")
                        break

                    if on_progress:
                        on_progress(
                            f"[{idx}/{total_todo}] Downloading {entry.match_id} ({entry.title or entry.source})..."
                        )
                    download, dl_exc, hit_rl_stop = _download_with_backoff(
                        entry, idx=idx, total_todo=total_todo
                    )

                if hit_rl_stop:
                    _cleanup_download_files(downloads_dir, entry.match_id)
                    # Leave this entry and all remaining entries pending (never failed for a rate limit).
                    manifest.pop(entry.match_id, None)
                    stopped_rate_limit = True
                    stop_reason = (
                        f"Rate-limit / anti-bot check persisted after {rl_retries} retries on "
                        f"{entry.match_id}: {dl_exc}"
                    )
                    if on_progress:
                        on_progress(
                            f"[STOP] {stop_reason}. Leaving {entry.match_id} and remaining videos pending "
                            f"(re-run later or pass --cookies / --cookies-from-browser explicitly)."
                        )
                    _persist_state()
                    break

                if dl_exc is not None or download is None:
                    _cleanup_download_files(downloads_dir, entry.match_id)
                    manifest[entry.match_id] = BatchGameResult(
                        match_id=entry.match_id,
                        source=entry.source,
                        profile=entry.profile,
                        title=entry.title,
                        status="failed",
                        error=f"download_error: {type(dl_exc).__name__}: {dl_exc}",
                        db_path=None,
                        elapsed_s=round(time.perf_counter() - game_t0, 2),
                    ).as_dict()
                    consecutive_download_failures += 1
                    if on_progress:
                        on_progress(f"[{idx}/{total_todo}] FAILED download {entry.match_id}: {dl_exc}")
                    if max_consec_dl_fails > 0 and consecutive_download_failures >= max_consec_dl_fails:
                        stopped_network_down = True
                        stop_reason = (
                            f"Network looks down after {consecutive_download_failures} consecutive download "
                            f"failures (last on {entry.match_id}: {dl_exc})"
                        )
                        if on_progress:
                            on_progress(
                                f"[STOP] {stop_reason}. Leaving remaining videos pending "
                                f"(re-run when network recovers)."
                            )
                        _persist_state()
                        break
                    _persist_state()
                    continue

                consecutive_download_failures = 0
                downloaded_path, slice_start_s = download
                vod_path = str(downloaded_path)
            else:
                vod_path = entry.source

            # Overlap download of the single next game while this game analyzes (strictly <= 2 videos on disk).
            if pos + 1 < total_todo:
                _maybe_start_prefetch(todo_entries[pos + 1])

            # A downloaded slice starts at 0; a local file holds the whole broadcast and is read from the window on.
            extra_args: Dict[str, Any] = {}
            if entry.duration_s is not None:
                extra_args["published_length_s"] = entry.duration_s
            if entry.played_on is not None:
                extra_args["played_on"] = entry.played_on
            if entry.window is not None and entry.start_s is not None:
                w0, w1 = entry.window
                extra_args |= (
                    {"source_start_s": slice_start_s, "linked_at_s": entry.start_s - slice_start_s}
                    if slice_start_s is not None
                    else {"start_s": w0, "duration_s": w1 - w0, "linked_at_s": entry.start_s}
                )

            profile = entry.profile
            if profile == "auto" and entry.stage is not None:
                of_stage = [str(path) for path in profiles_for_stage(profiles_dir, entry.stage)]
                if len(of_stage) == 1:
                    profile = of_stage[0]
                elif of_stage:
                    extra_args["auto_profiles"] = of_stage

            try:
                if on_progress:
                    on_progress(f"[{idx}/{total_todo}] Analyzing {entry.match_id} (profile={profile}, fps={fps})...")
                summary = analyze_fn(
                    vod_path,
                    profile_path=profile,
                    profiles_dir=profiles_dir,
                    db_path=tmp_db,
                    match_id=entry.match_id,
                    fps=fps,
                    catalog_path=catalog_path,
                    heroes_dir=heroes_dir,
                    spells_dir=spells_dir,
                    items_dir=items_dir,
                    competition=entry.competition,
                    region=entry.region,
                    season=entry.season,
                    title=entry.title,
                    source_url=entry.source if remote else None,
                    **extra_args,
                )
                if summary.incomplete:
                    tmp_db.unlink(missing_ok=True)
                    manifest[entry.match_id] = BatchGameResult(
                        match_id=entry.match_id,
                        source=entry.source,
                        profile=summary.profile or entry.profile,
                        title=entry.title,
                        status="incomplete",
                        error=summary.error or "incomplete run",
                        db_path=None,
                        elapsed_s=round(time.perf_counter() - game_t0, 2),
                        vision_timeouts=int(getattr(summary, "vision_timeouts", 0)),
                    ).as_dict()
                    if on_progress:
                        on_progress(f"[{idx}/{total_todo}] INCOMPLETE {entry.match_id}: {summary.error}")
                elif summary.error is not None:
                    tmp_db.unlink(missing_ok=True)
                    manifest[entry.match_id] = BatchGameResult(
                        match_id=entry.match_id,
                        source=entry.source,
                        profile=summary.profile or entry.profile,
                        title=entry.title,
                        status="failed",
                        error=summary.error,
                        db_path=None,
                        elapsed_s=round(time.perf_counter() - game_t0, 2),
                        vision_timeouts=int(getattr(summary, "vision_timeouts", 0)),
                        unknown_layout=summary.unknown_layout,
                    ).as_dict()
                    if on_progress:
                        what = "UNKNOWN LAYOUT" if summary.unknown_layout else "FAILED"
                        on_progress(f"[{idx}/{total_todo}] {what} {entry.match_id}: {summary.error}")
                else:
                    if not _is_valid_finished_db(tmp_db, entry.match_id):
                        tmp_db.unlink(missing_ok=True)
                        manifest[entry.match_id] = BatchGameResult(
                            match_id=entry.match_id,
                            source=entry.source,
                            profile=summary.profile or entry.profile,
                            title=entry.title,
                            status="failed",
                            error="analyze_match completed without writing a vod_matches row",
                            db_path=None,
                            elapsed_s=round(time.perf_counter() - game_t0, 2),
                        ).as_dict()
                    else:
                        os.replace(tmp_db, final_db)
                        for wal_ext in ("-wal", "-shm"):
                            Path(f"{tmp_db}{wal_ext}").unlink(missing_ok=True)
                        rc = count_db_rows(final_db)
                        db_gc, db_gd = _read_db_provenance(final_db, entry.match_id)
                        eff_gc = db_gc if db_gc is not None else summary.git_commit
                        eff_gd = db_gd if db_gc is not None else summary.git_dirty
                        manifest[entry.match_id] = BatchGameResult(
                            match_id=entry.match_id,
                            source=entry.source,
                            profile=summary.profile or entry.profile,
                            title=entry.title,
                            status="ok",
                            error=None,
                            db_path=str(final_db),
                            elapsed_s=round(time.perf_counter() - game_t0, 2),
                            row_counts=rc,
                            git_commit=eff_gc,
                            git_dirty=eff_gd,
                            vision_timeouts=int(getattr(summary, "vision_timeouts", 0)),
                            last_clock_s=_last_clock_s(final_db),
                        ).as_dict()
                        if on_progress:
                            on_progress(
                                f"[{idx}/{total_todo}] OK {entry.match_id} "
                                f"({time.perf_counter() - game_t0:.1f}s, players={rc['vod_players']}, "
                                f"hud={rc['vod_hud_frames']}, pg={rc['vod_player_postgame']})"
                            )
            except Exception as exc:
                tmp_db.unlink(missing_ok=True)
                manifest[entry.match_id] = BatchGameResult(
                    match_id=entry.match_id,
                    source=entry.source,
                    profile=entry.profile,
                    title=entry.title,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    db_path=None,
                    elapsed_s=round(time.perf_counter() - game_t0, 2),
                ).as_dict()
                if on_progress:
                    on_progress(f"[{idx}/{total_todo}] ERROR {entry.match_id}: {exc}")
            finally:
                # Always clean temporary downloaded videos unless explicitly requested via --keep-videos.
                if remote and not keep_videos:
                    _cleanup_download_files(downloads_dir, entry.match_id)
                    if downloaded_path is not None and downloaded_path.exists():
                        try:
                            if downloaded_path.resolve().parent == downloads_dir.resolve():
                                downloaded_path.unlink(missing_ok=True)
                        except OSError:
                            pass

            _persist_state()
    finally:
        if prefetch_pool is not None:
            prefetched_ids = list(prefetched.keys())
            for _mid, fut in list(prefetched.items()):
                fut.cancel()
            prefetch_pool.shutdown(wait=True)
            if not keep_videos:
                for mid in prefetched_ids:
                    _cleanup_download_files(downloads_dir, mid)

    return _persist_state()
