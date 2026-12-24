"""DraftVision command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import cv2

from draftvision.accuracy import evaluate_accuracy_dir, format_accuracy_table
from draftvision.batch import (
    DEFAULT_MAX_CONSECUTIVE_DOWNLOAD_FAILURES,
    DEFAULT_MIN_FREE_GB,
    run_batch,
)
from draftvision.bridge import export_to_vod_db
from draftvision.calibrate import calibrate_vod
from draftvision.catalog.sync import sync_catalog
from draftvision.detectors.items import (
    ItemCatalogIndex,
    ItemTemplateMatcher,
    MatchItemToastDetector,
    save_item_purchases_to_db,
)
from draftvision.detectors.minimap import (
    MinimapHeroTracker,
    compute_spatial_analytics,
    save_minimap_tracks_to_db,
)
from draftvision.detectors.spells import (
    MatchSpellTracker,
    SpellTemplateMatcher,
    save_spell_events_to_db,
)
from draftvision.eval import evaluate_match_from_file
from draftvision.events import VodEvent, extract_core_events, rebuild_derived_events, save_events_to_db
from draftvision.hud_slots import (
    HudSlotMap,
    load_draft_players_from_db,
    merge_hud_slot_mapping,
)
from draftvision.ocr.draft import HeroResolver, PortraitTemplateMatcher, parse_draft_frame, save_draft_to_db
from draftvision.ocr.engines import RapidOCREngine, parse_game_clock
from draftvision.ocr.hud import HUDReader, ensure_match_row, save_hud_frames_to_db
from draftvision.ocr.postgame import parse_postgame_frame, save_postgame_to_db
from draftvision.ocr.smoother import smooth_hud_series
from draftvision.pipeline import analyze_match
from draftvision.profiles import (
    detect_profile_from_frame,
    load_profile,
    load_profile_registry,
    region_season_undetermined,
)
from draftvision.qa import render_qa_video
from draftvision.scene import SceneStateMachine, observe_frame
from draftvision.schema import TABLE_NAMES, open_db
from draftvision.video import stream_frames


def _parse_timestamps(raw: str) -> List[float]:
    values: List[float] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if ":" in token:
            pieces = [float(p) for p in token.split(":")]
            if len(pieces) == 2:
                values.append(pieces[0] * 60.0 + pieces[1])
            elif len(pieces) == 3:
                values.append(pieces[0] * 3600.0 + pieces[1] * 60.0 + pieces[2])
            else:
                raise ValueError(f"Invalid timestamp {token!r}")
        else:
            values.append(float(token))
    if not values:
        raise ValueError("At least one timestamp is required")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="draftvision", description="MLBB tournament VOD analytics CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_db = sub.add_parser("init-db", help="Initialize an 8-table ADR-0007 SQLite database")
    p_db.add_argument("--db", default="data/draftvision.db", help="SQLite database path")

    p_sync = sub.add_parser("sync-assets", help="Sync heroes, 152 items, 12 spells, and 26 emblems from Rone Arena")
    p_sync.add_argument("--out", default="data/catalog", help="Catalog JSON output directory")
    p_sync.add_argument("--assets-dir", default="data/assets", help="Local gitignored icon directory")
    p_sync.add_argument("--no-icons", action="store_true", help="Skip downloading PNG icons")
    p_sync.add_argument("--force", action="store_true", help="Redownload icons that already exist")

    p_cal = sub.add_parser("calibrate", help="Extract keyframes and render numbered ROI calibration sheets")
    p_cal.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_cal.add_argument("--profile", required=True, help="YAML layout profile path")
    p_cal.add_argument("--out", default="outputs/calibrate", help="Output directory for calibration PNGs")
    p_cal.add_argument(
        "--timestamps",
        default="300",
        help="Comma-separated seconds or MM:SS / HH:MM:SS timestamps (e.g. 180,05:00,12:30)",
    )

    p_scan = sub.add_parser("scan-scenes", help="Stream frames via VideoToolbox and classify broadcast scenes")
    p_scan.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_scan.add_argument("--profile", required=True, help="YAML layout profile path")
    p_scan.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate in Hz")
    p_scan.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_scan.add_argument("--duration", type=float, default=10.0, help="Window duration in seconds")

    p_draft = sub.add_parser("ocr-draft", help="Extract Draft teams, 10 IGNs, 10 picks, and 10 bans from a 1080p frame")
    p_draft.add_argument("--image", required=True, help="Path to 1080p draft PNG/JPG")
    p_draft.add_argument("--profile", required=True, help="YAML layout profile path")
    p_draft.add_argument("--catalog", default="data/catalog/catalog.json", help="Synced catalog.json path")
    p_draft.add_argument("--heroes-dir", default="data/assets/heroes", help="Synced hero portrait directory")
    p_draft.add_argument("--db", default=None, help="Optional SQLite DB path to persist draft")
    p_draft.add_argument("--match-id", default=None, help="Match ID when persisting to --db")
    p_draft.add_argument("--vod-time", type=float, default=0.0, help="VOD timestamp in seconds when persisting to --db")

    p_pg = sub.add_parser("ocr-postgame", help="Extract Post-Game 5v5 stats from a 1080p frame")
    p_pg.add_argument("--image", required=True, help="Path to 1080p post-game PNG/JPG")
    p_pg.add_argument("--profile", required=True, help="YAML layout profile path")
    p_pg.add_argument("--catalog", default="data/catalog/catalog.json", help="Synced catalog.json path")
    p_pg.add_argument("--hud-blue-kills", type=int, default=None, help="Final HUD blue kills for reconciliation")
    p_pg.add_argument("--hud-red-kills", type=int, default=None, help="Final HUD red kills for reconciliation")
    p_pg.add_argument("--hud-blue-gold", type=int, default=None, help="Final HUD blue gold for reconciliation")
    p_pg.add_argument("--hud-red-gold", type=int, default=None, help="Final HUD red gold for reconciliation")
    p_pg.add_argument("--db", default=None, help="Optional SQLite DB to read final HUD row and/or persist postgame")
    p_pg.add_argument("--match-id", default=None, help="Match ID when reading HUD / persisting to --db")

    p_det = sub.add_parser("detect-profile", help="Auto-detect matching competition/region overlay profile from a frame")
    p_det.add_argument("--image", required=True, help="Path to 1080p in-game PNG/JPG")
    p_det.add_argument("--profiles-dir", default="profiles", help="Directory of YAML broadcast profiles")
    p_det.add_argument("--competition", default=None, help="Optional competition hint (e.g. MPL, M-Series)")
    p_det.add_argument("--region", default=None, help="Optional region hint (e.g. ID, PH, GLOBAL)")
    p_det.add_argument("--season", default=None, help="Optional season hint (e.g. S16, M6)")
    p_det.add_argument("--title", default=None, help="Optional VOD title hint")

    p_hud = sub.add_parser("analyze-hud", help="Run 3-tier HUD OCR, temporal smoother, and core event extraction")
    p_hud.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_hud.add_argument("--profile", required=True, help="YAML layout profile path")
    p_hud.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate in Hz")
    p_hud.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_hud.add_argument("--duration", type=float, default=None, help="Optional window duration in seconds (default: full VOD)")
    p_hud.add_argument("--db", default=None, help="Optional SQLite DB path to persist HUD frames and events")
    p_hud.add_argument("--match-id", default=None, help="Match ID when persisting to --db")

    p_sp = sub.add_parser("analyze-spells", help="Track 10-player battle spell and ultimate cooldown events")
    p_sp.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_sp.add_argument("--profile", required=True, help="YAML layout profile path")
    p_sp.add_argument("--spells-dir", default="data/assets/spells", help="Synced battle spell icon directory")
    p_sp.add_argument("--pyt-mode", default="unknown", choices=["unknown", "scaling", "flat_15"], help="PYT CDR rule")
    p_sp.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate in Hz")
    p_sp.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_sp.add_argument("--duration", type=float, default=None, help="Optional window duration in seconds (default: full VOD)")
    p_sp.add_argument("--db", default=None, help="Optional SQLite DB path to persist spell events")
    p_sp.add_argument("--match-id", default=None, help="Match ID when persisting to --db")

    p_it = sub.add_parser("analyze-items", help="Detect 10-player floating item-completion toasts on live VODs")
    p_it.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_it.add_argument("--profile", required=True, help="YAML layout profile path")
    p_it.add_argument("--catalog", default="data/catalog/catalog.json", help="Synced catalog.json path")
    p_it.add_argument("--items-dir", default="data/assets/items", help="Synced item icons directory")
    p_it.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate in Hz")
    p_it.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_it.add_argument("--duration", type=float, default=None, help="Optional window duration in seconds (default: full VOD)")
    p_it.add_argument("--db", default=None, help="Optional SQLite DB path to persist item purchases")
    p_it.add_argument("--match-id", default=None, help="Match ID when persisting to --db")

    p_mm = sub.add_parser("analyze-minimap", help="Track 10 drafted heroes on minimap and watch all 18 turrets")
    p_mm.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_mm.add_argument("--profile", required=True, help="YAML layout profile path")
    p_mm.add_argument("--blue-heroes", default="", help="Optional comma-separated 5 Blue heroes")
    p_mm.add_argument("--red-heroes", default="", help="Optional comma-separated 5 Red heroes")
    p_mm.add_argument("--heroes-dir", default="data/assets/heroes", help="Synced hero portraits directory")
    p_mm.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate in Hz")
    p_mm.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_mm.add_argument("--duration", type=float, default=None, help="Optional window duration in seconds (default: full VOD)")
    p_mm.add_argument("--db", default=None, help="Optional SQLite DB path to persist minimap tracks and turret events")
    p_mm.add_argument("--match-id", default=None, help="Match ID when persisting to --db")

    p_am = sub.add_parser("analyze-match", help="Single-pass full match analysis (profile, draft, HUD, spells, items, minimap)")
    p_am.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_am.add_argument("--profile", default="auto", help="YAML layout profile path or 'auto'")
    p_am.add_argument("--profiles-dir", default="profiles", help="Directory of YAML profiles when --profile=auto")
    p_am.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate in Hz")
    p_am.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_am.add_argument("--duration", type=float, default=None, help="Optional window duration in seconds (default: full VOD)")
    p_am.add_argument("--db", default=None, help="Optional SQLite DB path to persist all match tables")
    p_am.add_argument("--match-id", default=None, help="Match ID when persisting to --db")
    p_am.add_argument("--catalog", default="data/catalog/catalog.json", help="Synced catalog.json path")
    p_am.add_argument("--heroes-dir", default="data/assets/heroes", help="Synced hero portraits directory")
    p_am.add_argument("--spells-dir", default="data/assets/spells", help="Synced battle spell icons directory")
    p_am.add_argument("--items-dir", default="data/assets/items", help="Synced item icons directory")
    p_am.add_argument("--blue-heroes", default="", help="Optional comma-separated 5 Blue heroes")
    p_am.add_argument("--red-heroes", default="", help="Optional comma-separated 5 Red heroes")
    p_am.add_argument("--pyt-mode", default="unknown", choices=["unknown", "scaling", "flat_15"], help="PYT CDR rule")
    p_am.add_argument("--qa-out", default=None, help="Optional output path for annotated QA MP4")
    p_am.add_argument("--qa-duration", type=float, default=20.0, help="QA MP4 window duration in seconds")
    p_am.add_argument("--draftpicks-db", default=None, help="Optional read-only DraftPicks mlbb.db path for game_key lookup")
    p_am.add_argument("--tournament", default=None, help="Optional tournament hint for DraftPicks bridge lookup")
    p_am.add_argument("--title", default=None, help="Optional VOD title hint for --profile=auto")
    p_am.add_argument("--played-on", default=None, help="Optional game date (YYYY-MM-DD); rules out heroes released later")

    p_qa = sub.add_parser("qa-render", help="Render an annotated QA debug MP4 with live HUD, minimap, and event overlays")
    p_qa.add_argument("--vod", required=True, help="Local MP4 path or YouTube VOD URL")
    p_qa.add_argument("--profile", required=True, help="YAML layout profile path")
    p_qa.add_argument("--out", required=True, help="Output MP4 file path")
    p_qa.add_argument("--db", default=None, help="Optional DraftVision SQLite DB to overlay persisted telemetry")
    p_qa.add_argument("--match-id", default=None, help="Match ID inside --db")
    p_qa.add_argument("--fps", type=float, default=2.0, help="Output frame rate in Hz")
    p_qa.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_qa.add_argument("--duration", type=float, default=10.0, help="Window duration in seconds")

    p_ev = sub.add_parser("eval", help="Evaluate persisted DraftVision match telemetry against a ground-truth JSON manifest")
    p_ev.add_argument("--db", required=True, help="DraftVision SQLite DB path")
    p_ev.add_argument("--match-id", required=True, help="Match ID to evaluate")
    p_ev.add_argument("--gt", required=True, help="Ground-truth JSON manifest path")
    p_ev.add_argument("--tolerance", type=float, default=4.0, help="Event timestamp match tolerance in seconds")

    p_br = sub.add_parser(
        "export-draftpicks",
        help="Export DraftVision match DB(s) into a separate DraftPicks vod.db (never writes to mlbb.db)",
    )
    p_br.add_argument("--src-db", required=True, help="Source DraftVision SQLite DB file or directory of .db files")
    p_br.add_argument("--dst-db", required=True, help="Destination standalone vod.db path (refuses mlbb.db)")
    p_br.add_argument("--match-id", default=None, help="Optional single Match ID to export (default: all matches)")
    p_br.add_argument(
        "--draftpicks-db",
        default=None,
        help="Optional read-only DraftPicks mlbb.db path to populate draftpicks_game_key, tournament, and match_date",
    )
    p_br.add_argument("--tournament", default=None, help="Optional tournament filter hint for faster fingerprint join")

    p_acc = sub.add_parser("accuracy", help="Score DraftVision DBs against eye-labelled full-match JSON files")
    p_acc.add_argument("--labels", required=True, help="Directory of label JSON files (or single JSON file)")
    p_acc.add_argument("--db", required=True, help="Directory of per-game DBs (or single SQLite DB)")
    p_acc.add_argument("--tolerance", type=float, default=2.0, help="Play-window boundary tolerance in seconds")
    p_acc.add_argument("--verbose", action="store_true", help="Print per-game mismatch details")
    p_acc.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output instead of table")

    p_gl = sub.add_parser("build-game-list", help="Find each official game's video in the cached wiki pages (offline)")
    p_gl.add_argument("--official-db", required=True, help="Official game database (opened read-only)")
    p_gl.add_argument("--pages-dir", required=True, help="Directory of cached wiki pages (one JSON per page)")
    p_gl.add_argument("--out", required=True, help="Output CSV: every game, linked or not, with its status")
    p_gl.add_argument("--tiers", default="1,2", help="Comma-separated tournament tiers (default: 1,2)")

    p_sg = sub.add_parser("sample-games", help="Draw a random sample of playable games from every stage of a game list")
    p_sg.add_argument("--list", required=True, dest="list_file", help="Game list written by build-game-list")
    p_sg.add_argument("--out", required=True, help="Output CSV, usable as a batch list")
    p_sg.add_argument("--share", type=float, default=0.05, help="Share of each stage to draw (default: 0.05)")
    p_sg.add_argument("--at-least", type=int, default=3, help="Fewest games per stage, if it has them (default: 3)")
    p_sg.add_argument("--seed", required=True, help="Any text; the same seed draws the same sample")
    p_sg.add_argument("--exclude", action="append", default=[], help="List whose games must not be drawn (repeatable)")

    p_fl = sub.add_parser("find-layout", help="Find a broadcast's top bar on frames of live play and write a profile")
    p_fl.add_argument("--frames", required=True, action="append", help="Folder of frames of one game, in order (repeatable)")
    p_fl.add_argument("--name", required=True, help="Profile name")
    p_fl.add_argument("--stage", required=True, action="append", help="Tournament stage as in the game list (repeatable)")
    p_fl.add_argument("--order", default="turret,lord,turtle", help="Counters from the gold onwards, as their icons show")
    p_fl.add_argument("--red-order", default=None, help="The same for the red side, if its icons are not mirrored")
    p_fl.add_argument("--out", required=True, help="Profile file to write")

    p_ia = sub.add_parser("build-item-refs", help="Cut the end-screen item pictures out of saved scoreboard frames again")
    p_ia.add_argument("--frames", required=True, help="Folder with one folder of scoreboard frames per video")
    p_ia.add_argument("--recipe", default="profiles/postgame_item_art.csv", help="Which slot of which frame shows which item")
    p_ia.add_argument("--profiles-dir", default="profiles")
    p_ia.add_argument("--out", required=True, help="New folder to write; an existing one is never overwritten")

    p_ha = sub.add_parser("build-hero-faces", help="Cut heroes' player-panel faces out of saved frames again")
    p_ha.add_argument("--frames", required=True, help="Folder of saved frames the recipe names")
    p_ha.add_argument("--recipe", default="profiles/panel_hero_art.csv", help="Which panel of which frame shows which hero")
    p_ha.add_argument("--templates-dir", default="profiles/broadcasts")
    p_ha.add_argument("--out", required=True, help="New folder, normally data/assets/heroes_panel; never overwritten")

    p_batch = sub.add_parser("batch", help="Process a match list into per-game DBs with resume & disk safety")
    p_batch.add_argument("--list", required=True, dest="list_file", help="Match list file (CSV, JSON, or JSONL)")
    p_batch.add_argument("--out", required=True, help="Output directory (writes dbs/, manifest.json, summary.json)")
    p_batch.add_argument("--fps", type=float, default=0.25, help="Sampling rate in frames per second (default: 0.25)")
    p_batch.add_argument("--profiles-dir", default="profiles")
    p_batch.add_argument("--catalog", default="data/catalog/catalog.json")
    p_batch.add_argument("--heroes-dir", default="data/assets/heroes")
    p_batch.add_argument("--spells-dir", default="data/assets/spells")
    p_batch.add_argument("--items-dir", default="data/assets/items")
    p_batch.add_argument(
        "--keep-videos",
        action="store_true",
        help="Keep downloaded videos in <out>/downloads/ (never use for full-season runs)",
    )
    p_batch.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help="Stop cleanly before downloading if free disk space falls below this threshold in GB",
    )
    p_batch.add_argument(
        "--retry-failed",
        action="store_true",
        help="Also retry non-download analysis failures and incomplete games on resume (default: pending + download errors only)",
    )
    p_batch.add_argument("--no-retry-failed", action="store_true", help="Skip previously failed non-download games on resume (default)")
    p_batch.add_argument(
        "--prefetch",
        action="store_true",
        help="Overlap download of the single next video during analysis (strictly capped at 2 videos on disk)",
    )
    p_batch.add_argument("--yt-dlp", default=None, help="Path to yt-dlp binary")
    p_batch.add_argument(
        "--cookies",
        default=None,
        help="Opt-in Netscape cookies file for yt-dlp (never used unless explicitly passed)",
    )
    p_batch.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Opt-in browser name for yt-dlp --cookies-from-browser (never used unless explicitly passed)",
    )
    p_batch.add_argument(
        "--rate-limit-retries",
        type=int,
        default=4,
        help="Max retries with growing backoff on HTTP 429 / anti-bot rate limits before stopping cleanly",
    )
    p_batch.add_argument(
        "--max-consecutive-download-failures",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_DOWNLOAD_FAILURES,
        help="Stop cleanly with remaining games pending after N consecutive download failures (network looks down)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init-db":
        conn = open_db(args.db)
        conn.close()
        print(json.dumps({"db": str(Path(args.db).resolve()), "tables": list(TABLE_NAMES)}, indent=2))
        return 0

    if args.command == "sync-assets":
        summary = sync_catalog(
            args.out,
            args.assets_dir,
            download_icons=not args.no_icons,
            skip_existing=not args.force,
        )
        print(json.dumps(summary, indent=2))
        if summary.get("partial"):
            sq = summary.get("square_portraits") or {}
            missing = sq.get("missing") or []
            failed_icons = int((summary.get("icons") or {}).get("failed") or 0)
            parts = []
            if missing:
                parts.append(
                    f"missing {len(missing)}/{sq.get('total')} square hero portraits: {', '.join(missing)}"
                )
            if failed_icons:
                parts.append(f"{failed_icons} icon download(s) failed")
            print(f"WARNING: partial asset sync ({'; '.join(parts)})", file=sys.stderr)
            return 2
        return 0

    if args.command == "calibrate":
        timestamps = _parse_timestamps(args.timestamps)
        summary = calibrate_vod(args.vod, args.profile, args.out, timestamps=timestamps)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "scan-scenes":
        profile = load_profile(args.profile)
        rapid = RapidOCREngine()
        fsm = SceneStateMachine()
        decisions = []

        def _read_clock(crop):
            text, conf = rapid.read_line(crop)
            return (parse_game_clock(text), conf)

        for frame in stream_frames(args.vod, fps=args.fps, start_s=args.start, duration_s=args.duration):
            obs = observe_frame(
                frame.image_bgr,
                profile,
                _read_clock,
                frame_idx=frame.index,
                vod_time_s=frame.vod_time_s,
                text_reader=rapid.read_line,
            )
            decisions.append(asdict(fsm.step(obs)))
        print(json.dumps({"frames": len(decisions), "decisions": decisions}, indent=2))
        return 0

    if args.command == "ocr-draft":
        profile = load_profile(args.profile)
        resolver = HeroResolver.from_catalog(args.catalog)
        matcher = PortraitTemplateMatcher(args.heroes_dir, resolver) if Path(args.heroes_dir).exists() else None
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read image {args.image}")
        result = parse_draft_frame(img, profile, resolver, matcher=matcher)
        if args.db and args.match_id:
            conn = open_db(args.db)
            existing_match = conn.execute(
                "SELECT 1 FROM vod_matches WHERE match_id = ?",
                (args.match_id,),
            ).fetchone()
            save_draft_to_db(
                conn,
                args.match_id,
                result,
                vod_time_s=args.vod_time,
                profile_name=profile.name,
                source_url=None if existing_match else args.image,
            )
            conn.close()
        print(json.dumps(result.as_dict(), indent=2))
        return 0

    if args.command == "ocr-postgame":
        profile = load_profile(args.profile)
        pg_resolver = HeroResolver.from_catalog(args.catalog) if Path(args.catalog).exists() else None
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read image {args.image}")
        hb_k, hr_k, hb_g, hr_g = args.hud_blue_kills, args.hud_red_kills, args.hud_blue_gold, args.hud_red_gold
        if args.db and args.match_id and Path(args.db).exists() and all(v is None for v in (hb_k, hr_k, hb_g, hr_g)):
            conn = open_db(args.db)
            last_hud = conn.execute(
                """
                SELECT blue_kills, red_kills, blue_gold, red_gold
                FROM vod_hud_frames
                WHERE match_id = ? AND is_valid = 1
                ORDER BY frame_idx DESC LIMIT 1
                """,
                (args.match_id,),
            ).fetchone()
            conn.close()
            if last_hud is not None:
                hb_k, hr_k, hb_g, hr_g = (
                    last_hud["blue_kills"],
                    last_hud["red_kills"],
                    last_hud["blue_gold"],
                    last_hud["red_gold"],
                )
        pg_result = parse_postgame_frame(
            img,
            profile,
            resolver=pg_resolver,
            portrait_matcher=(
                PortraitTemplateMatcher(args.heroes_dir, pg_resolver)
                if (pg_resolver is not None and getattr(args, "heroes_dir", None) and Path(args.heroes_dir).exists())
                else None
            ),
            hud_blue_kills=hb_k,
            hud_red_kills=hr_k,
            hud_blue_gold=hb_g,
            hud_red_gold=hr_g,
        )
        if args.db and args.match_id:
            conn = open_db(args.db)
            existing_match = conn.execute(
                "SELECT 1 FROM vod_matches WHERE match_id = ?",
                (args.match_id,),
            ).fetchone()
            ensure_match_row(
                conn,
                args.match_id,
                source_url=None if existing_match else args.image,
                profile_name=profile.name,
            )
            save_postgame_to_db(conn, args.match_id, pg_result)
            conn.close()
        print(json.dumps(pg_result.as_dict(), indent=2))
        return 0

    if args.command == "detect-profile":
        registry = load_profile_registry(args.profiles_dir)
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read image {args.image}")
        matched, scores = detect_profile_from_frame(
            img,
            registry,
            competition=args.competition,
            region=args.region,
            season=args.season,
            title=args.title,
        )
        undetermined = matched is not None and region_season_undetermined(
            registry,
            matched,
            competition=args.competition,
            region=args.region,
            season=args.season,
            title=args.title,
        )
        print(
            json.dumps(
                {
                    "matched_profile": matched.name if matched else None,
                    "competition": matched.competition if matched else None,
                    "region": None if undetermined else (matched.region if matched else None),
                    "season": None if undetermined else (matched.season if matched else None),
                    "region_season_undetermined": undetermined,
                    "scores": [asdict(s) for s in scores],
                },
                indent=2,
            )
        )
        return 0 if matched is not None else 1

    if args.command == "analyze-hud":
        profile = load_profile(args.profile)
        reader = HUDReader(profile)
        fsm = SceneStateMachine()
        raw_frames = []
        for frame in stream_frames(args.vod, fps=args.fps, start_s=args.start, duration_s=args.duration):
            obs = observe_frame(
                frame.image_bgr,
                profile,
                reader.read_clock,
                frame_idx=frame.index,
                vod_time_s=frame.vod_time_s,
                text_reader=reader.rapid.read_line,
            )
            dec = fsm.step(obs)
            raw_frames.append(reader.read_frame(frame.image_bgr, dec))

        smoothed = smooth_hud_series(raw_frames)
        events = extract_core_events(smoothed)

        if args.db and args.match_id:
            conn = open_db(args.db)
            ensure_match_row(conn, args.match_id, source_url=args.vod, profile_name=profile.name)
            with conn:
                save_hud_frames_to_db(conn, args.match_id, raw_frames, commit=False)
            events = rebuild_derived_events(conn, args.match_id)
            conn.close()

        valid_count = sum(1 for f in smoothed if f.is_valid)
        print(
            json.dumps(
                {
                    "profile": profile.name,
                    "frames": len(smoothed),
                    "valid_frames": valid_count,
                    "tier1_hits": reader.tier1_hits,
                    "tier2_hits": reader.tier2_hits,
                    "events": [e.as_dict() for e in events],
                    "sample_frames": [f.as_dict() for f in smoothed[:3]],
                    "error": None if valid_count > 0 else "No valid gameplay frames detected (check layout profile)",
                },
                indent=2,
            )
        )
        return 0 if valid_count > 0 else 1

    if args.command == "analyze-spells":
        profile = load_profile(args.profile)
        rapid = RapidOCREngine()
        spell_matcher = SpellTemplateMatcher(args.spells_dir) if Path(args.spells_dir).exists() else None
        slot_map = HudSlotMap({})
        spell_tracker = MatchSpellTracker(
            profile,
            matcher=spell_matcher,
            read_line_fn=rapid.read_line,
            pyt_mode=args.pyt_mode,
            slot_map=slot_map,
        )
        fsm = SceneStateMachine()

        def _read_clock(crop):
            text, conf = rapid.read_line(crop)
            return (parse_game_clock(text), conf)

        spell_events = []
        frame_count = 0
        gameplay_frames = 0
        last_game_index = 0
        draft_players = []
        last_slot_map_try_s = -999.0
        if args.db and args.match_id and Path(args.db).exists():
            _conn = open_db(args.db)
            draft_players = load_draft_players_from_db(_conn, args.match_id)
            _conn.close()

        for frame in stream_frames(args.vod, fps=args.fps, start_s=args.start, duration_s=args.duration):
            frame_count += 1
            obs = observe_frame(
                frame.image_bgr,
                profile,
                _read_clock,
                frame_idx=frame.index,
                vod_time_s=frame.vod_time_s,
            )
            dec = fsm.step(obs)
            if dec.game_index != last_game_index:
                spell_tracker.reset_game(game_index=dec.game_index)
                last_game_index = dec.game_index
            if dec.scene in ("IN_GAME", "SCOREBOARD") and dec.game_clock_s is not None:
                gameplay_frames += 1
                if (
                    draft_players
                    and slot_map.resolved_count() < 10
                    and (frame.vod_time_s - last_slot_map_try_s) >= 2.0
                ):
                    last_slot_map_try_s = frame.vod_time_s
                    slot_map = merge_hud_slot_mapping(slot_map, frame.image_bgr, profile, draft_players)
                    spell_tracker.apply_slot_map(slot_map)
            _, evs = spell_tracker.process_frame(
                frame.image_bgr,
                scene=dec.scene,
                vod_time_s=frame.vod_time_s,
                game_clock_s=dec.game_clock_s,
            )
            spell_events.extend(evs)

        if args.db and args.match_id and gameplay_frames > 0:
            conn = open_db(args.db)
            ensure_match_row(conn, args.match_id, source_url=args.vod, profile_name=profile.name)
            if slot_map.resolved_count() > 0:
                slot_map.save_to_db(conn, args.match_id)
            span_hi = args.start + args.duration if args.duration is not None else float("inf")
            save_spell_events_to_db(conn, args.match_id, spell_events, vod_span=(args.start, span_hi))
            conn.close()

        detected_spells = {
            f"{side}_{slot}": t.spell_name
            for (side, slot), t in sorted(spell_tracker.players.items())
        }
        print(
            json.dumps(
                {
                    "profile": profile.name,
                    "frames": frame_count,
                    "gameplay_frames": gameplay_frames,
                    "detected_spells": detected_spells,
                    "unresolved_cooldowns": spell_tracker.count_unresolved_cooldowns(),
                    "events": [e.as_dict() for e in spell_events],
                    "error": None if gameplay_frames > 0 else "No valid gameplay frames detected (check layout profile)",
                },
                indent=2,
            )
        )
        return 0 if gameplay_frames > 0 else 1

    if args.command == "analyze-items":
        profile = load_profile(args.profile)
        catalog = ItemCatalogIndex.from_catalog_json(args.catalog)
        item_matcher = ItemTemplateMatcher(args.items_dir, catalog, size=32)
        slot_map = HudSlotMap({})
        detector = MatchItemToastDetector(profile, item_matcher, slot_map=slot_map)
        rapid = RapidOCREngine()
        fsm = SceneStateMachine()

        def _read_clock(crop):
            text, conf = rapid.read_line(crop)
            return (parse_game_clock(text), conf)

        item_events = []
        frame_count = 0
        valid_frames = 0
        draft_players = []
        last_slot_map_try_s = -999.0
        if args.db and args.match_id and Path(args.db).exists():
            _conn = open_db(args.db)
            draft_players = load_draft_players_from_db(_conn, args.match_id)
            _conn.close()

        for frame in stream_frames(args.vod, fps=args.fps, start_s=args.start, duration_s=args.duration):
            frame_count += 1
            obs = observe_frame(
                frame.image_bgr,
                profile,
                _read_clock,
                frame_idx=frame.index,
                vod_time_s=frame.vod_time_s,
                text_reader=rapid.read_line,
            )
            dec = fsm.step(obs)
            if dec.is_valid:
                valid_frames += 1
                if (
                    draft_players
                    and slot_map.resolved_count() < 10
                    and (frame.vod_time_s - last_slot_map_try_s) >= 2.0
                ):
                    last_slot_map_try_s = frame.vod_time_s
                    slot_map = merge_hud_slot_mapping(slot_map, frame.image_bgr, profile, draft_players)
                    detector.apply_slot_map(slot_map)
            item_events.extend(
                detector.scan_frame(
                    frame.image_bgr,
                    scene=dec.scene,
                    is_valid=dec.is_valid,
                    vod_time_s=frame.vod_time_s,
                    game_clock_s=dec.game_clock_s,
                )
            )

        if args.db and args.match_id and valid_frames > 0:
            conn = open_db(args.db)
            ensure_match_row(conn, args.match_id, source_url=args.vod, profile_name=profile.name)
            if slot_map.resolved_count() > 0:
                slot_map.save_to_db(conn, args.match_id)
            span_hi = args.start + args.duration if args.duration is not None else float("inf")
            save_item_purchases_to_db(conn, args.match_id, item_events, vod_span=(args.start, span_hi))
            conn.close()

        print(
            json.dumps(
                {
                    "profile": profile.name,
                    "frames": frame_count,
                    "valid_frames": valid_frames,
                    "unresolved_toasts": detector.unresolved_toast_count,
                    "events": [e.as_dict() for e in item_events],
                    "error": None if valid_frames > 0 else "No valid gameplay frames detected (check layout profile)",
                },
                indent=2,
            )
        )
        return 0 if valid_frames > 0 else 1

    if args.command == "analyze-minimap":
        profile = load_profile(args.profile)
        mm_blue_h = [h.strip() for h in args.blue_heroes.split(",") if h.strip()]
        mm_red_h = [h.strip() for h in args.red_heroes.split(",") if h.strip()]
        mm_tracker = MinimapHeroTracker(profile, args.heroes_dir, blue_heroes=mm_blue_h, red_heroes=mm_red_h)
        rapid = RapidOCREngine()
        fsm = SceneStateMachine()

        def _read_clock(crop):
            text, conf = rapid.read_line(crop)
            return (parse_game_clock(text), conf)

        mm_tracks = []
        mm_turret_events = []
        frame_count = 0
        valid_frames = 0
        draft_players = []
        slot_map = HudSlotMap({})
        last_slot_map_try_s = -999.0
        if args.db and args.match_id and Path(args.db).exists():
            _conn = open_db(args.db)
            draft_players = load_draft_players_from_db(_conn, args.match_id)
            _conn.close()

        for frame in stream_frames(args.vod, fps=args.fps, start_s=args.start, duration_s=args.duration):
            frame_count += 1
            obs = observe_frame(
                frame.image_bgr,
                profile,
                _read_clock,
                frame_idx=frame.index,
                vod_time_s=frame.vod_time_s,
                text_reader=rapid.read_line,
            )
            dec = fsm.step(obs)
            if dec.is_valid and dec.scene == "IN_GAME":
                valid_frames += 1
                if (
                    draft_players
                    and slot_map.resolved_count() < 10
                    and (frame.vod_time_s - last_slot_map_try_s) >= 2.0
                ):
                    last_slot_map_try_s = frame.vod_time_s
                    slot_map = merge_hud_slot_mapping(slot_map, frame.image_bgr, profile, draft_players)
            mm_pts, mm_tevs = mm_tracker.process_frame(
                frame.image_bgr,
                scene=dec.scene,
                is_valid=dec.is_valid,
                vod_time_s=frame.vod_time_s,
                game_clock_s=dec.game_clock_s,
                slot_map=slot_map,
            )
            mm_tracks.extend(mm_pts)
            mm_turret_events.extend(mm_tevs)

        objective_events: List[VodEvent] = []
        if args.db and args.match_id and valid_frames > 0:
            conn = open_db(args.db)
            ensure_match_row(conn, args.match_id, source_url=args.vod, profile_name=profile.name)
            if slot_map.resolved_count() > 0:
                slot_map.save_to_db(conn, args.match_id)
            save_minimap_tracks_to_db(conn, args.match_id, mm_tracks)
            save_events_to_db(conn, args.match_id, mm_turret_events)
            for row in conn.execute(
                "SELECT event_type, game_clock_s, side, confidence, dedup_key FROM vod_events "
                "WHERE match_id = ? AND event_type IN ('TURTLE_TAKEN', 'LORD_TAKEN')",
                (args.match_id,),
            ):
                objective_events.append(
                    VodEvent(
                        event_type=row["event_type"],
                        game_clock_s=row["game_clock_s"],
                        vod_time_s=0.0,
                        side=row["side"],
                        confidence=row["confidence"] or 0.0,
                        dedup_key=row["dedup_key"],
                    )
                )
            conn.close()

        analytics = compute_spatial_analytics(
            mm_tracks,
            objective_events=objective_events,
            pit_observations=mm_tracker.objective_pit_history(),
        )
        print(
            json.dumps(
                {
                    "profile": profile.name,
                    "frames": frame_count,
                    "valid_frames": valid_frames,
                    "tracks": len(mm_tracks),
                    "visible_tracks": sum(1 for t in mm_tracks if t.visibility == "visible"),
                    "heroes_unseen": mm_tracker.unseen_heroes(),
                    "blue_turrets_standing": mm_tracker.turrets.standing_count("blue"),
                    "red_turrets_standing": mm_tracker.turrets.standing_count("red"),
                    "turret_events": [e.as_dict() for e in mm_turret_events],
                    "analytics": analytics,
                    "error": None if valid_frames > 0 else "No valid gameplay frames detected (check layout profile)",
                },
                indent=2,
            )
        )
        return 0 if valid_frames > 0 else 1

    if args.command == "analyze-match":
        match_blue_h = [h.strip() for h in args.blue_heroes.split(",") if h.strip()] or None
        match_red_h = [h.strip() for h in args.red_heroes.split(",") if h.strip()] or None
        match_summary = analyze_match(
            args.vod,
            profile_path=args.profile,
            profiles_dir=args.profiles_dir,
            db_path=args.db,
            match_id=args.match_id,
            fps=args.fps,
            start_s=args.start,
            duration_s=args.duration,
            catalog_path=args.catalog,
            heroes_dir=args.heroes_dir,
            spells_dir=args.spells_dir,
            items_dir=args.items_dir,
            blue_heroes=match_blue_h,
            red_heroes=match_red_h,
            pyt_mode=args.pyt_mode,
            qa_out=args.qa_out,
            qa_duration_s=args.qa_duration,
            draftpicks_db=args.draftpicks_db,
            tournament_hint=args.tournament,
            title=args.title,
            played_on=args.played_on,
        )
        print(json.dumps(match_summary.as_dict(), indent=2))
        return 0 if match_summary.error is None else 1

    if args.command == "qa-render":
        profile = load_profile(args.profile)
        qa_conn = open_db(args.db) if args.db else None
        try:
            qa_summary = render_qa_video(
                args.vod,
                profile,
                args.out,
                conn=qa_conn,
                match_id=args.match_id,
                fps=args.fps,
                start_s=args.start,
                duration_s=args.duration,
            )
        finally:
            if qa_conn is not None:
                qa_conn.close()
        print(json.dumps(qa_summary, indent=2))
        return 0

    if args.command == "eval":
        conn = open_db(args.db)
        try:
            report = evaluate_match_from_file(
                conn,
                args.match_id,
                args.gt,
                event_time_tolerance_s=args.tolerance,
            )
        finally:
            conn.close()
        print(json.dumps(report.as_dict(), indent=2))
        return 0

    if args.command == "export-draftpicks":
        export_summary = export_to_vod_db(
            args.src_db,
            args.dst_db,
            match_id=args.match_id,
            draftpicks_db=args.draftpicks_db,
            tournament_hint=args.tournament,
        )
        print(json.dumps(export_summary.as_dict(), indent=2))
        return 1 if export_summary.refusal else 0

    if args.command == "accuracy":
        acc_summary = evaluate_accuracy_dir(
            args.labels,
            args.db,
            window_tolerance_s=args.tolerance,
        )
        if args.as_json:
            print(json.dumps(acc_summary.as_dict(), indent=2))
        else:
            print(format_accuracy_table(acc_summary, verbose=args.verbose))
        return 1 if acc_summary.missing_dbs else 0

    if args.command == "build-game-list":
        from draftvision.game_list import build_game_list, summarize_game_list, write_game_list

        tiers = [int(t) for t in args.tiers.split(",") if t.strip()]
        games = build_game_list(args.official_db, args.pages_dir, tiers=tiers)
        write_game_list(games, args.out)
        print(json.dumps(summarize_game_list(games), indent=2))
        return 0

    if args.command == "sample-games":
        from draftvision.game_list import sample_games

        counts = sample_games(
            args.list_file, args.out, share=args.share, at_least=args.at_least, seed=args.seed, exclude=args.exclude
        )
        print(json.dumps({"stages": len(counts), "games": sum(counts.values())}, indent=2))
        return 0

    if args.command == "build-item-refs":
        from draftvision.ocr.postgame_items import rebuild_item_refs

        print(f"wrote {rebuild_item_refs(args.recipe, args.frames, args.profiles_dir, args.out)} item pictures to {args.out}")
        return 0

    if args.command == "build-hero-faces":
        from draftvision.hud_slots import rebuild_panel_faces

        print(f"wrote {rebuild_panel_faces(args.recipe, args.frames, args.templates_dir, args.out)} faces to {args.out}")
        return 0

    if args.command == "find-layout":
        from draftvision.autolayout import find_layout, template_yaml

        proposal = find_layout(args.frames)
        print(json.dumps({"frames": proposal.frames, "read_rate": proposal.read_rate, "missing": proposal.missing}, indent=2))
        if proposal.missing:
            return 1
        red_order = args.red_order.split(",") if args.red_order else None
        text = template_yaml(args.name, args.stage, proposal, args.order.split(","), red_order)
        Path(args.out).write_text(text, encoding="utf-8")
        return 0

    if args.command == "batch":
        batch_summary = run_batch(
            args.list_file,
            args.out,
            fps=args.fps,
            profiles_dir=args.profiles_dir,
            catalog_path=args.catalog,
            heroes_dir=args.heroes_dir,
            spells_dir=args.spells_dir,
            items_dir=args.items_dir,
            keep_videos=args.keep_videos,
            min_free_gb=args.min_free_gb,
            retry_failed=bool(args.retry_failed) and not bool(args.no_retry_failed),
            prefetch=args.prefetch,
            yt_dlp_bin=args.yt_dlp,
            cookies_file=args.cookies,
            cookies_from_browser=args.cookies_from_browser,
            rate_limit_max_retries=args.rate_limit_retries,
            max_consecutive_download_failures=args.max_consecutive_download_failures,
            on_progress=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
        print(json.dumps(batch_summary.as_dict(), indent=2))
        if batch_summary.stopped_low_disk:
            return 2
        if batch_summary.stopped_rate_limit:
            return 3
        if batch_summary.stopped_network_down:
            return 4
        return 0 if (batch_summary.failed == 0 and batch_summary.incomplete == 0 and batch_summary.pending == 0) else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
