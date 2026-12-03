"""DraftVision command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from draftvision.calibrate import calibrate_vod
from draftvision.catalog.sync import sync_catalog
from draftvision.schema import TABLE_NAMES, open_db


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
        return 0

    if args.command == "calibrate":
        timestamps = _parse_timestamps(args.timestamps)
        summary = calibrate_vod(args.vod, args.profile, args.out, timestamps=timestamps)
        print(json.dumps(summary, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
