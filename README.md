# DraftVision

Full-spatial 1080p Mobile Legends: Bang Bang tournament VOD analytics engine designed for Apple Silicon. Extracts match telemetry, live item purchases, battle spell and ultimate cooldowns, post-game statistics, and draft-constrained 10-hero minimap tracks into an ADR-0007 SQLite contract that joins back to DraftPicks.

## Design principles

- **ADR-0007 (no fabricated data).** Every measured metric carries a confidence score in `[0.0, 1.0]` and scene validity flag. Missing or occluded values stay `NULL`, never `0` or an invented substitute.
- **Asset hygiene.** Moonton portraits, item icons, battle spell icons, and raw VOD MP4s are synced locally under `data/` (gitignored) and never committed.
- **Broadcast profiles.** All ROIs live in normalized `[x, y, w, h]` YAML profiles under `profiles/` and are verified visually with `draftvision calibrate`.

## Quick start

```bash
uv sync --extra dev
uv run pytest
uv run draftvision init-db --db data/draftvision.db
uv run draftvision sync-assets --out data/catalog --assets-dir data/assets
uv run draftvision calibrate --vod "<local.mp4 or YouTube URL>" --profile profiles/mpl_id_s16.yaml --out outputs/calibrate --timestamps 300
```
