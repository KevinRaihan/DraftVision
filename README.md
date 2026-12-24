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

The item pictures of the end screens (`data/postgame_item_refs`) are cut from saved scoreboard frames. `profiles/postgame_item_art.csv` lists the 34 frames and the slot each picture comes from. The frames aren't in this repository. With them in one folder per video, this cuts all 110 pictures again:

```bash
uv run draftvision build-item-refs --frames data/dev_postgame_frames --out data/postgame_item_refs
```

Faces of heroes as the in-game panels print them (skins, and portraits of older clients) are cut the same way from the frames listed in `profiles/panel_hero_art.csv`:

```bash
uv run draftvision build-hero-faces --frames data/census --out data/assets/heroes_panel
```

## Running tests

Tests that depend on gitignored local screenshots (`outputs/`), synced icons/catalog (`data/`), or a local DraftPicks database are marked `@pytest.mark.local`:

- **Fresh clone / CI:** `uv run pytest` runs all clone-safe unit tests and reports missing `local` tests as **skipped** (not run, never passed). Use `uv run pytest -m "not local"` to deselect them explicitly.
- **Full local verification:** `uv run pytest --require-local` (or `DRAFTVISION_REQUIRE_LOCAL=1 uv run pytest`) requires every local asset to be present and **fails** if any file is missing instead of skipping.
