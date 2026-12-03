# DraftPicks & DraftVision Handoff

Use this handoff to pick up cleanly in a new session running `/poteto-mode` and `/tasks-kanban`.

## 1. What Is Done (`DraftPicks`, `/Users/kyv/Documents/DraftPicks`)

- **Git state:** `main` is synced with `origin/main` at commit `7bb5886` (`https://github.com/KevinRaihan/DraftPicks`). Working tree is clean except untracked local `videos/` folder (8.6 MB MP4s + 4.9 MB voiceover kit).
- **Shipped core engine & console (`T-0002`..`T-0006`):**
  - 31,965 pro games across 117 patches (`backend/data/mlbb.db`, gitignored) + calibrated log-odds rating engine (`models/rating_engine.joblib`, 55.8% rolling-origin accuracy vs 50.6% baseline).
  - Corrected MLBB 10-ban tournament sequence (`B B R R B R / B R R B B R / R B R B / R B B R`) in `shared/draft_spec.json` + within-patch opening-ban signaling (`pipeline/meta.py`, `GET /api/v2/book/signals`).
  - Overhauled Executive and Expert console UX (10-14 row picker height, role/sort pills, clickable ban-signal chips, 64x64 JPEG portrait thumbnails, Chrome Lighthouse Desktop `94-99 Perf / 100 A11y / 100 Best Practices / 100 SEO / 0.000 CLS`).
- **Shipped showcase videos & voiceover kit (`T-0007`..`T-0008`):**
  - `/Users/kyv/Documents/DraftPicks/videos/draftpicks-launch.mp4` (56s, 1080p60, 2.6 MB).
  - `/Users/kyv/Documents/DraftPicks/videos/draftpicks-walkthrough.mp4` (6:30, 1080p30, 5.0 MB).
  - `/Users/kyv/Documents/DraftPicks/videos/voiceover/draftpicks_v2_vo_colab.ipynb` (26-clip timed script + denoised narrator reference WAV; ready for user to run on Colab GPU for `T-0009`/`T-0010`).
- **Swarm research completed for `DraftVision`:**
  - Verified live `https://arena.rone.dev` endpoints for all 12 Battle Spells (`/api/academy/spells`), 26 Emblem talents (`/api/academy/emblems?size=100&index=1`), and 152 active equipment items + build trees (`/api/academy/equipment/expanded?size=200&index=1`).
  - Verified local Apple Silicon M5 (24 GB, macOS 27.2.1 arm64, `ffmpeg 9.0.2` VideoToolbox, `uv 0.13.0`, Python `3.12.15`) and designed a 3-tier OCR stack (`~20-30 s` per 20-min VOD at 2 Hz).
  - Verified 1080p MPL top-bar anchors, live item-bought mechanics (6-slot grid + MPL production toasts + 2-stage boot/blessing disambiguation), live battle spell cooldown mechanics (HSV/radial sweep + countdown slope `t_cast` + `Pull Yourself Together` / `Execute` / `Arrival` rules), and 5 official public 1080p benchmark YouTube VOD URLs.
  - Designed the 8-table `ADR-0007` SQLite schema (`vod_matches`, `vod_players`, `vod_hud_frames`, `vod_events`, `vod_item_purchases`, `vod_spell_events`, `vod_player_postgame`, `vod_minimap_tracks`) and order-agnostic draft-fingerprint join contract to `mlbb.db`.

Full detailed blueprint: `/Users/kyv/.gemini/antigravity/brain/2a0c770b-e923-46e8-9ba1-b754e21f1b04/implementation_plan.md`

---

## 2. What To Do Next (In Order)

### Step 1: Load Skills & Kanban
1. Load `/poteto-mode` (`/Users/kyv/.gemini/config/plugins/pstack/skills/poteto-mode/SKILL.md`) and `/tasks-kanban` (`/Users/kyv/.gemini/config/skills/tasks-kanban/SKILL.md`).
2. Check open tasks via `T="$HOME/Vaults/Tasks/_system/tasks.py"; "$T" board` (areas: `Personal`, projects: `draftpicks` and `draftvision`).

### Step 2: Phase 1 — DraftPicks Quick Wins (`/Users/kyv/Documents/DraftPicks`)
1. **`T-0011` (Client-side draft action latency ~200 ms -> <50 ms):**
   - Add composite `POST /api/v2/draft/step` in `backend/app/api/endpoints/console.py` returning `evaluation`, `phase`, `suggestions` (with `source` + `signals`), and `composition` in one call.
   - Update `frontend/src/console/api.js` and `ConsoleApp.jsx` to replace the serial `evaluate -> suggest` waterfall + separate `composition` fetch with one abortable `stepDraft` request and a single batched React commit; `React.memo` heavy child panels.
   - Prove speedup with a before/after Playwright 20-action latency measurement (`Explain the Number` + `Prove It Works`).
2. **`T-0014` (Onboarding & portrait thumbnails):**
   - `chmod +x run-dev.sh` (`100755`) + support `.venv/Scripts/python.exe` alongside `.venv/bin/python`.
   - Auto-generate `frontend/public/heroes/thumb/*.jpg` (64x64 JPEG q80) inside `backend/scripts/download_hero_images.py` (Pillow -> `sips` -> `ffmpeg` fallback).
3. Run full verification (`pipeline.verify`, `pipeline.e2e_suite`, `eslint`, `vite build`), close `T-0011` and `T-0014` on kanban, and commit cleanly (wait for user confirmation before pushing to `origin/main`).

### Step 3: Phase 2 — Build `DraftVision` MVP (`/Users/kyv/Documents/DraftVision`)
1. Initialize git repo + `uv` Python 3.12 project (`opencv-python-headless`, `ocrmac`, `rapidocr-onnxruntime`, `onnxruntime`, `scipy`, `numpy`, `pyyaml`, `yt-dlp`, `pillow`).
2. Implement Stage 0 first (**Foundational Thinking**):
   - 8-table `ADR-0007` SQLite/JSON schema (`src/draftvision/schema.py`) + unit tests.
   - Rone Arena API sync (`src/draftvision/catalog/sync.py`) for heroes, 152 items (+ `targetequipid`), 12 battle spells (+ exact CD/CDR/reset rules in `spells.py`), and 26 emblem talents.
   - `draftvision calibrate` CLI against one verified 1080p MPL VOD (e.g. MPL ID S16 GF `https://www.youtube.com/watch?v=muZDx7N7S-8` or M6 GF Game 5 `https://www.youtube.com/watch?v=_tHxx0RSLQI`) to produce a verified `profiles/mpl_id_s16.yaml` ROI sheet.
3. Build and verify each stage sequentially (one verifiable unit + kanban update per milestone):
   - VideoToolbox 2 Hz streamer + explicit Scene State Machine (replay/cutaway/monotonic clock guard) + Draft & Post-Game OCR.
   - 3-tier Apple Silicon HUD OCR + temporal smoother + kill/objective/gold-swing events.
   - Live `ITEM_BOUGHT` engine (6-slot grid + 2-stage boot/blessing matcher + popup toasts + `targetequipid` build-path diffing).
   - Live `SPELL_USED` / `SPELL_READY` / `ULT_USED` engine (HSV/radial sweep + countdown slope `t_cast` + `Pull Yourself Together`/`Execute`/`Arrival` handling).
   - Draft-constrained 10-hero minimap tracker (Blue/Red rings + 10-class matcher + Kalman/Hungarian + HUD death/fog gating + 18-turret watcher + rotation/objective heatmaps).
   - QA overlay debug video renderer (`draftvision qa-render`), 1-match ground-truth eval (`draftvision eval`), and DraftPicks SQLite bridge (`draftvision export-draftpicks`).

## 3. Standing Constraints

- Never commit personal email (`LIQUIPEDIA_CONTACT`), Moonton artwork (`head/`, `thumb/`, `items/`, `spells/`), or raw VOD MP4s to git.
- Strictly enforce `ADR-0007`: every measured number carries a confidence score and validity/scene flag; missing or occluded values stay `NULL`, never `0` or fabricated substitutes.
- Always update `~/Vaults/Tasks` via `$HOME/Vaults/Tasks/_system/tasks.py` (`TASKS_AGENT=gemini`) as milestones move `Next -> Doing -> Done`.
