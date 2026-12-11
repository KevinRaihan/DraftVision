# DraftVision Agent Rules

This repository is public. Never include personal paths, private email addresses, credentials, media files, or database files in commits or docs.

## Data Honesty (ADR-0007)
- Never invent values. Store `NULL` whenever a field is unreadable, ambiguous, or missing.
- Never use `0` or another numeric literal as a default for a measured argument (`kills`, `gold`, `clock`, `vod_time_s`, `confidence`, etc.).
- Every stored confidence must come from real OCR or template readings — never floor or hardcode confidence values (e.g. no `max(0.5, conf)` or `conf or 0.5`).
- Never write real player names, team names, hero names, or clip/frame filenames into `src/` (outside `catalog/` and `profiles/`). Use made-up names in tests and comments.
- Never use `INSERT OR IGNORE`. Every `CHECK (... IN (...))` must either enforce `NOT NULL` or explicitly allow `OR col IS NULL`.
- Every `save_*_to_db` / `save_to_db` function must have a run-twice idempotency test.
- Never write to DraftPicks `mlbb.db`. Keep DraftVision reads of `mlbb.db` strictly `mode=ro`, and export VOD data to a separate database.

## Testing & Verification
- Tests requiring local frames, clips, or assets in `outputs/` or `data/` must be marked `@pytest.mark.local` and use `require_local_paths(...)` so they fail rather than silently skipping.
- Never delete or weaken tests. Adding a rule requires a test that fails without it.
- Do not silence lint or type errors with `# noqa` or `# type: ignore` unless unavoidable and explained in the commit/task note.
- Run `uv run python scripts/done_check.py` before closing any task so proof numbers come from real command output.

## Git & Hooks
- Install local hooks once with `./scripts/install_hooks.sh` (preserves existing `post-checkout` / `post-commit` hooks).
- One task per commit; include the task ID (`T-nnnn`) in the commit message.
- If a commit reduces test or assertion counts, include a `Test-change: <reason>` line in the commit message.
- Never commit files under `outputs/`, `data/`, video/image artwork, or SQLite databases.
- Use a GitHub noreply email (`@users.noreply.github.com`).
- Never force-push or rewrite history on `main`.
