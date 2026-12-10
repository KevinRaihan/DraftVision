# DraftVision Labels Format

Ground-truth labels for full matches live in `data/labels/<game_id>.json` (gitignored; never commit real match labels or videos).
Every label file must be recorded **by eye** from the match video screens — never copied from DraftVision output.

## File Schema

Each JSON file describes one full game:

| Field | Type | Description |
|---|---|---|
| `match_id` | `string` | Match identifier matching `<match_id>.db` (or `vod_matches.match_id` inside the DB). |
| `video` | `string` | Relative or absolute path (or source URL) of the full-match video. |
| `profile` | `string` | Expected broadcast layout profile name (e.g. `m6_world`, `mpl_id_s16`, `mpl_id_s16_gf`). |
| `play_window` | `[float, float]` | `[start_s, end_s]` in VOD seconds covering live gameplay (from game start to base destruction / game end). Live HUD frames and gameplay events outside this window count as invented. |
| `teams` | `{"blue": str, "red": str}` | Short broadcast team tags shown on the HUD/draft for Blue and Red sides. |
| `winner` | `"blue" \| "red" \| null` | Winning side observed at match end (`null` if cut off before outcome is visible). |
| `final_counts` | `{"blue": {...}, "red": {...}}` | Final live scoreboard counters (`kills`, `turrets`, `lords`, `turtles`) observed at the end of live play (`null` for any counter not visible). |
| `draft` | `object \| null` | `blue_picks`, `red_picks`, `blue_bans`, `red_bans` as canonical hero names; `null` if the video contains no draft screen. |
| `players` | `list[object]` | Optional list of 10 players `{side, slot, ign, printed_names, played_hero}`. Required when `results_screen` is `null`, or when a screen prints an alternate exact form (e.g. all-caps draft name vs mixed-case results screen). |
| `results_screen` | `list[object] \| null` | Ten post-game rows `{side, slot, ign, hero, kills, deaths, assists, gold}`, or `null` when the video has **no results screen** (any stored `vod_player_postgame` row then counts as invented). |

Slots are indexed `0..4` top-to-bottom on each side (`blue` and `red`), matching the broadcast results screen and draft order.

## Made-Up Example

```json
{
  "match_id": "sample_cup_g1",
  "video": "outputs/full_matches/sample_cup_g1.mp4",
  "profile": "m6_world",
  "play_window": [210.0, 1185.0],
  "teams": {
    "blue": "ALP",
    "red": "BET"
  },
  "winner": "blue",
  "final_counts": {
    "blue": { "kills": 14, "turrets": 8, "lords": 2, "turtles": 2 },
    "red": { "kills": 7, "turrets": 2, "lords": 0, "turtles": 1 }
  },
  "draft": {
    "blue_picks": ["Fanny", "Hylos", "Valentina", "Harith", "Terizla"],
    "red_picks": ["Suyou", "Tigreal", "Aurora", "Bruno", "Phoveus"],
    "blue_bans": ["Ling", "Zhuxin", "Hilda", "Yve", "Moskov"],
    "red_bans": ["Joy", "Chip", "Chou", "Arlott", "Wanwan"]
  },
  "players": [
    { "side": "blue", "slot": 0, "ign": "Kestrel", "printed_names": ["Kestrel", "KESTREL"], "played_hero": "Terizla" },
    { "side": "blue", "slot": 1, "ign": "Vex7", "printed_names": ["Vex7", "VEX7"], "played_hero": "Fanny" },
    { "side": "blue", "slot": 2, "ign": "Morrow", "printed_names": ["Morrow", "MORROW"], "played_hero": "Valentina" },
    { "side": "blue", "slot": 3, "ign": "Talin", "printed_names": ["Talin", "TALIN"], "played_hero": "Harith" },
    { "side": "blue", "slot": 4, "ign": "Bram", "printed_names": ["Bram", "BRAM"], "played_hero": "Hylos" },
    { "side": "red", "slot": 0, "ign": "Orin", "printed_names": ["Orin", "ORIN"], "played_hero": "Phoveus" },
    { "side": "red", "slot": 1, "ign": "Rye0", "printed_names": ["Rye0", "RYE0"], "played_hero": "Suyou" },
    { "side": "red", "slot": 2, "ign": "Sable", "printed_names": ["Sable", "SABLE"], "played_hero": "Aurora" },
    { "side": "red", "slot": 3, "ign": "Niko", "printed_names": ["Niko", "NIKO"], "played_hero": "Bruno" },
    { "side": "red", "slot": 4, "ign": "Dune", "printed_names": ["Dune", "DUNE"], "played_hero": "Tigreal" }
  ],
  "results_screen": [
    { "side": "blue", "slot": 0, "ign": "Kestrel", "hero": "Terizla", "kills": 2, "deaths": 1, "assists": 9, "gold": 11240 },
    { "side": "blue", "slot": 1, "ign": "Vex7", "hero": "Fanny", "kills": 7, "deaths": 2, "assists": 4, "gold": 13910 },
    { "side": "blue", "slot": 2, "ign": "Morrow", "hero": "Valentina", "kills": 2, "deaths": 1, "assists": 10, "gold": 10850 },
    { "side": "blue", "slot": 3, "ign": "Talin", "hero": "Harith", "kills": 3, "deaths": 1, "assists": 6, "gold": 13120 },
    { "side": "blue", "slot": 4, "ign": "Bram", "hero": "Hylos", "kills": 0, "deaths": 2, "assists": 11, "gold": 8420 },
    { "side": "red", "slot": 0, "ign": "Orin", "hero": "Phoveus", "kills": 1, "deaths": 3, "assists": 3, "gold": 9110 },
    { "side": "red", "slot": 1, "ign": "Rye0", "hero": "Suyou", "kills": 3, "deaths": 3, "assists": 2, "gold": 10940 },
    { "side": "red", "slot": 2, "ign": "Sable", "hero": "Aurora", "kills": 1, "deaths": 2, "assists": 4, "gold": 9320 },
    { "side": "red", "slot": 3, "ign": "Niko", "hero": "Bruno", "kills": 2, "deaths": 3, "assists": 2, "gold": 10450 },
    { "side": "red", "slot": 4, "ign": "Dune", "hero": "Tigreal", "kills": 0, "deaths": 3, "assists": 5, "gold": 7180 }
  ]
}
```

## Running Accuracy Evaluation

```bash
draftvision accuracy --labels data/labels --db data/eval_dbs
```

`--db` accepts either a directory of per-game `.db` files (`<match_id>.db` or `dbs/<match_id>.db`) or a single SQLite DB containing multiple matches. Pass `--json` for machine-readable output.
