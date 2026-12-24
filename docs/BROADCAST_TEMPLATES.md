# Broadcast templates (T-0321, T-0322)

Every tier 1–2 stage in the game list, grouped by the top bar its broadcast prints. Counted on 2026-12-24.

- **98 templates** cover 232 of 477 stages: 13,517 of 22,435 listed games, and 11,951 of the 12,820 games that have a usable video link.
- 19 stages have a usable video but no template yet (869 games). They are listed at the end.
- 226 stages have no usable video link.
- The game client draws the player panels, and has changed them twice. Until 2019 both were 8% shorter with the names beside the faces; from 2020 to May 2022 only the red one was. `_live_2018_2019.yaml` and `_live_2020_2022.yaml` hold those places, `_live.yaml` today's. A new template for an old season has to inherit the right one.
- Every template holds the live top bar. The "Draft screen" and "End scoreboard" columns say which also read those screens; elsewhere those fields stay NULL. A draft screen is told by a few of its fixed colours, `draft_marks`.
- The winner is read on any broadcast that prints VICTORY and DEFEAT, or WIN and LOSS, across the top of its result screens.
- When a broadcast switches to the client's plain top bar in the middle of a game, the counters are read from that one. The two M6 templates don't have it.
- A stage counts under each of its templates when its games were not all shown with the same top bar. The run then picks the one that fits.
- "Language" is the spoken language YouTube gives for up to three videos of the template, read on 2026-12-24. It is blank where YouTube names none. YouTube often takes Malay for Indonesian, so MPL Malaysia is entered as Malay. The four `client_bar` templates cover many leagues in several languages.
- "Not seen" counts stages given the template of the same season because no video of them could be opened. If the guess is wrong, the run reports `UNKNOWN LAYOUT` and stores nothing.

| Template | Stages | Not seen | Games | With video | Years | Language | Video height | Counters per side | Draft screen | End scoreboard |
|---|--:|--:|--:|--:|---|---|---|--:|---|---|
| `client_bar_2020_2022` | 28 | 1 | 1826 | 1665 | 2020–2021 | several | 1080 | 2 | no | no |
| `client_bar_2018_2019` | 15 | 1 | 924 | 674 | 2018–2019 | several | 360/720/1080 | 2 | no | no |
| `mpl_indonesia_season_13_playoffs` | 5 |  | 464 | 457 | 2024–2025 | Indonesian | 1080 | 3 | yes | no |
| `mpl_indonesia_season_10_regular_season` | 4 | 2 | 385 | 344 | 2022–2023 | Indonesian | 1080 | 3 | yes | no |
| `mpl_philippines_season_17_playoffs` | 3 |  | 303 | 297 | 2026 | Filipino, English | 720/1080 | 3 | yes | no |
| `mlbb_super_league_myanmar_season_2_playoffs` | 8 | 4 | 287 | 242 | 2026 | Burmese | 1080 | 3 | yes | no |
| `mpl_philippines_season_9_playoffs` | 2 |  | 210 | 163 | 2022 |  | 1080 | 3 | no | no |
| `mpl_indonesia_season_12_playoffs` | 2 |  | 208 | 208 | 2023 | Indonesian | 1080 | 3 | yes | no |
| `mpl_indonesia_season_16_playoffs` | 2 |  | 207 | 207 | 2025 | Indonesian | 1080 | 3 | yes | yes |
| `mpl_singapore_season_5_playoffs` | 4 | 1 | 205 | 194 | 2023 | English | 1080 | 3 | yes | no |
| `mct_2026_americas_split_1_playoffs` | 2 |  | 198 | 140 | 2026 | English | 1080 | 3 | yes | no |
| `mpl_mena_season_10_playoffs` | 4 | 1 | 196 | 190 | 2026 | Arabic | 1080 | 3 | yes | no |
| `mpl_malaysia_season_9_regular_season` | 2 | 1 | 196 | 192 | 2022 | Malay | 1080 | 3 | yes | no |
| `mpl_cambodia_season_8_regular_season` | 4 |  | 185 | 185 | 2025 | Khmer | 1080 | 3 | yes | no |
| `mpl_indonesia_season_13_regular_season` | 1 |  | 182 | 182 | 2024 | Indonesian | 1080 | 3 | yes | no |
| `mlbb_womens_international_2026_group_stage` | 5 | 1 | 182 | 105 | 2026 | English | 1080 | 3 | yes | no |
| `mlbb_continental_championships_season_6_regular_season` | 3 | 2 | 181 | 148 | 2025 | Russian | 1080 | 3 | yes | no |
| `mlbb_china_masters_season_2_play_in` | 6 |  | 181 | 161 | 2026 |  | 1080 | 3 | yes | no |
| `client_bar_2026` | 8 | 1 | 175 | 118 | 2026 | several | 1080 | 2 | no | no |
| `mpl_indonesia_season_18_regular_season` | 1 |  | 174 | 172 | 2026 | Indonesian | 1080 | 3 | yes | no |
| `mpl_indonesia_season_17_regular_season` | 1 |  | 174 | 174 | 2026 | Indonesian | 1080 | 3 | yes | no |
| `mpl_malaysia_season_18_regular_season` | 2 |  | 170 | 139 | 2026 | Malay | 1080 | 3 | yes | no |
| `client_bar_2022_2024` | 4 |  | 170 | 146 | 2022–2024 | several | 1080 | 2 | no | no |
| `mpl_philippines_season_10_regular_season` | 1 |  | 168 | 135 | 2022 | English | 1080 | 3 | yes | no |
| `mct_2026_americas_split_2_playoffs` | 2 |  | 166 | 162 | 2026 | English | 1080 | 3 | yes | no |
| `mpl_malaysia_season_17_playoffs` | 2 |  | 164 | 162 | 2026 | Malay | 1080 | 3 | yes | no |
| `mlbb_continental_championships_season_7_regular_season` | 2 | 1 | 163 | 102 | 2026 | Russian | 1080 | 3 | no | no |
| `mtc_turkiye_championship_season_8_playoffs` | 2 | 1 | 161 | 23 | 2026 | Turkish | 1080 | 3 | no | no |
| `mpl_malaysia_season_12_playoffs` | 2 |  | 145 | 145 | 2023 | Malay | 1080 | 3 | yes | no |
| `mpl_malaysia_season_14_playoffs` | 2 |  | 143 | 143 | 2024 | Malay | 1080 | 3 | yes | no |
| `mpl_malaysia_season_13_playoffs` | 2 |  | 143 | 143 | 2024 | Malay | 1080 | 3 | yes | no |
| `mtc_turkiye_championship_season_7_playoffs` | 2 |  | 142 | 142 | 2026 | Turkish | 1080 | 3 | no | no |
| `mpl_malaysia_season_11_playoffs` | 2 |  | 142 | 140 | 2023 | Malay | 1080 | 3 | yes | no |
| `mpl_cambodia_season_11_playoffs` | 2 |  | 142 | 142 | 2026 | Khmer | 1080 | 3 | yes | no |
| `mpl_philippines_season_16_regular_season` | 1 |  | 141 | 141 | 2025 | Filipino | 1080 | 3 | yes | no |
| `mpl_malaysia_season_15_playoffs` | 2 |  | 141 | 135 | 2025 | Malay | 1080 | 3 | yes | no |
| `mlbb_super_league_myanmar_season_4_last_chance` | 4 |  | 140 | 140 | 2026 | Burmese | 1080 | 3 | no | no |
| `mpl_malaysia_season_16_regular_season` | 2 |  | 138 | 136 | 2025 | Malay | 1080 | 3 | yes | no |
| `mpl_cambodia_season_10_playoffs` | 2 |  | 137 | 137 | 2026 | Khmer | 1080 | 3 | yes | no |
| `m7_world_championship_knockout_stage` | 3 |  | 137 | 137 | 2026 | English | 1080 | 3 | yes | no |
| `mpl_philippines_season_15_regular_season` | 1 |  | 135 | 135 | 2025 | Filipino | 1080 | 3 | yes | no |
| `mpl_philippines_season_14_regular_season` | 1 |  | 135 | 123 | 2024 | Filipino | 1080 | 3 | yes | no |
| `mlbb_super_league_thailand_season_2_playoffs` | 2 |  | 135 | 134 | 2026 | Thai | 1080 | 3 | yes | no |
| `mpl_singapore_season_12_playoffs` | 4 |  | 134 | 134 | 2024–2026 | English | 1080 | 3 | yes | no |
| `mpl_philippines_season_11_regular_season` | 1 |  | 134 | 133 | 2023 |  | 1080 | 3 | yes | no |
| `mpl_philippines_season_12_regular_season` | 1 |  | 130 | 114 | 2023 | Filipino | 1080 | 3 | no | no |
| `mpl_philippines_season_13_regular_season` | 1 |  | 128 | 128 | 2024 | Filipino | 1080 | 3 | no | no |
| `mlbb_super_league_myanmar_season_1_playoffs` | 2 |  | 123 | 122 | 2025 | Burmese | 1080 | 3 | no | no |
| `mlbb_super_league_myanmar_season_1_orange_bar` | 2 |  | 123 | 122 | 2025 | Burmese | 1080 | 3 | no | no |
| `mpl_latam_season_1_playoffs` | 2 | 1 | 118 | 118 | 2024 | Portuguese | 1080 | 3 | no | no |
| `mpl_cambodia_season_7_playoffs` | 3 |  | 116 | 116 | 2024–2025 | Khmer | 1080 | 3 | no | no |
| `mtc_turkiye_championship_season_7_regular_season` | 1 |  | 112 | 112 | 2026 | Turkish | 1080 | 3 | no | no |
| `china_professional_invitational_2025_stage_2_group_stage` | 2 | 1 | 112 | 10 | 2025 |  | 1080 | 3 | no | no |
| `mlbb_super_league_thailand_season_1_regular_season` | 1 |  | 102 | 100 | 2026 | Thai | 1080 | 3 | no | no |
| `mpl_mena_2023_spring_regular_season` | 2 | 1 | 101 | 89 | 2023 | Arabic | 1080 | 3 | no | no |
| `msc_2024_group_stage` | 3 |  | 95 | 68 | 2024 | English | 1080 | 3 | no | no |
| `mpl_mena_season_6_playoffs` | 2 |  | 94 | 91 | 2024 | Arabic | 1080 | 3 | no | no |
| `m5_world_championship_knockout_stage` | 2 |  | 94 | 91 | 2023 | English | 1080 | 3 | no | no |
| `mpl_mena_season_8_regular_season` | 2 | 1 | 92 | 27 | 2025 | Arabic | 1080 | 3 | no | no |
| `mpl_latam_season_4_playoffs` | 2 |  | 90 | 68 | 2025 | Portuguese | 1080 | 3 | no | no |
| `mpl_singapore_season_8_regular_season` | 2 | 1 | 89 | 89 | 2024 | English | 1080 | 3 | no | no |
| `m6_world_championship_swiss_stage` | 2 |  | 85 | 83 | 2024 | English | 1080 | 3 | yes | yes |
| `mpl_singapore_season_11_playoffs` | 2 |  | 84 | 79 | 2026 | English | 1080 | 3 | no | no |
| `ml_masters_series_season_1_league_stage` | 2 |  | 82 | 72 | 2026 | Hindi, English | 1080 | 3 | no | no |
| `msc_2025_china_group_stage` | 2 |  | 79 | 52 | 2025 |  | 1080 | 3 | no | no |
| `m4_world_championship_knockout_stage` | 1 |  | 76 | 65 | 2023 |  | 1080 | 3 | no | no |
| `esl_snapdragon_pro_series_season_5_apac_challenge_finals_group_stage` | 1 |  | 73 | 73 | 2024 | English | 1080 | 3 | no | no |
| `china_professional_invitational_2025_stage_1_group_stage` | 2 |  | 68 | 53 | 2025 |  | 1080 | 3 | no | no |
| `liga_latam_season_2_playoffs` | 2 |  | 64 | 53 | 2022 | Portuguese | 1080 | 3 | no | no |
| `msc_2023_knockout_stage` | 2 | 1 | 58 | 57 | 2023 | English | 1080 | 3 | no | no |
| `m5_world_championship_group_stage` | 1 |  | 58 | 58 | 2023 | English | 1080 | 3 | no | no |
| `one_esports_mpl_invitational_2023_playoffs` | 2 | 1 | 50 | 26 | 2023 | English | 1080 | 3 | no | no |
| `m6_world_championship_knockout_stage` | 1 |  | 49 | 47 | 2024 | English | 1080 | 3 | yes | yes |
| `ml_masters_series_season_2_group_stage` | 3 | 2 | 48 | 13 | 2026 | English | 1080 | 3 | no | no |
| `mlbb_womens_invitational_2024_group_stage` | 2 |  | 45 | 24 | 2024 | English | 1080 | 3 | no | no |
| `mpl_philippines_season_10_playoffs` | 1 |  | 42 | 35 | 2022 |  | 1080 | 3 | no | no |
| `mpl_indonesia_season_18_playoffs` | 1 |  | 41 | 41 | 2026 | Indonesian | 1080 | 3 | yes | no |
| `mpl_philippines_season_15_playoffs` | 1 |  | 39 | 39 | 2025 | Filipino | 1080 | 3 | no | no |
| `mpl_philippines_season_18_playoffs` | 1 |  | 38 | 38 | 2026 | English, Filipino | 1080 | 3 | no | no |
| `m2_world_championship_group_stage` | 1 |  | 37 | 36 | 2021 |  | 1080 | 2 | no | no |
| `mpl_philippines_season_14_playoffs` | 1 |  | 36 | 36 | 2024 | Filipino | 1080 | 3 | no | no |
| `mpl_philippines_season_16_playoffs` | 1 |  | 35 | 35 | 2025 | Filipino | 1080 | 3 | no | no |
| `mpl_malaysia_season_18_playoffs` | 1 |  | 34 | 3 | 2026 | Malay | 1080 | 2 | no | no |
| `mpl_philippines_season_12_playoffs` | 1 |  | 33 | 33 | 2023 | Filipino | 1080 | 3 | no | no |
| `mpl_cambodia_season_8_playoffs` | 1 |  | 33 | 33 | 2025 | Khmer | 1080 | 3 | yes | no |
| `mct_2026_east_asia_split_2_group_stage` | 2 |  | 33 | 33 | 2026 | English | 720/1080 | 3 | no | no |
| `mpl_philippines_season_13_playoffs` | 1 |  | 32 | 32 | 2024 | English, Filipino | 1080 | 3 | no | no |
| `mpl_philippines_season_11_playoffs` | 1 |  | 32 | 32 | 2023 |  | 1080 | 3 | no | no |
| `mpl_indonesia_season_17_playoffs` | 1 |  | 31 | 31 | 2026 | Indonesian | 1080 | 3 | no | no |
| `m1_world_championship_playoffs` | 1 |  | 30 | 30 | 2019 |  | 720 | 2 | no | no |
| `mlbb_super_league_thailand_season_1_playoffs` | 1 |  | 26 | 26 | 2026 | Thai | 1080 | 3 | no | no |
| `mct_2026_east_asia_split_1` | 1 |  | 26 | 26 | 2026 | English | 1080 | 3 | no | no |
| `mlbb_womens_invitational_2025_myanmar` | 1 |  | 21 | 21 | 2025 | Burmese | 1080 | 3 | no | no |
| `mpl_cambodia_season_11_qualifier` | 1 |  | 20 | 20 | 2026 | Khmer | 1080 | 3 | no | no |
| `mpl_cambodia_season_10_qualifier` | 1 |  | 15 | 15 | 2026 | Khmer | 1080 | 3 | no | no |
| `sibol_national_team_selection_esports_nations_cup_2026` | 1 |  | 14 | 14 | 2026 | Filipino | 1080 | 2 | no | no |
| `m7_world_championship_japan` | 1 |  | 12 | 12 | 2025 | Japanese | 1080 | 2 | no | no |
| `mlbb_womens_international_2026_africa` | 1 |  | 3 | 3 | 2026 | Arabic | 1080 | 2 | no | no |

## Stages with a video link and no template

| Stage | Games with video | Games |
|---|--:|--:|
| MPL/Malaysia/Season 10/Regular Season | 159 | 191 |
| MLBB Continental Championships/Season 8/Regular Season | 135 | 135 |
| MPL/MENA/Season 5/Regular Season | 111 | 111 |
| MPL/MENA/2023/Fall/Regular Season | 66 | 66 |
| MPL/Singapore/Season 4/Regular Season | 62 | 79 |
| MSC/2022/Playoffs | 49 | 60 |
| V-Code/Road To MSL/Season 3/Swiss Stage | 48 | 48 |
| MPL/Singapore/Season 3/Regular Season | 42 | 63 |
| Liga Latam/2023 | 36 | 36 |
| MPL/Singapore/Season 4/Playoffs | 31 | 38 |
| MPL/Malaysia/Season 10/Playoffs | 30 | 38 |
| MSC/2022/Group Stage | 24 | 24 |
| MLBB Continental Championships/Season 8/Playoffs | 22 | 31 |
| V-Code/Road To MSL/Season 3/Playoffs | 21 | 21 |
| MPL/MENA/2023/Fall/Playoffs | 17 | 17 |
| MPL/MENA/Season 5/Playoffs | 5 | 21 |
| ADT/South/Season 2/Relegation | 4 | 4 |
| ADT/North/Season 1/Relegation | 4 | 4 |
| BetBoom Rise of Legends/Season 10/Close Qualifiers | 3 | 63 |
