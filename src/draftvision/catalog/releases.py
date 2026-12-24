"""When each newer hero was first seen in an official game, to rule out heroes a match is too old for (T-0338)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, FrozenSet, Optional

# The date of the first official game that lists the hero, for heroes first seen from 2020 on. Before 2020 too few
# games are on record for a late first game to say anything. A hero that is missing here is never ruled out.
FIRST_OFFICIAL_GAME: Dict[str, str] = {
    "Wanwan": "2020-02-07",
    "Silvanna": "2020-02-29",
    "Cecilion": "2020-02-28",
    "Carmilla": "2020-02-07",
    "Atlas": "2019-08-24",
    "Popol and Kupa": "2020-05-08",
    "Yu Zhong": "2020-07-25",
    "Luo Yi": "2020-06-11",
    "Benedetta": "2020-11-27",
    "Khaleed": "2020-08-21",
    "Barats": "2020-10-02",
    "Brody": "2020-10-31",
    "Yve": "2021-03-01",
    "Mathilda": "2021-01-18",
    "Paquito": "2021-01-30",
    "Gloo": "2021-04-30",
    "Beatrix": "2021-04-02",
    "Phoveus": "2021-05-15",
    "Natan": "2021-08-09",
    "Aulus": "2021-09-18",
    "Aamon": "2021-12-01",
    "Valentina": "2021-12-01",
    "Edith": "2022-01-13",
    "Floryn": "2021-10-16",
    "Yin": "2022-02-19",
    "Melissa": "2022-03-11",
    "Xavier": "2022-04-08",
    "Julian": "2022-06-10",
    "Fredrinn": "2022-08-26",
    "Joy": "2022-11-26",
    "Novaria": "2023-05-19",
    "Arlott": "2023-02-14",
    "Ixia": "2023-08-09",
    "Nolan": "2023-10-07",
    "Cici": "2024-01-14",
    "Chip": "2024-04-03",
    "Zhuxin": "2024-07-18",
    "Suyou": "2024-10-05",
    "Lukas": "2025-01-06",
    "Kalea": "2025-03-20",
    "Zetian": "2025-01-24",
    "Obsidia": "2025-09-17",
    "Sora": "2026-01-06",
    "Marcel": "2026-03-20",
    "Hirara": "2026-07-01",
}

# A hero can be out for a while before anyone picks or bans it in an official game.
UNSEEN_DAYS = 90


def heroes_not_out_yet(played_on: Optional[str]) -> FrozenSet[str]:
    """Return the heroes that can't be in a game played on this date (`YYYY-MM-DD`, a time after it is ignored).

    Without a date nobody is ruled out.
    """
    if not played_on:
        return frozenset()
    limit = date.fromisoformat(played_on.strip()[:10]) + timedelta(days=UNSEEN_DAYS)
    return frozenset(hero for hero, first in FIRST_OFFICIAL_GAME.items() if date.fromisoformat(first) > limit)
