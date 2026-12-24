"""Read who won from the VICTORY and DEFEAT words a broadcast prints over its result screens (T-0342)."""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from draftvision.ocr.engines import OCRBox

# The words stand beside the team names, across the top of the screen.
RESULT_STRIP = 0.22
# The same words later than this belong to another game of the stream.
RESULT_WINDOW_S = 600.0

_WORDS = {"VICTORY": True, "WIN": True, "DEFEAT": False, "LOSS": False}


def winner_side_from_boxes(boxes: Sequence[OCRBox], strip_width: int) -> Optional[str]:
    """Return the winning side only when one winning and one losing word stand on opposite halves."""
    found: List[Tuple[bool, str]] = []
    for box in boxes:
        x, _, w, _ = box.bbox
        for match in re.finditer(r"[A-Z]+", box.text.upper()):
            if match.group() not in _WORDS:
                continue
            centre = x + w * (match.start() + match.end()) / 2.0 / max(1, len(box.text))
            found.append((_WORDS[match.group()], "blue" if centre < strip_width / 2.0 else "red"))
    winners = {side for won, side in found if won}
    losers = {side for won, side in found if not won}
    if len(winners) == 1 and len(losers) == 1 and winners != losers:
        return winners.pop()
    return None


def read_winner_side(frame_bgr: np.ndarray, read_boxes: Callable[[np.ndarray], List[OCRBox]]) -> Optional[str]:
    """Read the winning side off the top strip of one frame, or None."""
    h, w = frame_bgr.shape[:2]
    strip = frame_bgr[: max(1, round(h * RESULT_STRIP))]
    return winner_side_from_boxes(read_boxes(strip), w)


def winner_after_play(reads: Sequence[Tuple[float, str]], last_live_s: Optional[float]) -> Optional[str]:
    """Keep a winner only when every result screen that follows this game's play names the same side."""
    if last_live_s is None:
        return None
    sides = {side for t, side in reads if last_live_s < t <= last_live_s + RESULT_WINDOW_S}
    return sides.pop() if len(sides) == 1 else None
