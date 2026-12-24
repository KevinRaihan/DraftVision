"""Find where a broadcast prints its top-bar numbers, from frames of live play alone (T-0322).

Every broadcaster redraws the top bar, but always with the same content: a clock in the middle and, mirrored around
it, kills, gold, turrets, lords and turtles. The clock and gold are found by how they are written. The rest are the
places where a number can be read on nearly every frame and never goes down as the clock goes up.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np

from draftvision.ocr.engines import FixedFontDigitMatcher, OCRBox, parse_game_clock, read_lone_digit, read_lone_zero

WIDTH, HEIGHT = 1920, 1080
BAR = (300, 0, 1620, 150)  # where the bar's text is searched, in 1920x1080 pixels
STEP = 4
COUNTERS = ("turret", "lord", "turtle")  # from the gold outwards on nearly every broadcast

_CLOCK_RE = re.compile(r"^\d{1,2}[:.]\d{2}$")
_SPACED_CLOCK_RE = re.compile(r"(\d{1,2})\s*[:.]\s+(\d{2})\b")
_GOLD_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,2})?[kK]|\d{1,3},\d{3}|\d{4,6})$")
_GOLD_IN_WORD_RE = re.compile(r"\d{1,3}(?:\.\d{1,2})?[kK]|\d{1,3},\d{3}|\d{4,6}")
_COUNT_RE = re.compile(r"^\d{1,2}$")

Box = Tuple[int, int, int, int]  # x, y, w, h in 1920x1080 pixels
ReadLine = Callable[[np.ndarray], Tuple[Optional[str], float]]


class _BoxReader(Protocol):
    def read_boxes(self, crop_bgr: np.ndarray, *, upscale: float = 1.0) -> List[OCRBox]: ...


@dataclass(frozen=True)
class Word:
    text: str
    cx: float
    cy: float
    w: float
    h: float


@dataclass
class Proposal:
    boxes: Dict[str, Box] = field(default_factory=dict)
    read_rate: Dict[str, float] = field(default_factory=dict)  # share of the frames where the box gives a number
    missing: List[str] = field(default_factory=list)
    frames: int = 0


def _words(frame: np.ndarray, reader: _BoxReader) -> List[Word]:
    x0, y0, x1, y1 = BAR
    out: List[Word] = []
    for box in reader.read_boxes(frame[y0:y1, x0:x1], upscale=2.0):
        x, y, w, h = box.bbox
        text = _SPACED_CLOCK_RE.sub(r"\1:\2", box.text)
        at = 0
        for part in text.split(" "):  # one box can hold several numbers; letters are taken as equally wide
            share = w / max(1, len(text))
            out.append(Word(part.strip("$@•€©*"), x0 + x + share * (at + len(part) / 2), y0 + y + h / 2, share * len(part), h))
            at += len(part) + 1
    return out


def _gold_in(word: Word) -> Optional[Word]:
    """The gold value inside a word; its icon is often read as a letter or digit stuck to it."""
    found = _GOLD_IN_WORD_RE.search(word.text)
    if found is None:
        return None
    letter = word.w / len(word.text)
    middle = word.cx - word.w / 2 + letter * (found.start() + found.end()) / 2
    return Word(found.group(), middle, word.cy, letter * (found.end() - found.start()), word.h)


def _groups(words: Sequence[Word], tol_x: float = 16.0, tol_y: float = 8.0) -> List[List[Word]]:
    """Gather words printed at the same place on different frames, the most frequent place first."""
    out: List[List[Word]] = []
    for word in words:
        for group in out:
            if abs(np.median([g.cx for g in group]) - word.cx) < tol_x and abs(np.median([g.cy for g in group]) - word.cy) < tol_y:
                group.append(word)
                break
        else:
            out.append([word])
    return sorted(out, key=len, reverse=True)


def _middle(group: Sequence[Word]) -> Word:
    med = [float(np.median([getattr(g, k) for g in group])) for k in ("cx", "cy", "w", "h")]
    return Word("", *med)


def _box(cx: float, cy: float, w: float, h: float) -> Box:
    return (int(round(cx - w / 2)), max(0, int(round(cy - h / 2))), int(round(w)), int(round(h)))


def _cut(frame: np.ndarray, box: Box) -> np.ndarray:
    x, y, w, h = box
    return frame[max(0, y) : y + h, max(0, x) : x + w]


def _never_falls(values: Sequence[Optional[int]], new_game: Sequence[bool]) -> bool:
    """True when at most one reading in six is lower than the one before it in the same game."""
    drops = seen = 0
    last: Optional[int] = None
    for value, fresh in zip(values, new_game, strict=True):
        if fresh:
            last = None
        if value is None:
            continue
        seen += 1
        drops += last is not None and value < last
        last = value
    return drops <= seen // 6


@dataclass(frozen=True)
class _Spot:
    cx: float
    rate: float


@dataclass(frozen=True)
class _Live:
    images: List[np.ndarray]
    new_game: List[bool]  # True on the first frame of each game


def _count(frame: np.ndarray, box: Box, read: ReadLine) -> Optional[int]:
    if read_lone_zero(_cut(frame, box))[0] is not None:
        return 0
    text, conf = read(_cut(frame, box))
    text = (text or "").strip()
    return int(text) if conf >= 0.8 and _COUNT_RE.match(text) else None


def _count_spots(live: _Live, read: ReadLine, xs: Tuple[float, float], cy: float, w: float, h: float) -> List[_Spot]:
    """Slide a window along a row and return every place that holds a count on most frames."""
    centres = np.arange(xs[0], xs[1], STEP)
    table = [[_count(f, _box(float(cx), cy, w, h), read) for f in live.images] for cx in centres]
    rates = np.array([sum(v is not None for v in row) / len(row) for row in table])
    spots: List[_Spot] = []
    i = 0
    while i < len(centres):
        if rates[i] < 0.5:
            i += 1
            continue
        j = i
        while j + 1 < len(centres) and rates[j + 1] >= 0.5:
            j += 1
        best = [k for k in range(i, j + 1) if rates[k] >= rates[i : j + 1].max() - 1e-9]
        middle = best[len(best) // 2]
        if _never_falls(table[middle], live.new_game):
            spots.append(_Spot(float(centres[middle]), float(rates[middle])))
        i = j + 1
    return spots


def _reads(name: str, frame: np.ndarray, box: Box, read: ReadLine) -> bool:
    if name.endswith(COUNTERS):
        return _digit(frame, box, read) is not None
    if name.endswith("kills") and read_lone_zero(_cut(frame, box))[0] is not None:
        return True
    text, conf = read(_cut(frame, box))
    text = (text or "").strip().strip("$@•€©*")
    if conf < 0.55:
        return False
    if name == "game_clock":
        return parse_game_clock(text) is not None
    return bool((_GOLD_RE if name.endswith("gold") else _COUNT_RE).match(text))


def _tuned(name: str, box: Box, images: Sequence[np.ndarray], read: ReadLine) -> Tuple[Box, float]:
    """Move the box sideways to the middle of the stretch where it reads best; narrow a gold box only if that helps."""
    x, y, w, h = box
    is_gold = name.endswith("gold")
    reach = 28 if is_gold else 16
    shifts = range(-reach, reach + 1, STEP)
    best_box, best_rate = box, -1.0
    for narrow in (1.0, 0.8, 0.6) if is_gold else (1.0,):
        nw = round(w * narrow)
        nx = x + (w - nw) // 2
        rates = [sum(_reads(name, f, (nx + d, y, nw, h), read) for f in images) / len(images) for d in shifts]
        if max(rates) > best_rate + 0.1:
            best = [d for d, r in zip(shifts, rates, strict=True) if r == max(rates)]
            best_rate = max(rates)
            best_box = (nx + min(best, key=lambda d: abs(d - sum(best) / len(best))), y, nw, h)
        if best_rate >= 0.8:
            break
    return best_box, best_rate


def _centred(box: Box, images: Sequence[np.ndarray], read: ReadLine) -> Box:
    """Move the box of a count so that the printed digits stand in its middle.

    One digit at the edge of the box still reads, but the box would cut the second digit off once a team has ten kills.
    Numbers of two digits decide when there are any, because one digit may be printed at either end of their place.
    """
    x, y, w, h = box
    middles: Dict[int, List[float]] = {1: [], 2: []}
    for frame in images:
        value = _count(frame, box, read)
        if value is None:
            value = _digit(frame, box, read)
        left = max(0, x - w // 2)
        wide = _cut(frame, (left, y, 2 * w, h))
        if value is None or wide.size == 0:
            continue
        ink = FixedFontDigitMatcher._binarize(wide)
        glyphs = [g for g in FixedFontDigitMatcher._segment_glyph_boxes(ink) if g[3] >= 0.4 * h]
        size = len(str(value))
        runs = [
            left + (run[0][0] + run[-1][0] + run[-1][2]) / 2
            for run in (glyphs[i : i + size] for i in range(len(glyphs) - size + 1))
            if all(b[0] - a[0] - a[2] < 0.4 * h for a, b in zip(run, run[1:], strict=False))
        ]
        near = min(runs, key=lambda c: abs(c - x - w / 2), default=None)
        if near is not None and abs(near - x - w / 2) <= w / 2:
            middles[len(str(value))].append(near)
    if len(middles[1]) + len(middles[2]) < 3:
        return box
    middle = float(np.median(middles[2] if len(middles[2]) >= 2 else middles[1] + middles[2]))
    return (max(0, round(middle - w / 2)), y, w, h)


def propose_top_bar(frames: Sequence[np.ndarray], boxes: _BoxReader, read: ReadLine) -> Proposal:
    """Locate the top-bar numbers on live frames given in the order they were broadcast."""
    out = Proposal()
    names = ["game_clock", *(f"{side}_{what}" for side in ("blue", "red") for what in ("gold", "kills", *COUNTERS))]
    images: List[np.ndarray] = []
    words: List[Word] = []
    new_game: List[bool] = []
    last_clock = float("inf")
    for raw in frames:
        frame = raw if raw.shape[:2] == (HEIGHT, WIDTH) else cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        found = _words(frame, boxes)
        clocks = [parse_game_clock(w.text) for w in found if _CLOCK_RE.match(w.text) and abs(w.cx - WIDTH / 2) < 90]
        now = next((c for c in clocks if c is not None), None)
        if now is None:
            continue
        images.append(frame)
        words += found
        new_game.append(now < last_clock)
        last_clock = now
    out.frames = len(images)
    if len(images) < 3:
        out.missing = names
        return out
    live = _Live(images, new_game)

    clock = _middle(_groups([w for w in words if _CLOCK_RE.match(w.text) and abs(w.cx - WIDTH / 2) < 90])[0])
    out.boxes["game_clock"] = _box(clock.cx, clock.cy, clock.w * 1.35 + 8, clock.h * 1.5)

    gold_words = [g for g in map(_gold_in, words) if g is not None]
    pairs = [
        (len(a) + len(b), _middle(a), _middle(b))
        for a in _groups([w for w in gold_words if w.cx < clock.cx - 60])
        for b in _groups([w for w in gold_words if w.cx > clock.cx + 60])
    ]
    pairs = [p for p in pairs if abs(p[1].cy - p[2].cy) < 9 and abs((p[1].cx + p[2].cx) / 2 - clock.cx) < 70]
    if pairs:
        _, blue_gold, red_gold = max(pairs, key=lambda p: p[0])
        gold_h = (blue_gold.h + red_gold.h) / 2
        gold_w = min(blue_gold.w, red_gold.w)  # the wider one was read together with its icon
        for side, gold in (("blue", blue_gold), ("red", red_gold)):
            out.boxes[f"{side}_gold"] = _box(gold.cx, gold.cy, gold_w * 1.25 + 6, gold_h * 1.5)
        _add_kills(out, live, words, read, clock, (blue_gold, red_gold), gold_h)
        on_row = [w.cy for w in words if _COUNT_RE.match(w.text) and abs(w.cy - blue_gold.cy) < 9 and w.h < gold_h * 1.2]
        row = float(np.median(on_row)) if len(on_row) >= 3 else (blue_gold.cy + red_gold.cy) / 2
        _add_counters(out, live, read, clock.cx, (blue_gold, red_gold), gold_h, row)

    for name, box in list(out.boxes.items()):
        out.boxes[name], rate = _tuned(name, box, images, read)
        if name.endswith("kills"):
            out.boxes[name] = _centred(out.boxes[name], images, read)
        out.read_rate[name] = round(rate, 2)
    out.missing = [n for n in names if n not in out.boxes]
    return out


def _add_kills(
    out: Proposal, live: _Live, words: Sequence[Word], read: ReadLine,
    clock: Word, gold: Tuple[Word, Word], gold_h: float,
) -> None:
    """Kills are the tallest counts near the middle of the bar, mirrored around the clock or around the gold."""
    gold_w = min(gold[0].w, gold[1].w)
    best: Tuple[float, Dict[str, Box]] = (0.0, {})
    for axis in (clock.cx, (gold[0].cx + gold[1].cx) / 2):
        counts = [
            Word(w.text, abs(w.cx - axis), w.cy, w.w, w.h)
            for w in words
            if _COUNT_RE.match(w.text) and 40 < abs(w.cx - axis) < 260 and w.h >= gold_h * 0.6
        ]
        folded = [g for g in _groups(counts, tol_x=26.0) if len(g) >= 2]
        if not folded:
            continue
        tall = max(_middle(g).h for g in folded)
        folded = [g for g in folded if _middle(g).h >= tall * 0.85]
        often = max(len(g) for g in folded)
        spot = min((_middle(g) for g in folded if 2 * len(g) >= often), key=lambda m: m.cx)
        w, h = spot.h * 1.5, spot.h * 1.35
        boxes: Dict[str, Box] = {}
        score = 0.0
        for i, (side, sign) in enumerate((("blue", -1), ("red", 1))):
            near = axis + sign * spot.cx
            found = [
                s
                for s in _count_spots(live, read, (near - 35, near + 36), spot.cy, w, h)
                if abs(s.cx - gold[i].cx) > gold_w / 2 or abs(spot.cy - gold[i].cy) > h / 2
            ]
            if found:
                top = max(found, key=lambda s: (s.rate, -abs(s.cx - near)))
                boxes[f"{side}_kills"] = _box(top.cx, spot.cy, w, h)
                score += top.rate
        if score > best[0]:
            best = (score, boxes)
    out.boxes.update(best[1] if len(best[1]) == 2 else _scan_kills(live, read, clock.cx, gold, gold_h))


def _scan_kills(live: _Live, read: ReadLine, axis: float, gold: Tuple[Word, Word], gold_h: float) -> Dict[str, Box]:
    """Look for kills directly, for bars whose large numerals the text search does not see.

    Both sides must read at the same distance from the clock, and the numbers have to grow during a game.
    """
    half = (gold[1].cx - gold[0].cx) / 2 - min(gold[0].w, gold[1].w) / 2
    best: Tuple[float, Dict[str, Box]] = (0.0, {})
    some = _Live(live.images[:: max(1, len(live.images) // 6)], live.new_game[:: max(1, len(live.images) // 6)])
    for size in (gold_h * 0.9, gold_h * 1.5, gold_h * 2.2):
        w, h = size * 1.5, size * 1.3
        for cy in np.arange(h / 2, 110, 10):
            for d in np.arange(w / 2 + 20, max(w, min(half, 260)), 10):
                boxes = {"blue_kills": _box(axis - d, cy, w, h), "red_kills": _box(axis + d, cy, w, h)}
                values = {k: [_count(f, b, read) for f in some.images] for k, b in boxes.items()}
                rate = min(sum(v is not None for v in vs) / len(vs) for vs in values.values())
                seen = [v for vs in values.values() for v in vs if v is not None]
                steady = all(_never_falls(vs, some.new_game) for vs in values.values())
                if rate > max(0.5, best[0]) and steady and max(seen) - min(seen) >= 3:
                    best = (rate, boxes)
    return best[1]


def _digit(frame: np.ndarray, box: Box, read: ReadLine) -> Optional[int]:
    text, conf = read_lone_digit(read, _cut(frame, box))
    return int(text) if text is not None and conf >= 0.8 else None


def _add_counters(
    out: Proposal, live: _Live, read: ReadLine, clock_x: float, gold: Tuple[Word, Word], gold_h: float, row: float
) -> None:
    """Three evenly spaced counts stand on the gold's row, at the same distances from the gold on both sides."""
    gold_w = min(gold[0].w, gold[1].w)
    signs = {"blue": -1, "red": 1}
    best: Tuple[float, Dict[str, Box]] = (0.0, {})
    # Text boxes are sometimes drawn wide around the gold, and some fonts are wider than they are tall.
    for w, h in ((gold_h, gold_h * 1.1), (gold_h * 0.8, gold_h * 0.88), (gold_h * 1.3, gold_h)):
        reach = np.arange(gold_w / 2 + gold_h * 0.6, gold_w / 2 + 420, STEP)
        for outward in (1, -1):
            rates: Dict[str, np.ndarray] = {}
            for i, (side, sign) in enumerate(signs.items()):
                kills = out.boxes.get(f"{side}_kills")
                stop = clock_x + sign * 40
                if kills is not None and abs(kills[1] + kills[3] / 2 - row) < (kills[3] + h) / 2:
                    stop = kills[0] + kills[2] / 2 + sign * kills[2] / 2
                column = []
                for d in reach:
                    cx = gold[i].cx + sign * outward * d
                    rate = 0.0
                    if (cx - stop) * sign > 0 and BAR[0] <= cx - w / 2 and cx + w / 2 <= BAR[2]:
                        values = [_digit(f, _box(cx, row, w, h), read) for f in live.images]
                        if _never_falls(values, live.new_game):
                            rate = sum(v is not None for v in values) / len(values)
                    column.append(rate)
                rates[side] = np.array(column)
            score, spots = _fit_evenly(rates, gold_h)
            if score > best[0]:
                best = (score, {
                    f"{side}_{what}": _box(gold[i].cx + sign * outward * float(reach[k]), row, w, h)
                    for i, (side, sign) in enumerate(signs.items())
                    for what, k in zip(COUNTERS, spots[side], strict=False)
                })
    out.boxes.update(best[1])


def _fit_evenly(rates: Dict[str, np.ndarray], gold_h: float) -> Tuple[float, Dict[str, List[int]]]:
    """Best three evenly spaced positions per side, at nearly the same distances on both sides.

    The game's own bar shows only turrets and lords, so two positions are taken when no three fit.
    """
    for how_many in (3, 2):
        score, spots = _fit_n(rates, gold_h, how_many)
        if score > 0.0:
            return score + how_many, spots
    return 0.0, {}


def _fit_n(rates: Dict[str, np.ndarray], gold_h: float, how_many: int) -> Tuple[float, Dict[str, List[int]]]:
    n = len(rates["blue"])
    slack = max(1, round(15 / STEP))
    apart = max(4, round(gold_h * 1.6 / STEP))

    def side_fit(row: np.ndarray, first: int, gap: int) -> Tuple[float, List[int]]:
        picked: List[int] = []
        for k in range(how_many):
            at = first + k * gap
            near = range(max(0, at - 2), min(n, at + 3))
            picked.append(max(near, key=lambda q: (row[q], -abs(q - at))))
        if min(b - a for a, b in zip(picked, picked[1:], strict=False)) < apart:
            return 0.0, picked
        low = min(row[q] for q in picked)
        return (float(low + sum(row[q] for q in picked) / how_many) if low >= 0.4 else 0.0), picked

    best: Tuple[float, Dict[str, List[int]]] = (0.0, {})
    span = how_many - 1
    for gap in range(apart, n // 2):
        for first in range(0, n - span * gap):
            blue_score, blue = side_fit(rates["blue"], first, gap)
            if blue_score == 0.0:
                continue
            for shift in range(-slack, slack + 1):
                start = first + shift
                if start < 0 or start + span * gap >= n:
                    continue
                red_score, red = side_fit(rates["red"], start, gap)
                if red_score > 0.0 and blue_score + red_score - 0.02 * abs(shift) > best[0]:
                    best = (blue_score + red_score - 0.02 * abs(shift), {"blue": blue, "red": red})
    return best


def find_layout(frame_dirs: Sequence[Path | str], *, most_frames: int = 14) -> Proposal:
    """Run `propose_top_bar` on folders of frames, one folder per game, skipping frames without the minimap."""
    from draftvision.ocr.engines import AppleVisionEngine, RapidOCREngine
    from draftvision.profiles import load_profile
    from draftvision.scene import detect_minimap_present

    live = load_profile(Path(__file__).resolve().parents[2] / "profiles" / "broadcasts" / "_live.yaml")
    frames: List[np.ndarray] = []
    for folder in frame_dirs:
        for path in sorted(Path(folder).glob("*.jpg")):
            frame = cv2.imread(str(path))
            if frame is not None and detect_minimap_present(frame, live):
                frames.append(frame)
    if len(frames) > most_frames:
        frames = [frames[round(i * (len(frames) - 1) / (most_frames - 1))] for i in range(most_frames)]
    reader = AppleVisionEngine(recognition_level="accurate", unit="line")
    try:
        return propose_top_bar(frames, reader, RapidOCREngine().read_line)
    finally:
        reader.close()  # Vision goes silent when several workers stay open


def template_yaml(
    name: str,
    stages: Sequence[str],
    proposal: Proposal,
    order: Sequence[str] = COUNTERS,
    red_order: Optional[Sequence[str]] = None,
    parent: str = "_live.yaml",
) -> str:
    """Write a found top bar as a profile that inherits the shared in-game geometry.

    `parent` is another profile to inherit from, for a broadcast whose draft and end screens are already measured.

    `order` names the counters from the gold onwards, as their icons show it. `red_order` is for the bars that do not
    mirror the icons on the red side.
    """
    orders = {"blue": tuple(order), "red": tuple(red_order or order)}
    for given in orders.values():
        if len(set(given)) != len(given) or not set(given) <= set(COUNTERS):
            raise ValueError(f"order must name counters out of {COUNTERS}, each once, got {given}")
    lines = [f"name: {name}", f"inherits: {parent}", "stages:", *(f"  - {json.dumps(s)}" for s in stages)]
    lines += ["rois:", "  top_bar:"]
    for key, (x, y, w, h) in proposal.boxes.items():
        side, _, what = key.partition("_")
        if what in COUNTERS:
            key = f"{side}_{orders[side][COUNTERS.index(what)]}"
        lines.append(f"    {key}: [{x / WIDTH:.4f}, {y / HEIGHT:.4f}, {w / WIDTH:.4f}, {h / HEIGHT:.4f}]")
    return "\n".join(lines) + "\n"
