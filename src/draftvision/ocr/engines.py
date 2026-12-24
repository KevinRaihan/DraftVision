"""Tier 2 RapidOCR (NEON) and Tier 3 Apple Vision (ocrmac) wrappers plus pure HUD text parsers."""

from __future__ import annotations

import atexit
import os
import pickle
import re
import select
import struct
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

_CLOCK_RE = re.compile(r"(?<![0-9])([0-9]{1,2})\s*[:;.]\s*([0-9]{2})(?![0-9])")
_GOLD_RE = re.compile(r"([0-9]+(?:[.,][0-9]+)?)\s*([kK])?")


def has_non_ascii_digit(text: str) -> bool:
    """Digit-like Unicode outside ASCII 0-9: isdigit() accepts chars int() rejects (③),
    int() silently converts others (١, １), and isnumeric() adds more (⑫, ½); any such
    char makes the whole reading unreadable rather than partially convertible."""
    return any(ch.isnumeric() and not ("0" <= ch <= "9") for ch in text)


def is_ascii_digits(text: str) -> bool:
    """True only for a non-empty run of ASCII 0-9; the sole digit form OCR may convert."""
    return bool(text) and all("0" <= ch <= "9" for ch in text)


@dataclass(frozen=True)
class OCRBox:
    text: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x, y, w, h) in crop pixels


# Cyrillic letters drawn exactly like a Latin one.
_CYRILLIC_AS_LATIN = str.maketrans("АВЕКМНОРСТУХІЈЅаеорсухіјѕ", "ABEKMHOPCTYXIJSaeopcyxijs")
_CYRILLIC_RE = re.compile(r"[\u0400-\u052f]")


def latin_if_lookalike(text: str) -> str:
    """Give a Latin name back its Latin letters when the reader answered in Cyrillic ones that look the same (T-0339).

    One letter that only Cyrillic has shows that the text really is Cyrillic, and it stays as read. So does anything
    with a single letter, such as an amount in thousands.
    """
    latin = text.translate(_CYRILLIC_AS_LATIN)
    if latin == text or _CYRILLIC_RE.search(latin) or sum(ch.isalpha() for ch in text) < 2:
        return text
    return latin


def parse_game_clock(text: Optional[str]) -> Optional[float]:
    """Parse broadcast game clock (`MM:SS`, allowing spaces like `06 : 12`) to seconds."""
    if not text:
        return None
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    if has_non_ascii_digit(cleaned):
        return None
    match = _CLOCK_RE.search(cleaned)
    if not match:
        return None
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    if minutes > 65 or seconds >= 60:
        return None
    return float(minutes * 60 + seconds)


def parse_gold_value(text: Optional[str]) -> Optional[int]:
    """Parse team or player gold (`16.3K`, `44K`, `12,450`) to integer gold."""
    if not text:
        return None
    cleaned = text.strip().replace("O", "0").replace("o", "0")
    if has_non_ascii_digit(cleaned):
        return None
    if "," in cleaned and "k" not in cleaned.lower():
        digits = re.sub(r"[^0-9]", "", cleaned)
        return int(digits) if digits else None
    match = _GOLD_RE.search(cleaned)
    if not match:
        return None
    num_str = match.group(1).replace(",", ".")
    try:
        val = float(num_str)
    except ValueError:
        return None
    if match.group(2):
        return int(round(val * 1000.0))
    return int(round(val))


class FixedFontDigitMatcher:
    """
    Tier 1 self-calibrating fixed-font digit matcher (<0.3 ms/crop).

    Learns per-character templates (`0-9`, `:`, `.`, `k`) per ROI from high-confidence
    Tier 2 RapidOCR reads so it adapts automatically to any competition/region font.
    Once calibrated, segments characters via connected components and matches them
    with normalized cross-correlation; low-confidence crops fall back to Tier 2.
    """

    def __init__(
        self,
        *,
        glyph_size: Tuple[int, int] = (16, 24),
        min_agree_reads: int = 3,
    ) -> None:
        self.glyph_size = glyph_size
        self.min_agree_reads = max(1, min_agree_reads)
        # Keyed by roi_key -> char -> (normalized float32 template, binary float32 mask, cap_conf)
        self._templates: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = {}
        self._pending: Dict[
            str,
            Dict[str, List[Tuple[np.ndarray, np.ndarray, float, Optional[str], Optional[float]]]],
        ] = {}

    @staticmethod
    def _binarize(crop_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Use border pixels to detect dark-on-light bars (e.g. MPL S16 GF white bar) vs light-on-dark.
        h, w = binary.shape[:2]
        if h >= 3 and w >= 3:
            border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
            if float((border > 0).mean()) > 0.55:
                binary = 255 - binary
        elif float((binary > 0).mean()) > 0.65:
            binary = 255 - binary
        return binary

    @staticmethod
    def _segment_glyph_boxes(binary: np.ndarray) -> List[Tuple[int, int, int, int, np.ndarray]]:
        h, w = binary.shape[:2]
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        boxes: List[Tuple[int, int, int, int]] = []
        for lbl in range(1, n_labels):
            x, y, bw, bh, area = (int(stats[lbl, i]) for i in range(5))
            if area < 6 or bh < max(4, int(h * 0.20)) or bw > int(w * 0.9):
                continue
            boxes.append((x, y, bw, bh))
        boxes.sort(key=lambda b: b[0])
        return [(x, y, bw, bh, binary[y : y + bh, x : x + bw]) for x, y, bw, bh in boxes]

    @classmethod
    def _segment_glyphs(cls, binary: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        return [(x, g_img) for x, _, _, _, g_img in cls._segment_glyph_boxes(binary)]

    def _encode_glyph(self, glyph: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        resized = cv2.resize(glyph, self.glyph_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        mean = float(resized.mean())
        std = float(resized.std()) + 1e-6
        norm = (resized - mean) / std
        mask = (resized >= 128.0).astype(np.float32)
        return (norm, mask)

    def _pair_similarity(
        self,
        a_norm: np.ndarray,
        a_mask: np.ndarray,
        b_norm: np.ndarray,
        b_mask: np.ndarray,
        *,
        max_dx: int = 0,
        max_dy: int = 0,
    ) -> Tuple[float, float]:
        h, w = a_norm.shape
        n_pix = float(h * w)
        if max_dx == 0 and max_dy == 0:
            ncc = float((a_norm * b_norm).sum() / n_pix)
            inter = float((a_mask * b_mask).sum())
            union = float(((a_mask + b_mask) > 0.0).sum()) + 1e-6
            return (ncc, inter / union)
        best_ncc = -1.0
        best_iou = 0.0
        a_pos = float((a_mask > 0.0).sum())
        b_pos = float((b_mask > 0.0).sum())
        for dy in range(-max_dy, max_dy + 1):
            y0a, y1a = max(0, dy), min(h, h + dy)
            y0b, y1b = max(0, -dy), min(h, h - dy)
            for dx in range(-max_dx, max_dx + 1):
                x0a, x1a = max(0, dx), min(w, w + dx)
                x0b, x1b = max(0, -dx), min(w, w - dx)
                ncc = float((a_norm[y0a:y1a, x0a:x1a] * b_norm[y0b:y1b, x0b:x1b]).sum() / n_pix)
                inter = float((a_mask[y0a:y1a, x0a:x1a] * b_mask[y0b:y1b, x0b:x1b]).sum())
                union = (a_pos + b_pos - inter) + 1e-6
                if ncc > best_ncc:
                    best_ncc = ncc
                    best_iou = inter / union
        return (best_ncc, best_iou)

    def has_template(self, roi_key: str, ch: str) -> bool:
        return ch in self._templates.get(roi_key, {})

    def evict(self, roi_key: str, chars: Iterable[str]) -> int:
        """Delete learned and pending templates for `chars` when Tier-2 recheck disagrees (T-0124)."""
        removed = 0
        bank = self._templates.get(roi_key)
        pending = self._pending.get(roi_key)
        for ch in chars:
            if bank is not None and ch in bank:
                del bank[ch]
                removed += 1
            if pending is not None and ch in pending:
                del pending[ch]
        return removed

    def verify(
        self,
        roi_key: str,
        crop_bgr: np.ndarray,
        text: str,
        *,
        min_score: float = 0.75,
        min_iou: float = 0.65,
    ) -> bool:
        """Verify that every learned digit in `text` visually resembles its stored template."""
        bank = self._templates.get(roi_key)
        if not bank:
            return True
        cleaned = re.sub(r"\s+", "", text)
        if not cleaned or not is_ascii_digits(cleaned):
            return False
        binary = self._binarize(crop_bgr)
        glyph_boxes = self._segment_glyph_boxes(binary)
        if len(glyph_boxes) != len(cleaned):
            w = binary.shape[1]
            # Drop border-clipped fragments (e.g. an adjacent HUD icon touching the crop edge)
            # before failing glyph-count verification.
            interior = [b for b in glyph_boxes if b[0] > 0 and (b[0] + b[2]) < w]
            if len(interior) == len(cleaned):
                glyph_boxes = interior
            else:
                return False
        for ch, (_, _, g_w, g_h, g_img) in zip(cleaned, glyph_boxes, strict=True):
            if ch not in bank:
                continue
            norm, mask = self._encode_glyph(g_img)
            t_norm, t_mask, _ = bank[ch]
            # A 1 printed as a plain bar fills its box and has no pattern to compare, only noise along its edge (T-0322).
            if g_w <= 0.35 * g_h and min(float(mask.mean()), float(t_mask.mean())) >= 0.75:
                continue
            # Allow ±2px horizontal / ±1px vertical tolerance for subpixel kerning shifts across blue/red HUD fields (T-0141).
            ncc, iou = self._pair_similarity(norm, mask, t_norm, t_mask, max_dx=2, max_dy=1)
            if ncc < min_score or iou < min_iou:
                return False
        return True

    def learn(
        self,
        roi_key: str,
        crop_bgr: np.ndarray,
        text: str,
        *,
        confidence: float,
        field_key: Optional[str] = None,
        vod_time_s: Optional[float] = None,
        min_time_span_s: float = 3.0,
    ) -> bool:
        """Learn pure-digit templates only after `min_agree_reads` mutually consistent Tier-2 reads.

        When `field_key` / `vod_time_s` are supplied, promotion additionally requires readings spread
        across >= 2 distinct fields or >= `min_time_span_s` seconds so a 1.5s burst of identical wrong
        reads on a still HUD cannot poison the template bank (T-0124).
        """
        cleaned = re.sub(r"\s+", "", text)
        if not cleaned or not is_ascii_digits(cleaned):
            return False
        binary = self._binarize(crop_bgr)
        glyphs = self._segment_glyphs(binary)
        if len(glyphs) != len(cleaned):
            return False
        h = binary.shape[0]
        if any(g_img.shape[0] < max(6, int(h * 0.40)) for _, g_img in glyphs):
            return False

        bank = self._templates.setdefault(roi_key, {})
        pending_roi = self._pending.setdefault(roi_key, {})
        accepted_any = False

        for ch, (_, g_img) in zip(cleaned, glyphs, strict=True):
            norm, mask = self._encode_glyph(g_img)
            if ch in bank:
                prev_norm, prev_mask, prev_cap = bank[ch]
                ncc, iou = self._pair_similarity(norm, mask, prev_norm, prev_mask)
                if ncc < 0.80 or iou < 0.70:
                    continue
                blended = 0.7 * prev_norm + 0.3 * norm
                blended = (blended - float(blended.mean())) / (float(blended.std()) + 1e-6)
                blended_mask = (0.7 * prev_mask + 0.3 * mask >= 0.5).astype(np.float32)
                bank[ch] = (blended, blended_mask, min(prev_cap, float(confidence)))
                accepted_any = True
                continue

            if any(
                self._pair_similarity(norm, mask, o_norm, o_mask)[0] >= 0.85
                for o_ch, (o_norm, o_mask, _) in bank.items()
                if o_ch != ch
            ):
                continue

            cand_list = pending_roi.setdefault(ch, [])
            cand_list.append((norm, mask, float(confidence), field_key, vod_time_s))
            if len(cand_list) > 12:
                cand_list.pop(0)

            agreeing = [
                c
                for c in cand_list
                if self._pair_similarity(norm, mask, c[0], c[1])[0] >= 0.85
                and self._pair_similarity(norm, mask, c[0], c[1])[1] >= 0.75
            ]
            if len(agreeing) >= self.min_agree_reads:
                fields = {c[3] for c in agreeing if c[3] is not None}
                times = [c[4] for c in agreeing if c[4] is not None]
                has_context = bool(fields) or bool(times)
                spread_ok = (
                    (not has_context)
                    or (len(fields) >= 2)
                    or (len(times) >= 2 and (max(times) - min(times)) >= min_time_span_s)
                )
                if spread_ok:
                    avg_norm = np.mean([c[0] for c in agreeing], axis=0).astype(np.float32)
                    avg_norm = (avg_norm - float(avg_norm.mean())) / (float(avg_norm.std()) + 1e-6)
                    avg_mask = (np.mean([c[1] for c in agreeing], axis=0) >= 0.5).astype(np.float32)
                    cap_conf = min(c[2] for c in agreeing)
                    bank[ch] = (avg_norm, avg_mask, round(cap_conf, 4))
                    pending_roi.pop(ch, None)
            accepted_any = True
        return accepted_any

    def read(
        self,
        roi_key: str,
        crop_bgr: np.ndarray,
        *,
        min_score: float = 0.90,
        min_iou: float = 0.80,
        min_margin: float = 0.10,
    ) -> Tuple[Optional[str], float]:
        bank = self._templates.get(roi_key)
        if not bank or crop_bgr is None or crop_bgr.size == 0:
            return (None, 0.0)
        binary = self._binarize(crop_bgr)
        glyphs = self._segment_glyphs(binary)
        if not glyphs:
            return (None, 0.0)

        chars: List[str] = []
        scores: List[float] = []
        for _, g_img in glyphs:
            query_norm, query_mask = self._encode_glyph(g_img)
            best_ch = None
            best_s = -1.0
            best_iou = 0.0
            best_cap = 1.0
            second_s = -1.0
            for ch, (tmpl_norm, tmpl_mask, cap_conf) in bank.items():
                s, iou = self._pair_similarity(query_norm, query_mask, tmpl_norm, tmpl_mask)
                if s > best_s:
                    second_s = best_s
                    best_s = s
                    best_ch = ch
                    best_iou = iou
                    best_cap = cap_conf
                elif s > second_s:
                    second_s = s
            if best_ch is None or best_s < min_score or best_iou < min_iou:
                return (None, 0.0)
            if len(bank) >= 2 and (best_s - second_s) < min_margin:
                return (None, 0.0)
            chars.append(best_ch)
            scores.append(min(best_s, best_cap))
        return ("".join(chars), min(1.0, round(float(min(scores)), 4)))


class RapidOCREngine:
    """Tier 2 NEON ONNX Runtime OCR for fast dynamic HUD crops."""

    def __init__(self) -> None:
        self._engine = None

    def _get(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def read_line(self, crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
        """Single-line recognition (`use_det=False, use_cls=False`) for crisp HUD crops."""
        if crop_bgr is None or crop_bgr.size == 0:
            return (None, 0.0)
        ocr = self._get()
        result, _ = ocr(crop_bgr, use_det=False, use_cls=False, use_rec=True)
        if not result:
            return (None, 0.0)
        first = result[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            text = str(first[0]).strip()
            conf = float(first[1])
            return (text or None, conf)
        return (None, 0.0)

    def detect_and_read(self, crop_bgr: np.ndarray) -> List[OCRBox]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []
        ocr = self._get()
        result, _ = ocr(crop_bgr, use_det=True, use_cls=False, use_rec=True)
        if not result:
            return []
        boxes: List[OCRBox] = []
        for entry in result:
            poly, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            if text:
                boxes.append(OCRBox(text=text, confidence=conf, bbox=(x1, y1, x2 - x1, y2 - y1)))
        return boxes


def _lone_shapes(crop_bgr: np.ndarray, *, light: bool = True, dark: bool = True) -> Iterator[np.ndarray]:
    """Yield the one tall shape of a small crop as a mask, once per way of telling ink from background.

    `light` and `dark` say which side may be the ink.

    Nothing is yielded when a second shape is nearly as tall, like the 1 of a 10, or when the edge cuts the shape.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    height, width = gray.shape
    middle, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # A narrow slit blurs to a grey between the digit and the bar, so each side is also cut closer to its own colour.
    bright = float(np.median(gray[gray > middle])) if (gray > middle).any() else middle
    dim = float(np.median(gray[gray <= middle]))
    for allowed, ink in (
        (light, gray > middle),
        (dark, gray <= middle),
        (light, gray > (middle + bright) / 2),
        (dark, gray <= (middle + dim) / 2),
    ):
        if not allowed:
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        # What crosses the whole box is background.
        tall = sorted(((int(stats[i][3]), i) for i in range(1, count) if stats[i][3] < height), reverse=True)
        if not tall or tall[0][0] < 0.35 * height or (len(tall) > 1 and tall[1][0] >= 0.6 * tall[0][0]):
            continue
        x, y, w, h = (int(v) for v in stats[tall[0][1]][:4])
        if x > 0 and y > 0 and x + w < width and y + h < height and w <= 1.6 * h:
            yield labels[y : y + h, x : x + w] == tall[0][1]


def digits_before_colon(clock_bgr: np.ndarray) -> Optional[int]:
    """Count the digits printed left of a clock's colon, or None when no colon stands out (T-0322).

    Line readers take the two bars of an 11 for a single 1, which turns 11:25 into 1:25.
    """
    if clock_bgr is None or clock_bgr.size == 0:
        return None
    gray = cv2.cvtColor(clock_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    height, width = gray.shape
    middle, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # The bars of an 11 can touch, so each side is also cut closer to its own color.
    bright = float(np.median(gray[gray > middle])) if (gray > middle).any() else middle
    dark = float(np.median(gray[gray <= middle]))
    found: List[int] = []
    for ink in (gray > middle, gray <= middle, gray > (middle + bright) / 2, gray <= (middle + dark) / 2):
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=4)
        shapes = [
            tuple(int(v) for v in stats[i][:4])
            for i in range(1, count)
            if stats[i][0] > 0 and stats[i][0] + stats[i][2] < width and stats[i][3] < height
        ]
        tallest = max((h for _, _, _, h in shapes), default=0)
        digits = [s for s in shapes if s[3] >= 0.8 * tallest and s[3] >= 0.35 * height]
        dots = [s for s in shapes if s[3] <= 0.4 * tallest]
        for x, y, w, h in dots:
            # The other dot of the colon is right above or below, about as large, with digits on both sides.
            twin = any(
                abs(x2 - x) <= 0.5 * w + 2 and y2 > y + h and 0.5 <= (w2 * h2) / (w * h) <= 2.0 for x2, y2, w2, h2 in dots
            )
            left = [d for d in digits if d[0] + d[2] <= x + 0.5 * w]
            right = [d for d in digits if d[0] >= x + 0.5 * w]
            if twin and left and len(right) == 2:
                found.append(len(left))
    return max(found, default=None)


def lone_ink(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Return a mask of the dark digit in a crop that holds one on a light bar, or None (T-0322)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    height, width = gray.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    inside = [
        i
        for i in range(1, count)
        if stats[i][0] > 0
        and stats[i][1] > 0
        and stats[i][0] + stats[i][2] < width
        and stats[i][1] + stats[i][3] < height
        and stats[i][3] >= 0.35 * height
    ]
    return labels == inside[0] if len(inside) == 1 else None


def _notch(shape: np.ndarray) -> float:
    """Return the widest gap in the top fifth of a shape that is open to the top, as a share of its width.

    The bend of a 2, 3 or 8 also leaves a gap between two strokes, but under a closed top.
    """
    h, w = shape.shape
    open_above = ~np.logical_or.accumulate(shape, axis=0)
    widest = 0
    for row, free in zip(shape[h // 20 : h // 5], open_above[h // 20 : h // 5], strict=True):
        ink = np.flatnonzero(row)
        for left, right in zip(ink[:-1], ink[1:], strict=True):
            if right - left > 1:
                widest = max(widest, int(free[left + 1 : right].sum()))
    return widest / w


def _read_crossed_zero(crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
    """Tell the brushed zero with a cross over it, whose four ends stick out at the corners (T-0343).

    An 8 has two holes as well, but a closed top and bottom. The cross can run out of the box, so the box gets a
    margin of its own background first. The confidence is how much of its width the middle fills.
    """
    if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
        return (None, 0.0)
    # A counter that isn't on screen leaves a patch of plain background, whose noise can take any shape.
    if float(np.ptp(np.percentile(crop_bgr, (5, 95)))) < 40:
        return (None, 0.0)
    edge = np.concatenate([crop_bgr[0], crop_bgr[:, 0], crop_bgr[:, -1]])
    background = tuple(int(v) for v in np.median(edge, axis=0))
    for shape in _lone_shapes(cv2.copyMakeBorder(crop_bgr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=background)):
        h, w = shape.shape
        middle = [np.flatnonzero(row) for row in shape[int(0.35 * h) : int(0.55 * h)] if row.any()]
        solid = float(np.median([ink.size / (ink[-1] - ink[0] + 1) for ink in middle])) if middle else 0.0
        top, bottom = _notch(shape), _notch(shape[::-1])
        if 0.6 * h <= w <= 1.15 * h and top >= 0.3 and bottom >= 0.25 and solid >= 0.75:
            return ("0", solid)
    return (None, 0.0)


def read_lone_zero(crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
    """Tell a single 0 by its shape, in a crop that only ever holds a count (T-0322).

    Line readers take the zeros of many broadcast fonts for a 1, a letter or a symbol, and add digits made of the
    scraps of icons next to them. A zero is the one digit with a single hole in its middle that looks the same
    mirrored and upside down, and that likeness is its confidence.
    """
    for shape in _lone_shapes(crop_bgr):
        h, w = shape.shape
        count, _, stats, _ = cv2.connectedComponentsWithStats((~np.pad(shape, 1)).astype(np.uint8), connectivity=4)
        # The first gap is the background around the shape.
        holes = [stats[i] for i in range(2, count) if stats[i][4] >= 0.01 * w * h]
        if len(holes) != 1:
            continue
        hx, hy, hw, hh = (int(v) for v in holes[0][:4])
        if hh < 0.25 * h or abs(hx - 1 + hw / 2 - w / 2) > 0.1 * w or abs(hy - 1 + hh / 2 - h / 2) > 0.1 * h:
            continue
        likeness = min(float((shape & t).sum() / (shape | t).sum()) for t in (shape[:, ::-1], shape[::-1]))
        if likeness >= 0.8:
            return ("0", likeness)
    return _read_crossed_zero(crop_bgr)


def read_lone_seven(crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
    """Tell a single 7 that a line reader took for a 1 (T-0322).

    A 7 is wide at the top and stands on a narrow foot left of its middle. The foot of a 1 is under its right edge,
    or is a wide base. The confidence is how much of its width the top fills. In slanted type the top fills less of
    it, so there a top about twice as wide as the foot counts too; the small flag of a slanted 1 is far narrower.
    """
    for shape in _lone_shapes(crop_bgr):
        h, w = shape.shape
        rows = shape.sum(axis=1)
        end, foot = max(1, h // 8), shape[-max(1, h // 5) :].sum(axis=0)
        top, bottom = float(np.median(rows[:end])), float(np.median(rows[-end:]))
        if bottom > 0.6 * w or float((np.arange(w) * foot).sum() / foot.sum()) >= 0.5 * w:
            continue
        if top >= 0.7 * w:
            return ("7", top / w)
        if top >= 0.55 * w and top >= 1.7 * bottom:
            return ("7", min(1.0, top / (2 * bottom)))
    return (None, 0.0)


def read_lone_bar(crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
    """Tell a 1 printed as a plain bar, in a crop that only ever holds a count (T-0322).

    Line readers aren't sure whether it is a 1, an I or a rule. The slit of a tall 0 is a bar as well, but as bright
    as the background. The confidence is how much of its box the bar fills.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return (None, 0.0)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    middle, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    on_light = float(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]))) > middle
    for shape in _lone_shapes(crop_bgr, light=not on_light, dark=on_light):
        h, w = shape.shape
        if w <= 0.35 * h and shape.mean() >= 0.85:
            return ("1", float(shape.mean()))
    return (None, 0.0)


def read_double_one(crop_bgr: np.ndarray, text: Optional[str]) -> Tuple[Optional[str], float]:
    """Tell an 11 that a line reader took for a Roman two or was unsure of (T-0322).

    `text` is what the line reader made of the crop, and has to be one or two upright strokes under any name. The crop
    must then show two tall, narrow shapes of the same height that look alike and are no 7. Their likeness is the
    confidence.
    """
    strokes = "".join(unicodedata.normalize("NFKC", text or "").split())
    if len(strokes) not in (1, 2) or set(strokes) - set("1Il|") or crop_bgr is None or crop_bgr.size == 0:
        return (None, 0.0)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    height, width = gray.shape
    middle, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]))) > middle:
        gray, middle = 255 - gray, 255 - middle
    bright = float(np.median(gray[gray > middle])) if (gray > middle).any() else middle
    # The feet of two serif 1s can touch, so the ink is also cut closer to its own color.
    for cut in (middle, (middle + bright) / 2):
        count, labels, stats, _ = cv2.connectedComponentsWithStats((gray > cut).astype(np.uint8), connectivity=4)
        found = [(tuple(int(v) for v in stats[i][:4]), i) for i in range(1, count) if stats[i][3] >= 0.35 * height]
        if len(found) != 2 or any(x == 0 or y == 0 or x + w == width or y + h == height for (x, y, w, h), _ in found):
            continue
        shapes = [labels[y : y + h, x : x + w] == i for (x, y, w, h), i in sorted(found)]
        (y1, h1), (y2, h2) = ((y, h) for (_, y, _, h), _ in sorted(found))
        if abs(y1 - y2) > 0.1 * h1 or abs(h1 - h2) > 0.1 * h1 or any(s.shape[1] > 0.6 * s.shape[0] for s in shapes):
            continue
        first, second = shapes
        if abs(first.shape[1] - second.shape[1]) > 0.25 * first.shape[1]:
            continue
        second = cv2.resize(second.astype(np.uint8), first.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        likeness = float((first & second).sum() / (first | second).sum())
        views = [np.where(s[..., None], 255, 0).astype(np.uint8).repeat(3, axis=2) for s in shapes]
        if likeness >= 0.8 and not any(
            read_lone_seven(cv2.copyMakeBorder(v, 9, 9, 9, 9, cv2.BORDER_CONSTANT))[0] for v in views
        ):
            return ("11", likeness)
    return (None, 0.0)


def read_lone_digit(
    read_line: Callable[[np.ndarray], Tuple[Optional[str], float]], crop_bgr: np.ndarray
) -> Tuple[Optional[str], float]:
    """Read a crop holding one digit, which line readers often skip, by showing it three times in a row (T-0322).

    The three copies have to come back as the same digit, otherwise nothing is returned.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return (None, 0.0)
    text, conf = read_line(np.hstack([crop_bgr] * 3))
    text = "".join((text or "").split())
    if text.isascii() and text.isdigit() and text == text[0] * 3:
        return (text[0], conf)
    return (None, 0.0)


class AppleVisionEngine:
    """Tier 3 Apple Vision (`ocrmac`, `.accurate`) for Draft IGNs and Post-Game tables.

    Uses a dedicated restartable worker subprocess on macOS (`use_worker=True`) so ObjC
    autorelease pools stay bounded and a silent Vision session can be restarted cleanly
    into a fresh OS process without restarting DraftVision (T-0247).
    """

    def __init__(
        self,
        *,
        recognition_level: str = "accurate",
        unit: str = "line",
        confidence_threshold: float = 0.0,
        use_worker: bool = True,
        empty_restart_threshold: int = 12,
        request_timeout_s: float = 30.0,
        worker_cmd: Optional[Sequence[str]] = None,
    ) -> None:
        self.recognition_level = recognition_level
        self.unit = unit
        self.confidence_threshold = confidence_threshold
        self.use_worker = use_worker
        self.empty_restart_threshold = max(1, int(empty_restart_threshold))
        self.request_timeout_s = max(0.05, float(request_timeout_s))
        self._worker_cmd: Optional[List[str]] = list(worker_cmd) if worker_cmd is not None else None
        self.total_reads: int = 0
        self.empty_reads: int = 0
        self.consecutive_empty_reads: int = 0
        self.restarts: int = 0
        self.timeouts: int = 0
        self._proc: Optional[subprocess.Popen[bytes]] = None
        atexit.register(self.close)

    def _should_use_worker(self) -> bool:
        if not self.use_worker:
            return False
        if self._worker_cmd is not None:
            return True
        if sys.platform != "darwin" or os.environ.get("DRAFTVISION_CI_LINUX") == "1":
            return False
        # Allow unit tests that monkeypatch sys.modules["ocrmac"] to run in-process deterministically.
        mod = sys.modules.get("ocrmac")
        if mod is not None and getattr(mod, "__file__", None) is None:
            return False
        return True

    def _start_worker(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = self._worker_cmd or [sys.executable, "-m", "draftvision.ocr.vision_worker"]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        return self._proc

    def close(self, *, force_kill: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
        except OSError:
            pass
        if proc.poll() is None:
            if force_kill:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            else:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass

    def restart(self, *, force_kill: bool = False) -> None:
        """Terminate and reset the Vision worker process so the next read gets a fresh Vision session (T-0247, T-0313)."""
        self.close(force_kill=force_kill)
        self.consecutive_empty_reads = 0
        self.restarts += 1

    @staticmethod
    def _read_exact(stream: Any, n: int, *, deadline: Optional[float] = None) -> bytes:
        buf = bytearray()
        fd: Optional[int] = None
        if deadline is not None and hasattr(stream, "fileno"):
            try:
                fd = int(stream.fileno())
            except (OSError, ValueError):
                fd = None
        while len(buf) < n:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("vision worker request timed out")
                if fd is not None:
                    ready, _, _ = select.select([fd], [], [], remaining)
                    if not ready:
                        raise TimeoutError("vision worker request timed out")
                    chunk = os.read(fd, n - len(buf))
                else:
                    chunk = stream.read(n - len(buf))
            else:
                chunk = stream.read(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def _write_all(stream: Any, data: bytes, *, deadline: float) -> None:
        """Write `data` to the worker's stdin, never blocking past `deadline` (T-0330).

        A worker that hangs before reading its input fills the pipe, and a blocking write would then wait forever.
        """
        fd: Optional[int] = None
        if hasattr(stream, "fileno"):
            try:
                fd = int(stream.fileno())
            except (OSError, ValueError):
                fd = None
        if fd is None:
            stream.write(data)
            stream.flush()
            return
        os.set_blocking(fd, False)
        view = memoryview(data)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or not select.select([], [fd], [], remaining)[1]:
                raise TimeoutError("vision worker request timed out")
            try:
                view = view[os.write(fd, view) :]
            except BlockingIOError:
                continue

    def _read_boxes_in_worker(self, crop_bgr: np.ndarray, *, upscale: float) -> List[OCRBox]:
        contig = np.ascontiguousarray(crop_bgr)
        req = {
            "shape": contig.shape,
            "dtype": str(contig.dtype),
            "bytes": contig.tobytes(),
            "upscale": float(upscale),
            "recognition_level": self.recognition_level,
            "unit": self.unit,
            "confidence_threshold": self.confidence_threshold,
        }
        payload = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
        for attempt in range(2):
            proc = self._start_worker()
            assert proc.stdin is not None and proc.stdout is not None
            deadline = time.monotonic() + self.request_timeout_s
            try:
                self._write_all(proc.stdin, struct.pack(">I", len(payload)) + payload, deadline=deadline)
                hdr = self._read_exact(proc.stdout, 4, deadline=deadline)
                if not hdr:
                    raise EOFError("vision worker closed stdout")
                (resp_len,) = struct.unpack(">I", hdr)
                resp_bytes = self._read_exact(proc.stdout, resp_len, deadline=deadline)
                if not resp_bytes:
                    raise EOFError("vision worker truncated response")
                status, data = pickle.loads(resp_bytes)
                if status != "ok":
                    raise RuntimeError(f"vision worker error: {data}")
                return [OCRBox(text=t, confidence=c, bbox=b) for t, c, b in data]
            except TimeoutError:
                self.timeouts += 1
                self.restart(force_kill=True)
                if attempt == 1:
                    return []
            except Exception:
                self.restart()
                if attempt == 1:
                    return []
        return []

    def _read_boxes_in_process(self, crop_bgr: np.ndarray, *, upscale: float) -> List[OCRBox]:
        from ocrmac import ocrmac

        img = crop_bgr
        if upscale != 1.0:
            img = cv2.resize(
                img,
                (max(1, int(round(img.shape[1] * upscale))), max(1, int(round(img.shape[0] * upscale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        raw = ocrmac.OCR(
            pil_img,
            framework="vision",
            recognition_level=self.recognition_level,
            confidence_threshold=self.confidence_threshold,
            detail=True,
            unit=self.unit,
        ).recognize(px=True)

        inv = 1.0 / upscale
        boxes: List[OCRBox] = []
        for text, conf, bbox in raw or []:
            cleaned = str(text).strip()
            if not cleaned:
                continue
            # ocrmac.recognize(px=True) returns top-left pixel corners (x1, y1, x2, y2).
            x1, y1, x2, y2 = (float(v) * inv for v in bbox)
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            boxes.append(OCRBox(text=cleaned, confidence=float(conf), bbox=(max(0.0, x1), max(0.0, y1), bw, bh)))
        boxes.sort(key=lambda b: (round(b.bbox[1] / 12.0), b.bbox[0]))
        return boxes

    def read_boxes(self, crop_bgr: np.ndarray, *, upscale: float = 1.0) -> List[OCRBox]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []

        self.total_reads += 1
        if self._should_use_worker():
            boxes = self._read_boxes_in_worker(crop_bgr, upscale=upscale)
        else:
            boxes = self._read_boxes_in_process(crop_bgr, upscale=upscale)

        boxes = [replace(box, text=latin_if_lookalike(box.text)) for box in boxes]
        if not boxes:
            self.empty_reads += 1
            self.consecutive_empty_reads += 1
            if self.consecutive_empty_reads >= self.empty_restart_threshold:
                self.restart()
        else:
            self.consecutive_empty_reads = 0
        return boxes

    def read_crops_parallel(
        self,
        crops: Dict[str, np.ndarray],
        *,
        max_workers: int = 4,
        upscale: float = 1.0,
    ) -> Dict[str, List[OCRBox]]:
        """Read named crops on one thread in deterministic key order for repeatable Vision output (T-0213)."""
        if not crops:
            return {}
        return {key: self.read_boxes(crops[key], upscale=upscale) for key in sorted(crops)}
