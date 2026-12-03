"""Tier 2 RapidOCR (NEON) and Tier 3 Apple Vision (ocrmac) wrappers plus pure HUD text parsers."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

_CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:;.]\s*(\d{2})(?!\d)")
_GOLD_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*([kK])?")


@dataclass(frozen=True)
class OCRBox:
    text: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x, y, w, h) in crop pixels


def parse_game_clock(text: Optional[str]) -> Optional[float]:
    """Parse broadcast game clock (`MM:SS`, allowing spaces like `06 : 12`) to seconds."""
    if not text:
        return None
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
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
    if "," in cleaned and "k" not in cleaned.lower():
        digits = re.sub(r"[^\d]", "", cleaned)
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

    def __init__(self, *, glyph_size: Tuple[int, int] = (16, 24)) -> None:
        self.glyph_size = glyph_size
        # Keyed by roi_key -> char -> (normalized float32 template, binary float32 mask)
        self._templates: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    @staticmethod
    def _binarize(crop_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        # Broadcast HUD digits are bright text on a dark bar.
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Ensure foreground is white (minority pixels).
        if float((binary > 0).mean()) > 0.65:
            binary = 255 - binary
        return binary

    @staticmethod
    def _segment_glyphs(binary: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        h, w = binary.shape[:2]
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        boxes: List[Tuple[int, int, int, int]] = []
        for lbl in range(1, n_labels):
            x, y, bw, bh, area = (int(stats[lbl, i]) for i in range(5))
            if area < 6 or bh < max(4, int(h * 0.20)) or bw > int(w * 0.9):
                continue
            boxes.append((x, y, bw, bh))
        boxes.sort(key=lambda b: b[0])
        return [(x, binary[y : y + bh, x : x + bw]) for x, y, bw, bh in boxes]

    def _encode_glyph(self, glyph: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        resized = cv2.resize(glyph, self.glyph_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        mean = float(resized.mean())
        std = float(resized.std()) + 1e-6
        norm = (resized - mean) / std
        mask = (resized >= 128.0).astype(np.float32)
        return (norm, mask)

    def learn(self, roi_key: str, crop_bgr: np.ndarray, text: str) -> bool:
        """Learn pure-digit character templates when segmented glyph heights and count match."""
        cleaned = re.sub(r"\s+", "", text)
        if not cleaned or not cleaned.isdigit():
            return False
        binary = self._binarize(crop_bgr)
        glyphs = self._segment_glyphs(binary)
        if len(glyphs) != len(cleaned):
            return False
        h = binary.shape[0]
        if any(g_img.shape[0] < max(6, int(h * 0.40)) for _, g_img in glyphs):
            return False
        bank = self._templates.setdefault(roi_key, {})
        for ch, (_, g_img) in zip(cleaned, glyphs):
            norm, mask = self._encode_glyph(g_img)
            if ch in bank:
                prev_norm, prev_mask = bank[ch]
                blended = 0.7 * prev_norm + 0.3 * norm
                blended = (blended - float(blended.mean())) / (float(blended.std()) + 1e-6)
                blended_mask = (0.7 * prev_mask + 0.3 * mask >= 0.5).astype(np.float32)
                bank[ch] = (blended, blended_mask)
            else:
                bank[ch] = (norm, mask)
        return True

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

        n_pix = float(self.glyph_size[0] * self.glyph_size[1])
        chars: List[str] = []
        scores: List[float] = []
        for _, g_img in glyphs:
            query_norm, query_mask = self._encode_glyph(g_img)
            best_ch = None
            best_s = -1.0
            best_iou = 0.0
            second_s = -1.0
            for ch, (tmpl_norm, tmpl_mask) in bank.items():
                s = float((query_norm * tmpl_norm).sum() / n_pix)
                if s > best_s:
                    second_s = best_s
                    best_s = s
                    best_ch = ch
                    inter = float((query_mask * tmpl_mask).sum())
                    union = float(((query_mask + tmpl_mask) > 0.0).sum()) + 1e-6
                    best_iou = inter / union
                elif s > second_s:
                    second_s = s
            if best_ch is None or best_s < min_score or best_iou < min_iou:
                return (None, 0.0)
            if len(bank) >= 2 and (best_s - second_s) < min_margin:
                return (None, 0.0)
            chars.append(best_ch)
            scores.append(best_s)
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


class AppleVisionEngine:
    """Tier 3 Apple Vision (`ocrmac`, `.accurate`) for Draft IGNs and Post-Game tables."""

    def __init__(
        self,
        *,
        recognition_level: str = "accurate",
        unit: str = "line",
        confidence_threshold: float = 0.0,
    ) -> None:
        self.recognition_level = recognition_level
        self.unit = unit
        self.confidence_threshold = confidence_threshold

    def read_boxes(self, crop_bgr: np.ndarray, *, upscale: float = 1.0) -> List[OCRBox]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []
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
        h_orig = crop_bgr.shape[0]
        boxes: List[OCRBox] = []
        for text, conf, bbox in raw or []:
            cleaned = str(text).strip()
            if not cleaned:
                continue
            bx, by, bw, bh = (float(v) * inv for v in bbox)
            # Apple Vision returns bottom-left y origin; convert to top-left image y.
            y_top = max(0.0, h_orig - (by + bh))
            boxes.append(OCRBox(text=cleaned, confidence=float(conf), bbox=(bx, y_top, bw, bh)))
        boxes.sort(key=lambda b: (round(b.bbox[1] / 12.0), b.bbox[0]))
        return boxes

    def read_crops_parallel(
        self,
        crops: Dict[str, np.ndarray],
        *,
        max_workers: int = 4,
        upscale: float = 1.0,
    ) -> Dict[str, List[OCRBox]]:
        if not crops:
            return {}
        if len(crops) == 1 or max_workers <= 1:
            return {k: self.read_boxes(v, upscale=upscale) for k, v in crops.items()}
        results: Dict[str, List[OCRBox]] = {}
        with ThreadPoolExecutor(max_workers=min(max_workers, len(crops))) as pool:
            futures = {
                key: pool.submit(self.read_boxes, img, upscale=upscale)
                for key, img in crops.items()
            }
            for key, fut in futures.items():
                results[key] = fut.result()
        return results
