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
