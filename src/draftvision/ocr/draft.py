"""Draft screen OCR (teams, 10 IGNs, 10 picks, 10 bans) and canonical HeroResolver."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.ocr.engines import AppleVisionEngine, OCRBox
from draftvision.profiles import LayoutProfile
from draftvision.schema import draft_fingerprints

ALIASES: Dict[str, str] = {
    "popolkupa": "popolandkupa",
    "yinsunshin": "yisunshin",
    "changee": "change",
    "zhuxin": "zhuxin",
    "xborge": "xborg",
    "luoyi": "luoyi",
}

PLACEHOLDERS = {"transparent", "default", "tbd", "unknown", "none"}


def normalise_hero_key(value: str) -> str:
    text = unicodedata.normalize("NFKD", value)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", text.lower())


class HeroResolver:
    """Normalizes broadcast OCR or slug hero names onto canonical DraftPicks hero names."""

    def __init__(
        self,
        canonical_names: Iterable[str],
        extra_aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        self.canonical = list(canonical_names)
        self._by_key: Dict[str, str] = {normalise_hero_key(name): name for name in self.canonical}
        self._extra: Dict[str, str] = {}
        for alias, target in (extra_aliases or {}).items():
            resolved = self._by_key.get(normalise_hero_key(target))
            if resolved is not None:
                self._extra[normalise_hero_key(alias)] = resolved
        self.unresolved: Dict[str, int] = {}
        self.ambiguous: Dict[str, List[str]] = {}
        self._prefix_memo: Dict[str, Optional[str]] = {}

    @classmethod
    def from_catalog(cls, catalog_path: Path | str) -> "HeroResolver":
        payload = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        names = [h["name"] for h in payload.get("heroes", []) if h.get("name")]
        return cls(names)

    def resolve(self, raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        key = normalise_hero_key(raw)
        if not key or key in PLACEHOLDERS:
            return None

        if key in self._extra:
            return self._extra[key]

        key = ALIASES.get(key, key)
        if key in self._by_key:
            return self._by_key[key]

        # Single-character OCR typo tolerance only when length >= 5 and uniquely closest (edit distance 1).
        if len(key) >= 5:
            ed1 = [canon for hkey, canon in self._by_key.items() if _edit_distance_at_most_one(key, hkey)]
            if len(ed1) == 1:
                return ed1[0]

        if len(key) >= 4:
            if key in self._prefix_memo:
                cached = self._prefix_memo[key]
                if cached is None:
                    self.unresolved[raw] = self.unresolved.get(raw, 0) + 1
                return cached
            candidates = sorted({canon for hkey, canon in self._by_key.items() if hkey.startswith(key)})
            if len(candidates) == 1:
                self._prefix_memo[key] = candidates[0]
                return candidates[0]
            if len(candidates) > 1:
                self.ambiguous[raw] = candidates
            self._prefix_memo[key] = None

        self.unresolved[raw] = self.unresolved.get(raw, 0) + 1
        return None


def _edit_distance_at_most_one(a: str, b: str) -> bool:
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    short, long_s = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_s):
        if short[i] == long_s[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


class PortraitTemplateMatcher:
    """Circular-masked NCC matcher against locally synced Rone Arena hero portraits."""

    def __init__(
        self,
        heroes_dir: Path | str,
        resolver: HeroResolver,
        *,
        size: int = 48,
    ) -> None:
        self.size = size
        self._templates: List[Tuple[str, np.ndarray]] = []
        self._mask = self._build_circular_mask(size)
        root = Path(heroes_dir)
        if not root.exists():
            return
        for png in sorted(root.glob("*.png")):
            canonical = resolver.resolve(png.stem)
            if not canonical:
                continue
            img = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if img is None:
                continue
            resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
            self._templates.append((canonical, self._normalize(gray)))

    @staticmethod
    def _build_circular_mask(size: int) -> np.ndarray:
        yy, xx = np.ogrid[:size, :size]
        center = (size - 1) / 2.0
        radius = size * 0.42
        return ((xx - center) ** 2 + (yy - center) ** 2) <= radius**2

    def _normalize(self, gray: np.ndarray) -> np.ndarray:
        vals = gray[self._mask]
        mean = float(vals.mean())
        std = float(vals.std()) + 1e-6
        norm = np.zeros_like(gray, dtype=np.float32)
        norm[self._mask] = (vals - mean) / std
        return norm

    def match(
        self,
        crop_bgr: np.ndarray,
        *,
        min_score: float = 0.58,
        min_margin: float = 0.04,
    ) -> Tuple[Optional[str], float]:
        if not self._templates or crop_bgr is None or crop_bgr.size == 0:
            return (None, 0.0)
        resized = cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if float(gray[self._mask].std()) < 8.0:
            return (None, 0.0)
        query = self._normalize(gray)
        n_pix = float(self._mask.sum())

        best_hero: Optional[str] = None
        best_score = -1.0
        second_score = -1.0
        for hero, tmpl in self._templates:
            score = float((query * tmpl).sum() / n_pix)
            if score > best_score:
                second_score = best_score
                best_score = score
                best_hero = hero
            elif score > second_score:
                second_score = score

        if best_hero is None or best_score < min_score or (best_score - second_score) < min_margin:
            return (None, max(0.0, round(best_score, 4)))
        return (best_hero, min(1.0, round(best_score, 4)))


@dataclass(frozen=True)
class DraftSlot:
    side: str
    slot: int
    ign: Optional[str]
    hero: Optional[str]
    ign_confidence: Optional[float]
    hero_confidence: Optional[float]


@dataclass(frozen=True)
class DraftResult:
    blue_team: Optional[str]
    red_team: Optional[str]
    blue_picks: List[DraftSlot]
    red_picks: List[DraftSlot]
    blue_bans: List[Optional[str]]
    red_bans: List[Optional[str]]
    fp_picks: Optional[str]
    fp_full: Optional[str]
    fp_unordered: Optional[str] = None

    def as_dict(self) -> Dict:
        return {
            "blue_team": self.blue_team,
            "red_team": self.red_team,
            "blue_picks": [asdict(s) for s in self.blue_picks],
            "red_picks": [asdict(s) for s in self.red_picks],
            "blue_bans": list(self.blue_bans),
            "red_bans": list(self.red_bans),
            "fp_picks": self.fp_picks,
            "fp_full": self.fp_full,
            "fp_unordered": self.fp_unordered,
        }


_NOISE_PATTERNS = re.compile(r"^(pick/ban|rate|last|\d+(\.\d+)?%|best of \d+|game \d+)$", re.IGNORECASE)


def parse_card_ocr_boxes(
    boxes: Sequence[OCRBox],
    resolver: HeroResolver,
) -> Tuple[Optional[str], Optional[float], Optional[str], Optional[float]]:
    """
    Separate a single draft card's footer OCR lines into `(ign, ign_conf, hero, hero_conf)`.

    Hero names are matched strictly through `HeroResolver`. Remaining clean text lines
    closest above the hero label are selected as player IGN.
    """
    hero: Optional[str] = None
    hero_conf: Optional[float] = None
    hero_y: Optional[float] = None
    non_hero: List[OCRBox] = []

    for box in boxes:
        text = box.text.strip()
        if not text or _NOISE_PATTERNS.match(text):
            continue
        resolved = resolver.resolve(text)
        if resolved is not None:
            if hero is None or box.bbox[1] >= (hero_y or -1.0):
                hero = resolved
                hero_conf = round(box.confidence, 4)
                hero_y = box.bbox[1]
        else:
            non_hero.append(box)

    ign: Optional[str] = None
    ign_conf: Optional[float] = None
    if non_hero:
        # Prefer the text line closest above the hero label (or bottommost text if hero OCR missed).
        above = [b for b in non_hero if hero_y is None or b.bbox[1] <= hero_y]
        pool = above if above else non_hero
        chosen = max(pool, key=lambda b: b.bbox[1])
        ign = chosen.text.strip()
        ign_conf = round(chosen.confidence, 4)

    return (ign, ign_conf, hero, hero_conf)


def _split_horizontal(crop: np.ndarray, count: int) -> List[np.ndarray]:
    w = crop.shape[1]
    slices: List[np.ndarray] = []
    for i in range(count):
        x1 = int(round(i * w / count))
        x2 = int(round((i + 1) * w / count))
        slices.append(crop[:, x1:max(x1 + 1, x2)])
    return slices


def _split_vertical(crop: np.ndarray, count: int) -> List[np.ndarray]:
    h = crop.shape[0]
    slices: List[np.ndarray] = []
    for i in range(count):
        y1 = int(round(i * h / count))
        y2 = int(round((i + 1) * h / count))
        slices.append(crop[y1:max(y1 + 1, y2), :])
    return slices


def parse_draft_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    resolver: HeroResolver,
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
    matcher: Optional[PortraitTemplateMatcher] = None,
    hero_classifier: Optional[Callable[[np.ndarray], Tuple[Optional[str], float]]] = None,
) -> DraftResult:
    """Extract team names, 10 IGNs, 10 picks, and 10 bans from a 1080p Draft screen frame."""
    h, w = frame_bgr.shape[:2]
    vision = vision_engine or AppleVisionEngine(recognition_level="accurate", unit="line")

    crops: Dict[str, np.ndarray] = {}
    for team_key in ("blue_team_name", "red_team_name"):
        x1, y1, x2, y2 = profile.get("draft", team_key).to_pixels(w, h)
        crops[team_key] = frame_bgr[y1:y2, x1:x2]

    card_crops: Dict[str, np.ndarray] = {}
    is_bottom_dock = profile.draft_layout == "bottom_dock"
    for side in ("blue", "red"):
        x1, y1, x2, y2 = profile.get("draft", f"{side}_picks").to_pixels(w, h)
        panel = frame_bgr[y1:y2, x1:x2]
        cards = _split_horizontal(panel, 5) if is_bottom_dock else _split_vertical(panel, 5)
        for idx, card in enumerate(cards):
            card_crops[f"{side}_card_{idx}"] = card
            if is_bottom_dock:
                footer_y = int(card.shape[0] * 0.78)
                crops[f"{side}_footer_{idx}"] = card[footer_y:, :]
            else:
                crops[f"{side}_footer_{idx}"] = card

    ocr_results = vision.read_crops_parallel(crops, max_workers=4, upscale=3.0)

    def _clean_team(boxes: Sequence[OCRBox]) -> Optional[str]:
        parts = [b.text.strip() for b in boxes if b.text.strip() and not _NOISE_PATTERNS.match(b.text.strip())]
        return " ".join(parts) if parts else None

    blue_team = _clean_team(ocr_results.get("blue_team_name", ()))
    red_team = _clean_team(ocr_results.get("red_team_name", ()))

    picks_by_side: Dict[str, List[DraftSlot]] = {"blue": [], "red": []}
    for side in ("blue", "red"):
        for idx in range(5):
            ign, ign_conf, hero, hero_conf = parse_card_ocr_boxes(
                ocr_results.get(f"{side}_footer_{idx}", ()),
                resolver,
            )
            if hero is None:
                card = card_crops[f"{side}_card_{idx}"]
                portrait = card[: int(card.shape[0] * 0.78), :]
                if hero_classifier is not None:
                    c_hero, c_conf = hero_classifier(portrait)
                    resolved_c = resolver.resolve(c_hero)
                    if resolved_c is not None:
                        hero, hero_conf = resolved_c, round(float(c_conf), 4)
                elif matcher is not None:
                    m_hero, m_conf = matcher.match(portrait)
                    if m_hero is not None:
                        hero, hero_conf = m_hero, m_conf
            picks_by_side[side].append(
                DraftSlot(
                    side=side,
                    slot=idx,
                    ign=ign,
                    hero=hero,
                    ign_confidence=ign_conf,
                    hero_confidence=hero_conf,
                )
            )

    bans_by_side: Dict[str, List[Optional[str]]] = {"blue": [None] * 5, "red": [None] * 5}
    if matcher is not None:
        for side in ("blue", "red"):
            x1, y1, x2, y2 = profile.get("draft", f"{side}_bans").to_pixels(w, h)
            ban_strip = frame_bgr[y1:y2, x1:x2]
            for idx, b_crop in enumerate(_split_horizontal(ban_strip, 5)):
                m_hero, _ = matcher.match(b_crop, min_score=0.52, min_margin=0.03)
                bans_by_side[side][idx] = m_hero

    fps = draft_fingerprints(
        [s.hero for s in picks_by_side["blue"]],
        [s.hero for s in picks_by_side["red"]],
        bans_by_side["blue"],
        bans_by_side["red"],
        resolver=resolver,
    )

    return DraftResult(
        blue_team=blue_team,
        red_team=red_team,
        blue_picks=picks_by_side["blue"],
        red_picks=picks_by_side["red"],
        blue_bans=bans_by_side["blue"],
        red_bans=bans_by_side["red"],
        fp_picks=fps.fp_picks,
        fp_full=fps.fp_full,
        fp_unordered=fps.fp_unordered,
    )


def save_draft_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    draft: DraftResult,
    *,
    vod_time_s: float = 0.0,
    profile_name: Optional[str] = None,
    source_url: Optional[str] = None,
) -> None:
    """Persist Draft OCR output into `vod_matches`, `vod_players`, and `vod_events`."""
    conn.execute(
        """
        INSERT INTO vod_matches (match_id, source_url, profile_name, blue_team, red_team, fp_picks, fp_full, fp_unordered)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id) DO UPDATE SET
            blue_team=excluded.blue_team,
            red_team=excluded.red_team,
            fp_picks=excluded.fp_picks,
            fp_full=excluded.fp_full,
            fp_unordered=excluded.fp_unordered
        """,
        (
            match_id,
            source_url,
            profile_name,
            draft.blue_team,
            draft.red_team,
            draft.fp_picks,
            draft.fp_full,
            draft.fp_unordered,
        ),
    )

    for slot in (*draft.blue_picks, *draft.red_picks):
        conn.execute(
            """
            INSERT INTO vod_players (match_id, side, slot, ign, hero, hero_confidence, ign_confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, side, slot) DO UPDATE SET
                ign=excluded.ign,
                hero=excluded.hero,
                hero_confidence=excluded.hero_confidence,
                ign_confidence=excluded.ign_confidence
            """,
            (match_id, slot.side, slot.slot, slot.ign, slot.hero, slot.hero_confidence, slot.ign_confidence),
        )
        if slot.hero:
            conn.execute(
                """
                INSERT INTO vod_events (match_id, event_type, game_clock_s, vod_time_s, side, actor_slot, actor_hero, confidence, dedup_key)
                VALUES (?, 'DRAFT_PICK', NULL, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, dedup_key) DO NOTHING
                """,
                (match_id, vod_time_s, slot.side, slot.slot, slot.hero, slot.hero_confidence, f"draft_pick:{slot.side}:{slot.slot}"),
            )

    for side, bans in (("blue", draft.blue_bans), ("red", draft.red_bans)):
        for idx, hero in enumerate(bans):
            if hero:
                conn.execute(
                    """
                    INSERT INTO vod_events (match_id, event_type, game_clock_s, vod_time_s, side, actor_slot, actor_hero, confidence, dedup_key)
                    VALUES (?, 'DRAFT_BAN', NULL, ?, ?, ?, ?, NULL, ?)
                    ON CONFLICT(match_id, dedup_key) DO NOTHING
                    """,
                    (match_id, vod_time_s, side, idx, hero, f"draft_ban:{side}:{idx}"),
                )
    conn.commit()
