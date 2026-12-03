"""Draft screen OCR (teams, 10 IGNs, 10 picks, 10 bans) and canonical HeroResolver."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import asdict, dataclass, field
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

FUZZY_EDIT1_DISCOUNT = 0.85
PREFIX_DISCOUNT = 0.75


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

    def resolve_with_kind(
        self,
        raw: Optional[str],
        *,
        allow_fuzzy: bool = True,
        allow_prefix: bool = False,
    ) -> Tuple[Optional[str], str, float]:
        """Resolve `raw` to `(canonical_name, match_kind, confidence_multiplier)`."""
        if not raw:
            return (None, "none", 0.0)
        key = normalise_hero_key(raw)
        if not key or key in PLACEHOLDERS:
            return (None, "none", 0.0)

        if key in self._extra:
            return (self._extra[key], "exact", 1.0)

        key = ALIASES.get(key, key)
        if key in self._by_key:
            return (self._by_key[key], "exact", 1.0)

        if allow_fuzzy and len(key) >= 5:
            ed1 = [canon for hkey, canon in self._by_key.items() if _edit_distance_at_most_one(key, hkey)]
            if len(ed1) == 1:
                return (ed1[0], "fuzzy_edit1", FUZZY_EDIT1_DISCOUNT)

        if allow_prefix and len(key) >= 4:
            if key in self._prefix_memo:
                cached = self._prefix_memo[key]
                if cached is None:
                    self.unresolved[raw] = self.unresolved.get(raw, 0) + 1
                    return (None, "none", 0.0)
                return (cached, "prefix", PREFIX_DISCOUNT)
            candidates = sorted({canon for hkey, canon in self._by_key.items() if hkey.startswith(key)})
            if len(candidates) == 1:
                self._prefix_memo[key] = candidates[0]
                return (candidates[0], "prefix", PREFIX_DISCOUNT)
            if len(candidates) > 1:
                self.ambiguous[raw] = candidates
            self._prefix_memo[key] = None

        self.unresolved[raw] = self.unresolved.get(raw, 0) + 1
        return (None, "none", 0.0)

    def resolve(
        self,
        raw: Optional[str],
        *,
        allow_fuzzy: bool = True,
        allow_prefix: bool = False,
    ) -> Optional[str]:
        hero, _, _ = self.resolve_with_kind(raw, allow_fuzzy=allow_fuzzy, allow_prefix=allow_prefix)
        return hero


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
            canonical = resolver.resolve(png.stem, allow_fuzzy=False, allow_prefix=False)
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
    hero_match_kind: Optional[str] = None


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
    blue_ban_confidences: List[Optional[float]] = field(default_factory=lambda: [None] * 5)
    red_ban_confidences: List[Optional[float]] = field(default_factory=lambda: [None] * 5)
    blue_team_confidence: Optional[float] = None
    red_team_confidence: Optional[float] = None

    def as_dict(self) -> Dict:
        return {
            "blue_team": self.blue_team,
            "red_team": self.red_team,
            "blue_team_confidence": self.blue_team_confidence,
            "red_team_confidence": self.red_team_confidence,
            "blue_picks": [asdict(s) for s in self.blue_picks],
            "red_picks": [asdict(s) for s in self.red_picks],
            "blue_bans": list(self.blue_bans),
            "red_bans": list(self.red_bans),
            "blue_ban_confidences": list(self.blue_ban_confidences),
            "red_ban_confidences": list(self.red_ban_confidences),
            "fp_picks": self.fp_picks,
            "fp_full": self.fp_full,
            "fp_unordered": self.fp_unordered,
        }


_NOISE_PATTERNS = re.compile(r"^(pick/ban|rate|last|\d+(\.\d+)?%|best of \d+|game \d+)$", re.IGNORECASE)


def parse_card_ocr_boxes(
    boxes: Sequence[OCRBox],
    resolver: HeroResolver,
) -> Tuple[Optional[str], Optional[float], Optional[str], Optional[float], Optional[str]]:
    """
    Separate a single draft card's footer OCR lines into `(ign, ign_conf, hero, hero_conf, hero_match_kind)`.

    In MLBB draft cards, the IGN sits above the hero label. When >= 2 clean lines are present,
    only the bottom hero-label line is passed through `HeroResolver` (never the IGN line, so
    IGNs like `Fred`, `Nathan`, or `Haya` are never turned into hero names). When only 1 clean
    line is present, it is treated as a hero only on an exact canonical match (never fuzzy/prefix).
    """
    clean = [
        b for b in boxes
        if b.text.strip() and not _NOISE_PATTERNS.match(b.text.strip())
    ]
    if not clean:
        return (None, None, None, None, None)

    # Sort by bottom edge (y + h) because overlapping IGN and hero-label OCR boxes on some
    # overlays share y1 ~= 0 while the hero label consistently extends lower in the footer.
    ordered = sorted(clean, key=lambda b: (b.bbox[1] + b.bbox[3], b.bbox[1]))
    if len(ordered) >= 2:
        hero_box = ordered[-1]
        ign_box = ordered[-2]
        ign = ign_box.text.strip()
        ign_conf = round(ign_box.confidence, 4)

        hero, kind, mult = resolver.resolve_with_kind(
            hero_box.text.strip(),
            allow_fuzzy=True,
            allow_prefix=False,
        )
        if hero is not None:
            return (ign, ign_conf, hero, round(hero_box.confidence * mult, 4), kind)
        # Bottom line did not resolve as a hero -> keep it as IGN if closer to footer, hero stays None.
        return (ign, ign_conf, None, None, None)

    # Single text line: require exact canonical match to classify as hero, else preserve as IGN.
    only = ordered[0]
    hero, kind, mult = resolver.resolve_with_kind(
        only.text.strip(),
        allow_fuzzy=False,
        allow_prefix=False,
    )
    if hero is not None:
        return (None, None, hero, round(only.confidence * mult, 4), kind)
    return (only.text.strip(), round(only.confidence, 4), None, None, None)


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


def _null_colliding_picks(picks_by_side: Dict[str, List[DraftSlot]]) -> None:
    """Null out any hero picked more than once in the same frame (ADR-0007)."""
    counts: Dict[str, int] = {}
    for side in ("blue", "red"):
        for slot in picks_by_side[side]:
            if slot.hero is not None:
                counts[slot.hero] = counts.get(slot.hero, 0) + 1
    dups = {h for h, c in counts.items() if c > 1}
    if not dups:
        return
    for side in ("blue", "red"):
        picks_by_side[side] = [
            DraftSlot(
                side=s.side,
                slot=s.slot,
                ign=s.ign,
                hero=None,
                ign_confidence=s.ign_confidence,
                hero_confidence=None,
                hero_match_kind=None,
            )
            if s.hero in dups
            else s
            for s in picks_by_side[side]
        ]


def _null_colliding_bans(
    picks_by_side: Dict[str, List[DraftSlot]],
    bans_by_side: Dict[str, List[Optional[str]]],
    ban_confs_by_side: Dict[str, List[Optional[float]]],
) -> None:
    """Null out any ban that duplicates another ban or collides with a picked hero (ADR-0007)."""
    picked = {
        s.hero for side in ("blue", "red") for s in picks_by_side[side] if s.hero is not None
    }
    ban_counts: Dict[str, int] = {}
    for side in ("blue", "red"):
        for hero in bans_by_side[side]:
            if hero is not None:
                ban_counts[hero] = ban_counts.get(hero, 0) + 1

    for side in ("blue", "red"):
        for idx, hero in enumerate(bans_by_side[side]):
            if hero is not None and (hero in picked or ban_counts.get(hero, 0) > 1):
                bans_by_side[side][idx] = None
                ban_confs_by_side[side][idx] = None


def parse_draft_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    resolver: HeroResolver,
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
    matcher: Optional[PortraitTemplateMatcher] = None,
    hero_classifier: Optional[Callable[[np.ndarray], Tuple[Optional[str], float]]] = None,
    ban_min_score: float = 0.58,
    ban_min_margin: float = 0.04,
) -> DraftResult:
    """Extract team names (with confidences), 10 IGNs, 10 picks, and 10 bans from a 1080p Draft frame."""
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

    def _clean_team(boxes: Sequence[OCRBox]) -> Tuple[Optional[str], Optional[float]]:
        valid = [b for b in boxes if b.text.strip() and not _NOISE_PATTERNS.match(b.text.strip())]
        if not valid:
            return (None, None)
        name = " ".join(b.text.strip() for b in valid)
        conf = round(min(b.confidence for b in valid), 4)
        return (name, conf)

    blue_team, blue_team_conf = _clean_team(ocr_results.get("blue_team_name", ()))
    red_team, red_team_conf = _clean_team(ocr_results.get("red_team_name", ()))

    picks_by_side: Dict[str, List[DraftSlot]] = {"blue": [], "red": []}
    for side in ("blue", "red"):
        for idx in range(5):
            ign, ign_conf, hero, hero_conf, match_kind = parse_card_ocr_boxes(
                ocr_results.get(f"{side}_footer_{idx}", ()),
                resolver,
            )
            if hero is None:
                card = card_crops[f"{side}_card_{idx}"]
                portrait = card[: int(card.shape[0] * 0.78), :]
                if hero_classifier is not None:
                    c_hero, c_conf = hero_classifier(portrait)
                    resolved_c = resolver.resolve(c_hero, allow_fuzzy=False, allow_prefix=False)
                    if resolved_c is not None:
                        hero, hero_conf, match_kind = resolved_c, round(float(c_conf), 4), "classifier"
                elif matcher is not None:
                    m_hero, m_conf = matcher.match(portrait)
                    if m_hero is not None:
                        hero, hero_conf, match_kind = m_hero, m_conf, "portrait_ncc"
            picks_by_side[side].append(
                DraftSlot(
                    side=side,
                    slot=idx,
                    ign=ign,
                    hero=hero,
                    ign_confidence=ign_conf,
                    hero_confidence=hero_conf,
                    hero_match_kind=match_kind,
                )
            )

    bans_by_side: Dict[str, List[Optional[str]]] = {"blue": [None] * 5, "red": [None] * 5}
    ban_confs_by_side: Dict[str, List[Optional[float]]] = {"blue": [None] * 5, "red": [None] * 5}
    if matcher is not None:
        for side in ("blue", "red"):
            x1, y1, x2, y2 = profile.get("draft", f"{side}_bans").to_pixels(w, h)
            ban_strip = frame_bgr[y1:y2, x1:x2]
            for idx, b_crop in enumerate(_split_horizontal(ban_strip, 5)):
                m_hero, m_conf = matcher.match(b_crop, min_score=ban_min_score, min_margin=ban_min_margin)
                if m_hero is not None:
                    bans_by_side[side][idx] = m_hero
                    ban_confs_by_side[side][idx] = m_conf

    _null_colliding_picks(picks_by_side)
    _null_colliding_bans(picks_by_side, bans_by_side, ban_confs_by_side)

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
        blue_ban_confidences=ban_confs_by_side["blue"],
        red_ban_confidences=ban_confs_by_side["red"],
        blue_team_confidence=blue_team_conf,
        red_team_confidence=red_team_conf,
    )


def aggregate_draft_sequence(
    draft_frames: Sequence[Tuple[float, DraftResult]],
    *,
    resolver: Optional[HeroResolver] = None,
    swap_override_conf: float = 0.80,
) -> DraftResult:
    """Merge multiple Draft frames into one post-swap DraftResult (Phase 3).

    - Team names, IGNs, and bans keep their highest-confidence read across frames.
    - Player heroes prefer later high-confidence reads (>= `swap_override_conf`) when a hero
      changes across frames so post-swap final countdown frames override pre-swap picks, while
      filling any unread (`None`) slots from earlier reads.
    - Runs duplicate-pick and ban-collision guards and recomputes canonical fingerprints.
    """
    if not draft_frames:
        raise ValueError("draft_frames must not be empty")

    ordered = sorted(draft_frames, key=lambda item: item[0])
    best_bt: Optional[str] = None
    best_bt_c: Optional[float] = None
    best_rt: Optional[str] = None
    best_rt_c: Optional[float] = None

    ign_best: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float]]] = {}
    hero_best: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float], Optional[str], float]] = {}
    ban_best: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float]]] = {}

    for ts, dr in ordered:
        if dr.blue_team is not None and (
            best_bt is None or (dr.blue_team_confidence or 0.0) >= (best_bt_c or -1.0)
        ):
            best_bt, best_bt_c = dr.blue_team, dr.blue_team_confidence
        if dr.red_team is not None and (
            best_rt is None or (dr.red_team_confidence or 0.0) >= (best_rt_c or -1.0)
        ):
            best_rt, best_rt_c = dr.red_team, dr.red_team_confidence

        for slot in (*dr.blue_picks, *dr.red_picks):
            key = (slot.side, slot.slot)
            if slot.ign is not None:
                cur_ign, cur_ic = ign_best.get(key, (None, None))
                if cur_ign is None or (slot.ign_confidence or 0.0) >= (cur_ic or -1.0):
                    ign_best[key] = (slot.ign, slot.ign_confidence)
            if slot.hero is not None:
                cur_h, cur_hc, cur_mk, cur_ts = hero_best.get(key, (None, None, None, -1.0))
                new_hc = slot.hero_confidence or 0.0
                if cur_h is None:
                    hero_best[key] = (slot.hero, slot.hero_confidence, slot.hero_match_kind, ts)
                elif slot.hero == cur_h:
                    best_hc = slot.hero_confidence if new_hc >= (cur_hc or -1.0) else cur_hc
                    best_mk = slot.hero_match_kind if new_hc >= (cur_hc or -1.0) else cur_mk
                    hero_best[key] = (slot.hero, best_hc, best_mk, max(cur_ts, ts))
                else:
                    # Hero changed across frames: allow a confident later post-swap frame to override!
                    if new_hc >= swap_override_conf or new_hc > (cur_hc or -1.0):
                        hero_best[key] = (slot.hero, slot.hero_confidence, slot.hero_match_kind, ts)

        for side, bans, confs in (
            ("blue", dr.blue_bans, dr.blue_ban_confidences),
            ("red", dr.red_bans, dr.red_ban_confidences),
        ):
            for idx, b_hero in enumerate(bans):
                if b_hero is None:
                    continue
                b_conf = confs[idx] if idx < len(confs) else None
                cur_b, cur_bc = ban_best.get((side, idx), (None, None))
                if cur_b is None or (b_conf or 0.0) >= (cur_bc or -1.0):
                    ban_best[(side, idx)] = (b_hero, b_conf)

    # Same-side post-swap deduplication: if a hero moved from an earlier slot to a
    # later slot on the same team, clear the stale earlier slot instead of nulling both.
    for side in ("blue", "red"):
        by_hero: Dict[str, List[Tuple[int, float]]] = {}
        for idx in range(5):
            h, _, _, h_ts = hero_best.get((side, idx), (None, None, None, -1.0))
            if h is not None:
                by_hero.setdefault(h, []).append((idx, h_ts))
        for h, occ in by_hero.items():
            if len(occ) <= 1:
                continue
            max_ts = max(t for _, t in occ)
            newest = [idx for idx, t in occ if t == max_ts]
            if len(newest) == 1:
                for idx, t in occ:
                    if t < max_ts:
                        hero_best.pop((side, idx), None)

    picks_by_side: Dict[str, List[DraftSlot]] = {"blue": [], "red": []}
    for side in ("blue", "red"):
        for idx in range(5):
            ign, ic = ign_best.get((side, idx), (None, None))
            hero, hc, mk, _ = hero_best.get((side, idx), (None, None, None, -1.0))
            picks_by_side[side].append(
                DraftSlot(
                    side=side,
                    slot=idx,
                    ign=ign,
                    hero=hero,
                    ign_confidence=ic,
                    hero_confidence=hc,
                    hero_match_kind=mk,
                )
            )

    bans_by_side: Dict[str, List[Optional[str]]] = {
        side: [ban_best.get((side, i), (None, None))[0] for i in range(5)]
        for side in ("blue", "red")
    }
    ban_confs_by_side: Dict[str, List[Optional[float]]] = {
        side: [ban_best.get((side, i), (None, None))[1] for i in range(5)]
        for side in ("blue", "red")
    }

    _null_colliding_picks(picks_by_side)
    _null_colliding_bans(picks_by_side, bans_by_side, ban_confs_by_side)

    fps = draft_fingerprints(
        [s.hero for s in picks_by_side["blue"]],
        [s.hero for s in picks_by_side["red"]],
        bans_by_side["blue"],
        bans_by_side["red"],
        resolver=resolver,
    )
    return DraftResult(
        blue_team=best_bt,
        red_team=best_rt,
        blue_picks=picks_by_side["blue"],
        red_picks=picks_by_side["red"],
        blue_bans=bans_by_side["blue"],
        red_bans=bans_by_side["red"],
        fp_picks=fps.fp_picks,
        fp_full=fps.fp_full,
        fp_unordered=fps.fp_unordered,
        blue_ban_confidences=ban_confs_by_side["blue"],
        red_ban_confidences=ban_confs_by_side["red"],
        blue_team_confidence=best_bt_c,
        red_team_confidence=best_rt_c,
    )


def save_draft_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    draft: DraftResult,
    *,
    vod_time_s: float,
    profile_name: Optional[str] = None,
    source_url: Optional[str] = None,
) -> None:
    """Persist Draft OCR output idempotently, keeping higher-confidence reads and nulling cross-frame conflicts."""
    if vod_time_s is None or vod_time_s < 0.0:
        raise ValueError(f"vod_time_s must be a non-negative float, got {vod_time_s!r}")

    conn.execute(
        """
        INSERT INTO vod_matches (
            match_id, source_url, profile_name, blue_team, red_team,
            blue_team_confidence, red_team_confidence, fp_picks, fp_full, fp_unordered
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id) DO UPDATE SET
            source_url=COALESCE(vod_matches.source_url, excluded.source_url),
            profile_name=COALESCE(excluded.profile_name, vod_matches.profile_name),
            blue_team=CASE
                WHEN excluded.blue_team IS NOT NULL AND (
                    vod_matches.blue_team IS NULL
                    OR COALESCE(excluded.blue_team_confidence, -1.0) >= COALESCE(vod_matches.blue_team_confidence, -1.0)
                ) THEN excluded.blue_team
                ELSE vod_matches.blue_team
            END,
            blue_team_confidence=CASE
                WHEN excluded.blue_team IS NOT NULL AND (
                    vod_matches.blue_team IS NULL
                    OR COALESCE(excluded.blue_team_confidence, -1.0) >= COALESCE(vod_matches.blue_team_confidence, -1.0)
                ) THEN excluded.blue_team_confidence
                ELSE vod_matches.blue_team_confidence
            END,
            red_team=CASE
                WHEN excluded.red_team IS NOT NULL AND (
                    vod_matches.red_team IS NULL
                    OR COALESCE(excluded.red_team_confidence, -1.0) >= COALESCE(vod_matches.red_team_confidence, -1.0)
                ) THEN excluded.red_team
                ELSE vod_matches.red_team
            END,
            red_team_confidence=CASE
                WHEN excluded.red_team IS NOT NULL AND (
                    vod_matches.red_team IS NULL
                    OR COALESCE(excluded.red_team_confidence, -1.0) >= COALESCE(vod_matches.red_team_confidence, -1.0)
                ) THEN excluded.red_team_confidence
                ELSE vod_matches.red_team_confidence
            END,
            fp_picks=COALESCE(excluded.fp_picks, vod_matches.fp_picks),
            fp_full=COALESCE(excluded.fp_full, vod_matches.fp_full),
            fp_unordered=COALESCE(excluded.fp_unordered, vod_matches.fp_unordered)
        """,
        (
            match_id,
            source_url,
            profile_name,
            draft.blue_team,
            draft.red_team,
            draft.blue_team_confidence,
            draft.red_team_confidence,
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
                ign=CASE
                    WHEN excluded.ign IS NOT NULL AND (
                        vod_players.ign IS NULL
                        OR COALESCE(excluded.ign_confidence, -1.0) >= COALESCE(vod_players.ign_confidence, -1.0)
                    ) THEN excluded.ign
                    ELSE vod_players.ign
                END,
                ign_confidence=CASE
                    WHEN excluded.ign IS NOT NULL AND (
                        vod_players.ign IS NULL
                        OR COALESCE(excluded.ign_confidence, -1.0) >= COALESCE(vod_players.ign_confidence, -1.0)
                    ) THEN excluded.ign_confidence
                    ELSE vod_players.ign_confidence
                END,
                hero=CASE
                    WHEN excluded.hero IS NOT NULL AND (
                        vod_players.hero IS NULL
                        OR COALESCE(excluded.hero_confidence, -1.0) >= COALESCE(vod_players.hero_confidence, -1.0)
                    ) THEN excluded.hero
                    ELSE vod_players.hero
                END,
                hero_confidence=CASE
                    WHEN excluded.hero IS NOT NULL AND (
                        vod_players.hero IS NULL
                        OR COALESCE(excluded.hero_confidence, -1.0) >= COALESCE(vod_players.hero_confidence, -1.0)
                    ) THEN excluded.hero_confidence
                    ELSE vod_players.hero_confidence
                END
            """,
            (match_id, slot.side, slot.slot, slot.ign, slot.hero, slot.hero_confidence, slot.ign_confidence),
        )
        if slot.hero:
            conn.execute(
                """
                INSERT INTO vod_events (
                    match_id, event_type, game_clock_s, vod_time_s, side, actor_slot,
                    actor_hero, confidence, dedup_key, payload_json
                ) VALUES (?, 'DRAFT_PICK', NULL, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, dedup_key) DO UPDATE SET
                    actor_hero=CASE
                        WHEN excluded.actor_hero IS NOT NULL AND (
                            vod_events.actor_hero IS NULL
                            OR COALESCE(excluded.confidence, -1.0) >= COALESCE(vod_events.confidence, -1.0)
                        ) THEN excluded.actor_hero
                        ELSE vod_events.actor_hero
                    END,
                    confidence=CASE
                        WHEN excluded.actor_hero IS NOT NULL AND (
                            vod_events.actor_hero IS NULL
                            OR COALESCE(excluded.confidence, -1.0) >= COALESCE(vod_events.confidence, -1.0)
                        ) THEN excluded.confidence
                        ELSE vod_events.confidence
                    END,
                    payload_json=CASE
                        WHEN excluded.actor_hero IS NOT NULL AND (
                            vod_events.actor_hero IS NULL
                            OR COALESCE(excluded.confidence, -1.0) >= COALESCE(vod_events.confidence, -1.0)
                        ) THEN COALESCE(excluded.payload_json, vod_events.payload_json)
                        ELSE vod_events.payload_json
                    END
                """,
                (
                    match_id,
                    vod_time_s,
                    slot.side,
                    slot.slot,
                    slot.hero,
                    slot.hero_confidence,
                    f"draft_pick:{slot.side}:{slot.slot}",
                    json.dumps({"match_kind": slot.hero_match_kind}) if slot.hero_match_kind else None,
                ),
            )

    for side, bans, confs in (
        ("blue", draft.blue_bans, draft.blue_ban_confidences),
        ("red", draft.red_bans, draft.red_ban_confidences),
    ):
        for idx, hero in enumerate(bans):
            if hero:
                ban_conf = confs[idx] if idx < len(confs) else None
                conn.execute(
                    """
                    INSERT INTO vod_events (
                        match_id, event_type, game_clock_s, vod_time_s, side, actor_slot,
                        actor_hero, confidence, dedup_key
                    ) VALUES (?, 'DRAFT_BAN', NULL, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(match_id, dedup_key) DO UPDATE SET
                        actor_hero=CASE
                            WHEN excluded.actor_hero IS NOT NULL AND (
                                vod_events.actor_hero IS NULL
                                OR COALESCE(excluded.confidence, -1.0) >= COALESCE(vod_events.confidence, -1.0)
                            ) THEN excluded.actor_hero
                            ELSE vod_events.actor_hero
                        END,
                        confidence=CASE
                            WHEN excluded.actor_hero IS NOT NULL AND (
                                vod_events.actor_hero IS NULL
                                OR COALESCE(excluded.confidence, -1.0) >= COALESCE(vod_events.confidence, -1.0)
                            ) THEN excluded.confidence
                            ELSE vod_events.confidence
                        END
                    """,
                    (match_id, vod_time_s, side, idx, hero, ban_conf, f"draft_ban:{side}:{idx}"),
                )

    # Cross-frame conflict guard (ADR-0007): null any hero picked in >1 slot, and drop any
    # ban that duplicates another ban or collides with a picked hero across frames.
    pick_rows = conn.execute(
        "SELECT side, slot, hero FROM vod_players WHERE match_id = ? AND hero IS NOT NULL",
        (match_id,),
    ).fetchall()
    pick_counts: Dict[str, int] = {}
    for _, _, hero in pick_rows:
        pick_counts[hero] = pick_counts.get(hero, 0) + 1
    dup_picks = {h for h, c in pick_counts.items() if c > 1}
    if dup_picks:
        for dup_h in dup_picks:
            conn.execute(
                "UPDATE vod_players SET hero = NULL, hero_confidence = NULL WHERE match_id = ? AND hero = ?",
                (match_id, dup_h),
            )
            conn.execute(
                "DELETE FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_PICK' AND actor_hero = ?",
                (match_id, dup_h),
            )

    final_pick_rows = conn.execute(
        "SELECT side, slot, hero FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    picked_set = {hero for _, _, hero in final_pick_rows if hero is not None}

    ban_rows = conn.execute(
        "SELECT dedup_key, side, actor_slot, actor_hero FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_BAN'",
        (match_id,),
    ).fetchall()
    ban_counts: Dict[str, int] = {}
    for _, _, _, hero in ban_rows:
        if hero is not None:
            ban_counts[hero] = ban_counts.get(hero, 0) + 1
    for dedup_key, _, _, hero in ban_rows:
        if hero is not None and (hero in picked_set or ban_counts.get(hero, 0) > 1):
            conn.execute(
                "DELETE FROM vod_events WHERE match_id = ? AND dedup_key = ?",
                (match_id, dedup_key),
            )

    # Recompute canonical fingerprints from the resolved cross-frame state.
    final_blue_picks: List[Optional[str]] = [None] * 5
    final_red_picks: List[Optional[str]] = [None] * 5
    for side, slot_idx, hero in final_pick_rows:
        if side == "blue" and 0 <= slot_idx < 5:
            final_blue_picks[slot_idx] = hero
        elif side == "red" and 0 <= slot_idx < 5:
            final_red_picks[slot_idx] = hero

    final_ban_rows = conn.execute(
        "SELECT side, actor_slot, actor_hero FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_BAN'",
        (match_id,),
    ).fetchall()
    final_blue_bans: List[Optional[str]] = [None] * 5
    final_red_bans: List[Optional[str]] = [None] * 5
    for side, slot_idx, hero in final_ban_rows:
        if slot_idx is not None and 0 <= slot_idx < 5:
            if side == "blue":
                final_blue_bans[slot_idx] = hero
            elif side == "red":
                final_red_bans[slot_idx] = hero

    fps = draft_fingerprints(final_blue_picks, final_red_picks, final_blue_bans, final_red_bans)
    conn.execute(
        "UPDATE vod_matches SET fp_picks = ?, fp_full = ?, fp_unordered = ? WHERE match_id = ?",
        (fps.fp_picks, fps.fp_full, fps.fp_unordered, match_id),
    )
    conn.commit()
