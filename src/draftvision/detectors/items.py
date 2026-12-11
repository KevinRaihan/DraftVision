"""Live ITEM_BOUGHT / ITEM_UPGRADED / ITEM_SOLD detector with 2-stage boot disambiguation and build-path diffing."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from draftvision.catalog.sync import EquipmentEntry
from draftvision.events import VodEvent


def _norm_name(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.lower()).split())


class ItemCatalogIndex:
    """In-memory index over the 152 active MLBB items with transitive build-path reachability."""

    def __init__(self, items: Sequence[EquipmentEntry]) -> None:
        self.by_id: Dict[int, EquipmentEntry] = {item.equip_id: item for item in items}
        self.by_name_norm: Dict[str, EquipmentEntry] = {
            _norm_name(item.name): item for item in items
        }
        self._ancestors_cache: Dict[int, Set[int]] = {}
        self.boot_ids: Set[int] = {
            item.equip_id
            for item in items
            if item.equip_type_name in ("Movement", "Roam", "Jungle")
        }
        self.plain_boot_ids: Set[int] = {
            item.equip_id
            for item in items
            if item.equip_type_name == "Movement"
        }
        self.base_boot_of: Dict[int, int] = {}
        self.variants_of_base: Dict[int, List[int]] = {}
        for base_id in sorted(self.plain_boot_ids):
            base_item = self.by_id[base_id]
            if _norm_name(base_item.name) == "boots":
                # Tier-1 Boots (1301) variants are Tier-1 Roaming/Hunter's Speed Boots built directly from 1301.
                variants = [base_id] + [
                    item.equip_id
                    for item in items
                    if item.equip_type_name in ("Roam", "Jungle")
                    and (base_id in item.components or item.tier == 1)
                ]
            else:
                variants = [base_id] + [
                    t for t in base_item.builds_into if t in self.by_id
                ]
            self.variants_of_base[base_id] = variants
            for vid in variants:
                self.base_boot_of[vid] = base_id

    @classmethod
    def from_catalog_json(cls, path: Path | str) -> "ItemCatalogIndex":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = [
            EquipmentEntry(
                equip_id=int(e["equip_id"]),
                name=str(e["name"]),
                equip_type=str(e.get("equip_type", "")),
                equip_type_name=str(e.get("equip_type_name", "")),
                tier=int(e["tier"]),
                category=str(e["category"]),
                builds_into=tuple(int(x) for x in e.get("builds_into", ())),
                components=tuple(int(x) for x in e.get("components", ())),
                icon_url=str(e.get("icon_url", "")),
            )
            for e in raw.get("equipment", [])
        ]
        return cls(entries)

    def ancestors(self, equip_id: int) -> Set[int]:
        """All transitive component `equip_id`s that can upgrade into `equip_id`."""
        if equip_id in self._ancestors_cache:
            return self._ancestors_cache[equip_id]
        visited: Set[int] = set()
        queue = deque(self.by_id[equip_id].components if equip_id in self.by_id else ())
        while queue:
            cid = queue.popleft()
            if cid in visited or cid not in self.by_id:
                continue
            visited.add(cid)
            for parent_comp in self.by_id[cid].components:
                if parent_comp not in visited:
                    queue.append(parent_comp)
        self._ancestors_cache[equip_id] = visited
        return visited

    def is_ancestor(self, component_id: int, target_id: int) -> bool:
        return component_id in self.ancestors(target_id)

    def match_name(self, ocr_text: str) -> Optional[EquipmentEntry]:
        key = _norm_name(ocr_text)
        if not key:
            return None
        if key in self.by_name_norm:
            return self.by_name_norm[key]
        # Substring match only when the query is a unique substring of a longer canonical name
        # (never `n in key`, which turns 1-letter OCR errors like "Rapid Bootss" into "Boots").
        if len(key) >= 6:
            hits = [item for n, item in self.by_name_norm.items() if key in n]
            if len(hits) == 1:
                return hits[0]
        return None


@dataclass(frozen=True)
class SlotMatch:
    slot_idx: int
    equip_id: Optional[int]
    item_name: Optional[str]
    item_tier: Optional[int]
    confidence: float
    is_empty: bool


@dataclass
class ItemPurchaseEvent:
    side: str
    slot: Optional[int]
    hero: Optional[str]
    equip_id: int
    item_name: str
    item_tier: Optional[int]
    action: str  # 'bought' | 'upgraded' | 'sold' | 'unknown'
    source: str  # 'inventory_grid' | 'toast' | 'reconciled'
    replaced_equip_ids: Tuple[int, ...]
    game_clock_s: Optional[float]
    vod_time_s: float
    team_gold: Optional[int]
    confidence: float
    dedup_key: str
    hud_slot: Optional[int] = None

    def as_dict(self) -> Dict:
        return asdict(self)

    def to_vod_event(self) -> VodEvent:
        ev_map = {"bought": "ITEM_BOUGHT", "upgraded": "ITEM_UPGRADED", "sold": "ITEM_SOLD", "unknown": "ITEM_SEEN"}
        return VodEvent(
            event_type=ev_map[self.action],
            game_clock_s=self.game_clock_s,
            vod_time_s=self.vod_time_s,
            side=self.side,
            actor_slot=self.slot,
            actor_hero=self.hero,
            confidence=self.confidence,
            dedup_key=self.dedup_key,
            payload={
                "equip_id": self.equip_id,
                "item_name": self.item_name,
                "item_tier": self.item_tier,
                "action": self.action,
                "source": self.source,
                "replaced_equip_ids": list(self.replaced_equip_ids),
                "team_gold": self.team_gold,
            },
        )


def is_empty_item_slot(crop_bgr: np.ndarray) -> bool:
    """Fast (<0.01 ms) variance + saturation gate skipping unoccupied inventory slots."""
    if crop_bgr is None or crop_bgr.size == 0:
        return True
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 12.0:
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 1].mean()) < 22.0:
            return True
    return False


class ItemTemplateMatcher:
    """
    152-item NCC + HSV matcher with 2-stage boot/blessing disambiguation.

    Stage 1 ranks candidates by interior circular NCC + HSV histogram similarity.
    When the leading candidate is a boot variant, Stage 2 locks onto the base boot
    silhouette first, filters Jungle boots by Retribution ownership, and scores the
    blessing corner/aura ring to separate Roam/Jungle/plain boots cleanly.
    """

    def __init__(
        self,
        items_dir: Path | str,
        catalog: ItemCatalogIndex,
        *,
        size: int = 32,
    ) -> None:
        self.catalog = catalog
        self.size = size
        self._full_mask = self._circle_mask(size, 0.44)
        self._center_mask = self._circle_mask(size, 0.32)
        # Roam/Jungle boot blessing badge sits in the top-right quadrant (verified on live icons).
        self._badge_mask = self._rect_mask(size, x1_f=0.47, y1_f=0.06, x2_f=0.94, y2_f=0.66)

        self._full_templates: Dict[int, np.ndarray] = {}
        self._center_templates: Dict[int, np.ndarray] = {}
        self._badge_templates: Dict[int, np.ndarray] = {}
        self._badge_rgb_vecs: Dict[int, np.ndarray] = {}
        self._hists: Dict[int, np.ndarray] = {}
        self._badge_hists: Dict[int, np.ndarray] = {}

        root = Path(items_dir)
        if not root.exists():
            return
        for png in sorted(root.glob("*.png")):
            if not png.stem.isdigit():
                continue
            eid = int(png.stem)
            if eid not in catalog.by_id:
                continue
            img = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if img is None:
                continue
            resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            self._full_templates[eid] = self._norm_bgr(resized, self._full_mask)
            self._center_templates[eid] = self._norm_bgr(resized, self._center_mask)
            self._badge_templates[eid] = self._norm_bgr(resized, self._badge_mask)
            self._badge_rgb_vecs[eid] = self._unit_rgb(resized, self._badge_mask)
            self._hists[eid] = self._hsv_hist(resized, self._full_mask)
            self._badge_hists[eid] = self._hsv_hist(resized, self._badge_mask)

    @staticmethod
    def _circle_mask(size: int, radius_frac: float) -> np.ndarray:
        yy, xx = np.ogrid[:size, :size]
        c = (size - 1) / 2.0
        return ((xx - c) ** 2 + (yy - c) ** 2) <= (size * radius_frac) ** 2

    @staticmethod
    def _rect_mask(size: int, x1_f: float, y1_f: float, x2_f: float, y2_f: float) -> np.ndarray:
        mask = np.zeros((size, size), dtype=bool)
        x1, x2 = int(round(size * x1_f)), int(round(size * x2_f))
        y1, y2 = int(round(size * y1_f)), int(round(size * y2_f))
        mask[y1:y2, x1:x2] = True
        return mask

    @staticmethod
    def _norm_bgr(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        arr = img_bgr.astype(np.float32)
        vals = arr[mask]
        mean = vals.mean(axis=0)
        std = vals.std(axis=0) + 1e-6
        out = np.zeros_like(arr, dtype=np.float32)
        out[mask] = (vals - mean) / std
        return out

    @staticmethod
    def _unit_rgb(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        vec = img_bgr[mask].astype(np.float32).flatten()
        norm = float(np.linalg.norm(vec)) + 1e-6
        return vec / norm

    @staticmethod
    def _hsv_hist(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask_u8 = (mask.astype(np.uint8) * 255)
        hist = cv2.calcHist([hsv], [0, 1], mask_u8, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, norm_type=cv2.NORM_L2)
        return hist.flatten()

    def _score_candidate(
        self,
        q_full: np.ndarray,
        q_hist: np.ndarray,
        eid: int,
    ) -> float:
        n_pix = float(self._full_mask.sum()) * 3.0
        ncc = float((q_full * self._full_templates[eid]).sum() / n_pix)
        hcorr = float(np.dot(q_hist, self._hists[eid]))
        return 0.65 * ncc + 0.35 * hcorr

    def _disambiguate_boot(
        self,
        resized: np.ndarray,
        *,
        player_spell: Optional[str] = None,
    ) -> Tuple[Optional[int], float, float]:
        q_center = self._norm_bgr(resized, self._center_mask)
        q_badge = self._norm_bgr(resized, self._badge_mask)
        q_badge_hist = self._hsv_hist(resized, self._badge_mask)
        n_center = float(self._center_mask.sum()) * 3.0
        n_badge = float(self._badge_mask.sum()) * 3.0

        # Stage 2a: find best plain base boot silhouette from center pixels.
        best_base: Optional[int] = None
        best_base_s = -1.0
        for base_id in sorted(self.catalog.plain_boot_ids):
            if base_id not in self._center_templates:
                continue
            s = float((q_center * self._center_templates[base_id]).sum() / n_center)
            if s > best_base_s:
                best_base_s = s
                best_base = base_id

        if best_base is None:
            return (None, 0.0, 0.0)

        # Stage 2b: score variants of `best_base` on the top-right blessing badge + full appearance.
        variants = self.catalog.variants_of_base.get(best_base, [best_base])
        filtered: List[int] = []
        for vid in variants:
            if vid not in self._full_templates:
                continue
            cat = self.catalog.by_id[vid].category
            if player_spell == "Retribution" and cat == "roam_boot":
                continue
            if player_spell is not None and player_spell != "Retribution" and cat == "jungle_boot":
                continue
            filtered.append(vid)
        if not filtered:
            filtered = [v for v in variants if v in self._full_templates]

        q_full = self._norm_bgr(resized, self._full_mask)
        q_hist = self._hsv_hist(resized, self._full_mask)
        q_badge_rgb = self._unit_rgb(resized, self._badge_mask)
        scored: List[Tuple[float, int]] = []
        for vid in filtered:
            full_s = self._score_candidate(q_full, q_hist, vid)
            badge_ncc = float((q_badge * self._badge_templates[vid]).sum() / n_badge)
            badge_hist = float(np.dot(q_badge_hist, self._badge_hists[vid]))
            badge_rgb = float(np.dot(q_badge_rgb, self._badge_rgb_vecs[vid]))
            combined = 0.20 * full_s + 0.25 * badge_ncc + 0.30 * badge_hist + 0.25 * badge_rgb
            scored.append((combined, vid))
        scored.sort(reverse=True)
        top_s, top_id = scored[0]
        margin = (top_s - scored[1][0]) if len(scored) >= 2 else top_s
        return (top_id, top_s, margin)

    def match_slot(
        self,
        crop_bgr: np.ndarray,
        slot_idx: int = 0,
        *,
        min_score: float = 0.78,
        min_margin: float = 0.08,
        player_spell: Optional[str] = None,
        prior_inventory: Optional[Collection[int]] = None,
    ) -> SlotMatch:
        if is_empty_item_slot(crop_bgr):
            return SlotMatch(slot_idx, None, None, None, 0.0, True)
        if not self._full_templates:
            return SlotMatch(slot_idx, None, None, None, 0.0, False)

        resized = cv2.resize(crop_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        q_full = self._norm_bgr(resized, self._full_mask)
        q_hist = self._hsv_hist(resized, self._full_mask)

        scored: List[Tuple[float, int]] = []
        for eid in self._full_templates:
            s = self._score_candidate(q_full, q_hist, eid)
            scored.append((s, eid))
        scored.sort(reverse=True)

        top_s, top_id = scored[0]
        second_s = scored[1][0] if len(scored) >= 2 else 0.0
        margin = top_s - second_s

        # 2-stage boot/blessing disambiguation when top candidate is in the 64-boot family.
        effective_margin = min_margin
        if top_id in self.catalog.boot_ids:
            boot_id, boot_s, boot_margin = self._disambiguate_boot(
                resized, player_spell=player_spell
            )
            if boot_id is not None:
                top_id, top_s, margin = boot_id, boot_s, boot_margin
                effective_margin = min(min_margin, 0.03)

        # Build-path tie-breaker for confusable T2 -> T3 pairs when prior_inventory holds a component.
        if prior_inventory and margin < effective_margin and len(scored) >= 2:
            c1, c2 = scored[0][1], scored[1][1]
            c1_valid = any(self.catalog.is_ancestor(old_id, c1) for old_id in prior_inventory)
            c2_valid = any(self.catalog.is_ancestor(old_id, c2) for old_id in prior_inventory)
            if c1_valid and not c2_valid and top_s >= min_score:
                margin = effective_margin
            elif c2_valid and not c1_valid and second_s >= min_score:
                top_id, top_s, margin = c2, second_s, effective_margin

        if top_s < min_score or margin < effective_margin:
            return SlotMatch(slot_idx, None, None, None, max(0.0, round(top_s, 4)), False)

        entry = self.catalog.by_id[top_id]
        return SlotMatch(
            slot_idx=slot_idx,
            equip_id=entry.equip_id,
            item_name=entry.name,
            item_tier=entry.tier,
            confidence=min(1.0, round(top_s, 4)),
            is_empty=False,
        )


    def match_slot_with_offsets(
        self,
        frame_bgr: np.ndarray,
        box: Tuple[int, int, int, int],
        slot_idx: int,
        *,
        offsets: Sequence[int] = (-2, 0, 2),
        min_score: float = 0.62,
        min_margin: float = 0.04,
        player_spell: Optional[str] = None,
        prior_inventory: Optional[Set[int]] = None,
        extended: bool = True,
    ) -> SlotMatch:
        """Search small `(dx, dy)` pixel shifts around `box` to tolerate broadcast crop jitter.

        When the resting search fails on a non-empty slot, `extended` also walks the toast
        slide path and enlarged popup sizes (moving and zoomed toasts, T-0126).
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = box
        best: Optional[SlotMatch] = None
        for dx in offsets:
            for dy in offsets:
                cx1 = max(0, min(w - 1, x1 + dx))
                cy1 = max(0, min(h - 1, y1 + dy))
                cx2 = max(cx1 + 1, min(w, x2 + dx))
                cy2 = max(cy1 + 1, min(h, y2 + dy))
                crop = frame_bgr[cy1:cy2, cx1:cx2]
                cand = self.match_slot(
                    crop,
                    slot_idx,
                    min_score=min_score,
                    min_margin=min_margin,
                    player_spell=player_spell,
                    prior_inventory=prior_inventory,
                )
                if cand.equip_id is not None and (best is None or cand.confidence > best.confidence):
                    best = cand
        if best is not None:
            return best
        resting = frame_bgr[y1:y2, x1:x2]
        if not extended or is_empty_item_slot(resting):
            return self.match_slot(
                resting,
                slot_idx,
                min_score=min_score,
                min_margin=min_margin,
                player_spell=player_spell,
                prior_inventory=prior_inventory,
            )
        return self.match_slot_extended(
            frame_bgr,
            box,
            slot_idx,
            min_score=min_score,
            min_margin=min_margin,
            player_spell=player_spell,
        )

    def match_slot_extended(
        self,
        frame_bgr: np.ndarray,
        box: Tuple[int, int, int, int],
        slot_idx: int,
        *,
        min_score: float = 0.62,
        min_margin: float = 0.04,
        player_spell: Optional[str] = None,
    ) -> SlotMatch:
        """Search the slide path and enlarged popup sizes around `box` (moving/zoomed toasts, T-0126)."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = box
        best: Optional[SlotMatch] = None

        def consider(crop: np.ndarray) -> None:
            nonlocal best
            if crop.shape[0] < 8 or crop.shape[1] < 8:
                return
            cand = self.match_slot(
                crop,
                slot_idx,
                min_score=min_score,
                min_margin=min_margin,
                player_spell=player_spell,
            )
            if cand.equip_id is not None and (best is None or cand.confidence > best.confidence):
                best = cand

        consider(frame_bgr[y1:y2, x1:x2])
        for dx in (-8, -6, -4, -2, 0, 2, 4, 6, 8):
            for dy in (-8, -4, 0, 4, 8):
                if dx == 0 and dy == 0:
                    continue
                consider(frame_bgr[max(0, y1 + dy):min(h, y2 + dy), max(0, x1 + dx):min(w, x2 + dx)])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        half = (x2 - x1) // 2
        for zoom in (1.25, 1.5, 1.9):
            hz = int(round(half * zoom))
            consider(frame_bgr[max(0, cy - hz):cy + hz, max(0, cx - hz):cx + hz])
        if best is not None:
            return best
        return SlotMatch(slot_idx, None, None, None, 0.0, False)


def diff_inventory(
    prev: Counter,
    curr: Counter,
    catalog: ItemCatalogIndex,
) -> List[Tuple[str, int, Tuple[int, ...]]]:
    """
    Diff two inventory multisets using `targetequipid` ancestry.

    Returns a list of `(action, equip_id, replaced_equip_ids)` tuples where
    `action` is `'bought'`, `'upgraded'`, or `'sold'`. When component `c` disappears
    and an item `P` with `c in ancestors(P)` appears in the same diff window, emits
    one `('upgraded', P, (c, ...))` instead of spurious sell + buy events.
    """
    removed = Counter(prev - curr)
    added = Counter(curr - prev)
    ops: List[Tuple[str, int, Tuple[int, ...]]] = []

    # Process highest-tier additions first so T3 completions claim their T2/T1 components cleanly.
    added_ids: List[int] = []
    for eid, cnt in added.items():
        added_ids.extend([eid] * cnt)
    added_ids.sort(key=lambda eid: (-(catalog.by_id[eid].tier if eid in catalog.by_id else 0), eid))

    for new_id in added_ids:
        anc = catalog.ancestors(new_id)
        consumed: List[int] = []
        for old_id in sorted(list(removed)):
            if removed[old_id] > 0 and old_id in anc:
                removed[old_id] -= 1
                if removed[old_id] <= 0:
                    del removed[old_id]
                consumed.append(old_id)
        if consumed:
            ops.append(("upgraded", new_id, tuple(consumed)))
        else:
            ops.append(("bought", new_id, ()))

    for old_id, cnt in sorted(removed.items()):
        for _ in range(cnt):
            ops.append(("sold", old_id, ()))

    return ops


GAMEPLAY_SCENES = frozenset({"IN_GAME", "SCOREBOARD"})

_TOAST_BRIGHT_JUMP = 0.25
_TOAST_CENTER_BRIGHT = 0.30


class PlayerInventoryTracker:
    """Debounced 6-slot inventory state machine with toast reconciliation and ADR-0007 guards."""

    def __init__(
        self,
        side: str,
        slot: int,
        catalog: ItemCatalogIndex,
        *,
        hero: Optional[str] = None,
        debounce_frames: int = 2,
        toast_dedup_window_s: float = 8.0,
        midgame_baseline_clock_s: float = 120.0,
    ) -> None:
        self.side = side
        self.slot = slot
        self.canonical_slot: Optional[int] = slot
        self.hero = hero
        self.catalog = catalog
        self.debounce_frames = max(1, debounce_frames)
        self.toast_dedup_window_s = toast_dedup_window_s
        self.midgame_baseline_clock_s = midgame_baseline_clock_s

        self.confirmed: Counter = Counter()
        self._slot_items: Dict[int, Optional[int]] = {}
        self._initialized: bool = False
        self._pending_key: Optional[Tuple[Tuple[int, int], ...]] = None
        self._pending_streak: int = 0
        self._unreconciled_toast_indices: List[int] = []
        self._action_counts: Counter = Counter()
        self.events: List[ItemPurchaseEvent] = []

    def _find_reconcilable_toast(self, equip_id: int) -> Optional[int]:
        for pos, idx in enumerate(self._unreconciled_toast_indices):
            ev = self.events[idx]
            if ev.equip_id == equip_id and ev.source == "toast" and ev.action != "sold":
                self._unreconciled_toast_indices.pop(pos)
                return idx
        return None

    def _find_recent_grid_for_toast(
        self,
        equip_id: int,
        clock_s: Optional[float],
        vod_time_s: float,
    ) -> Optional[int]:
        for idx in range(len(self.events) - 1, -1, -1):
            ev = self.events[idx]
            if ev.equip_id != equip_id or ev.action == "sold" or ev.source != "inventory_grid":
                continue
            ref_t = clock_s if (clock_s is not None and ev.game_clock_s is not None) else vod_time_s
            ev_t = ev.game_clock_s if (clock_s is not None and ev.game_clock_s is not None) else ev.vod_time_s
            if abs(ref_t - ev_t) <= self.toast_dedup_window_s:
                return idx
        return None

    def _make_dedup_key(
        self,
        equip_id: int,
        action: str,
        clock_s: Optional[float],
        vod_time_s: float,
        copy_num: int,
    ) -> str:
        t_ref = clock_s if clock_s is not None else vod_time_s
        bucket = int(round((t_ref // 15.0) * 15.0))
        # T-0133: Always key on physical HUD row (`h{hud_slot}`) so pre-draft & post-draft reruns converge!
        return f"item:{self.side}:h{self.slot}:{equip_id}:{action}:c{copy_num}:t{bucket}"

    def observe_grid(
        self,
        slot_matches: Sequence[SlotMatch],
        *,
        game_clock_s: Optional[float],
        vod_time_s: float,
        team_gold: Optional[int] = None,
        scene: str = "IN_GAME",
        is_valid: bool = True,
        allow_initial_emit: bool = False,
    ) -> List[ItemPurchaseEvent]:
        """Update inventory from a 6-slot frame observation, isolating unreadable slots and invalid frames."""
        if not is_valid or scene not in GAMEPLAY_SCENES or not slot_matches:
            self._pending_key = None
            self._pending_streak = 0
            return []

        # Hold prior confirmed item on any single unreadable slot so one bad slot never freezes or sells others.
        merged_slots: Dict[int, Optional[int]] = dict(self._slot_items)
        readable_any = False
        for m in slot_matches:
            if m.is_empty:
                merged_slots[m.slot_idx] = None
                readable_any = True
            elif m.equip_id is not None:
                merged_slots[m.slot_idx] = m.equip_id
                readable_any = True
        if not readable_any:
            return []

        observed = Counter(eid for eid in merged_slots.values() if eid is not None)
        if self._initialized and observed == self.confirmed:
            self._slot_items = merged_slots
            self._pending_key = None
            self._pending_streak = 0
            return []

        key = tuple(sorted(observed.items()))
        if key == self._pending_key:
            self._pending_streak += 1
        else:
            self._pending_key = key
            self._pending_streak = 1

        if self._pending_streak < self.debounce_frames:
            return []

        # Mid-game first sight with >= 2 items establishes baseline snapshot without fabricating buys at 10:00.
        if (
            not self._initialized
            and not allow_initial_emit
            and game_clock_s is not None
            and game_clock_s >= self.midgame_baseline_clock_s
            and sum(observed.values()) >= 2
        ):
            self.confirmed = observed
            self._slot_items = merged_slots
            self._initialized = True
            self._pending_key = None
            self._pending_streak = 0
            return []

        ops = diff_inventory(self.confirmed, observed, self.catalog)
        self.confirmed = observed
        self._slot_items = merged_slots
        self._initialized = True
        self._pending_key = None
        self._pending_streak = 0

        confs = [m.confidence for m in slot_matches if m.equip_id is not None]
        mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.8

        emitted: List[ItemPurchaseEvent] = []
        for action, eid, replaced in ops:
            if action != "sold":
                existing_idx = self._find_reconcilable_toast(eid)
                if existing_idx is not None:
                    prev_ev = self.events[existing_idx]
                    earliest_clock = (
                        min(prev_ev.game_clock_s, game_clock_s)
                        if (prev_ev.game_clock_s is not None and game_clock_s is not None)
                        else (prev_ev.game_clock_s if prev_ev.game_clock_s is not None else game_clock_s)
                    )
                    prev_ev.action = action
                    prev_ev.source = "reconciled"
                    prev_ev.replaced_equip_ids = replaced or prev_ev.replaced_equip_ids
                    prev_ev.game_clock_s = earliest_clock
                    prev_ev.confidence = max(prev_ev.confidence, mean_conf)
                    continue

            self._action_counts[(eid, action)] += 1
            copy_num = self._action_counts[(eid, action)]
            entry = self.catalog.by_id[eid]
            ev = ItemPurchaseEvent(
                side=self.side,
                slot=self.canonical_slot,
                hud_slot=self.slot,
                hero=self.hero,
                equip_id=eid,
                item_name=entry.name,
                item_tier=entry.tier,
                action=action,
                source="inventory_grid",
                replaced_equip_ids=replaced,
                game_clock_s=game_clock_s,
                vod_time_s=vod_time_s,
                team_gold=team_gold,
                confidence=mean_conf,
                dedup_key=self._make_dedup_key(eid, action, game_clock_s, vod_time_s, copy_num),
            )
            self.events.append(ev)
            emitted.append(ev)
        return emitted

    def observe_toast(
        self,
        equip_id: int,
        *,
        game_clock_s: Optional[float],
        vod_time_s: float,
        confidence: float,
        team_gold: Optional[int] = None,
        scene: str = "IN_GAME",
        is_valid: bool = True,
    ) -> Optional[ItemPurchaseEvent]:
        """Ingest a floating item-completion toast, deduplicating against grid or duplicate toast frames."""
        if not is_valid or scene not in GAMEPLAY_SCENES or equip_id not in self.catalog.by_id:
            return None

        # Dedupe repeated frames of the same floating toast (toasts stay on screen ~3s).
        for idx in range(len(self.events) - 1, -1, -1):
            prev_ev = self.events[idx]
            if prev_ev.equip_id == equip_id and prev_ev.source in ("toast", "reconciled"):
                ref_t = game_clock_s if (game_clock_s is not None and prev_ev.game_clock_s is not None) else vod_time_s
                ev_t = prev_ev.game_clock_s if (game_clock_s is not None and prev_ev.game_clock_s is not None) else prev_ev.vod_time_s
                if abs(ref_t - ev_t) <= self.toast_dedup_window_s:
                    if confidence > prev_ev.confidence:
                        prev_ev.confidence = min(1.0, round(confidence, 4))
                    return None

        existing_grid_idx = self._find_recent_grid_for_toast(equip_id, game_clock_s, vod_time_s)
        if existing_grid_idx is not None:
            prev_ev = self.events[existing_grid_idx]
            earliest_clock = (
                min(prev_ev.game_clock_s, game_clock_s)
                if (prev_ev.game_clock_s is not None and game_clock_s is not None)
                else (prev_ev.game_clock_s if prev_ev.game_clock_s is not None else game_clock_s)
            )
            self.events[existing_grid_idx].source = "reconciled"
            self.events[existing_grid_idx].game_clock_s = earliest_clock
            self.events[existing_grid_idx].confidence = max(
                self.events[existing_grid_idx].confidence, min(1.0, round(confidence, 4))
            )
            return None

        self._action_counts[(equip_id, "toast")] += 1
        copy_num = self._action_counts[(equip_id, "toast")]
        entry = self.catalog.by_id[equip_id]
        # ADR-0007: a toast alone cannot tell buy from upgrade. Component items seen in the
        # inventory make it an upgrade; items without components are plain buys; the rest stay neutral.
        if not entry.components:
            action = "bought"
        elif any(c in self.confirmed for c in self.catalog.ancestors(equip_id)):
            action = "upgraded"
        else:
            action = "unknown"
        ev = ItemPurchaseEvent(
            side=self.side,
            slot=self.canonical_slot,
            hud_slot=self.slot,
            hero=self.hero,
            equip_id=equip_id,
            item_name=entry.name,
            item_tier=entry.tier,
            action=action,
            source="toast",
            replaced_equip_ids=(),
            game_clock_s=game_clock_s,
            vod_time_s=vod_time_s,
            team_gold=team_gold,
            confidence=min(1.0, round(confidence, 4)),
            dedup_key=self._make_dedup_key(equip_id, action, game_clock_s, vod_time_s, copy_num),
        )
        self.events.append(ev)
        self._unreconciled_toast_indices.append(len(self.events) - 1)
        return ev


DEFAULT_ITEM_TOAST_ROIS = {
    "item_toast_blue_slots": (0.1479, 0.3231, 0.0438, 0.4093),
    "item_toast_red_slots": (0.8083, 0.3231, 0.0438, 0.4093),
}


def get_item_toast_boxes(
    profile,
    frame_w: int,
    frame_h: int,
) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Return 5 per-player floating item-completion toast boxes per side from `profile`."""
    from draftvision.detectors.spells import extract_slot_boxes
    from draftvision.profiles import ROI

    hud_cards = profile.groups.get("hud_cards") or {}
    out: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for key, fallback_coords in DEFAULT_ITEM_TOAST_ROIS.items():
        roi = hud_cards.get(key) or ROI(*fallback_coords)
        out[key] = extract_slot_boxes(roi, frame_w, frame_h, n_slots=5)
    return out


class MatchItemToastDetector:
    """Detects live floating per-player item-completion toasts across all 10 players."""

    def __init__(
        self,
        profile,
        matcher: ItemTemplateMatcher,
        *,
        heroes: Optional[Dict[Tuple[str, int], str]] = None,
        player_spells: Optional[Dict[Tuple[str, int], Optional[str]]] = None,
        min_score: float = 0.68,
        min_margin: float = 0.04,
        offsets: Sequence[int] = (-2, 0, 2),
        slot_map=None,
    ) -> None:
        self.profile = profile
        self.matcher = matcher
        self.min_score = min_score
        self.min_margin = min_margin
        self.offsets = tuple(offsets)
        self.player_spells = dict(player_spells or {})
        heroes_map = heroes or {}
        self.trackers: Dict[Tuple[str, int], PlayerInventoryTracker] = {
            (side, slot): PlayerInventoryTracker(
                side,
                slot,
                matcher.catalog,
                hero=heroes_map.get((side, slot)),
            )
            for side in ("blue", "red")
            for slot in range(5)
        }
        self.unresolved_toast_count = 0
        self._baseline: Dict[Tuple[str, int], float] = {}
        self._baseline_hist: Dict[Tuple[str, int], List[float]] = {}
        self._episodes: Dict[Tuple[str, int], List] = {}
        if slot_map is not None:
            self.apply_slot_map(slot_map)

    def apply_slot_map(self, slot_map) -> None:
        """Bind each HUD row `(side, hud_slot)` to its canonical draft slot & hero (NULL when unsure)."""
        for (side, hud_slot), tracker in self.trackers.items():
            c_slot, c_hero = slot_map.resolve(side, hud_slot)
            tracker.canonical_slot = c_slot
            if c_hero is not None:
                tracker.hero = c_hero
            elif c_slot is None:
                tracker.hero = None

    def scan_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        scene: str,
        is_valid: bool,
        vod_time_s: float,
        game_clock_s: Optional[float],
    ) -> List[ItemPurchaseEvent]:
        if not is_valid or scene not in GAMEPLAY_SCENES:
            return []
        h, w = frame_bgr.shape[:2]
        boxes = get_item_toast_boxes(self.profile, w, h)
        emitted: List[ItemPurchaseEvent] = []
        for side in ("blue", "red"):
            for slot, box in enumerate(boxes[f"item_toast_{side}_slots"]):
                key = (side, slot)
                crop = frame_bgr[box[1]:box[3], box[0]:box[2]]
                stats = self._slot_stats(crop)
                match = self.matcher.match_slot_with_offsets(
                    frame_bgr,
                    box,
                    slot,
                    offsets=self.offsets,
                    min_score=self.min_score,
                    min_margin=self.min_margin,
                    player_spell=self.player_spells.get((side, slot)),
                )
                jump = self._presence_jump(key, stats)
                if match.equip_id is not None:
                    self._end_episode(key)
                    ev = self.trackers[key].observe_toast(
                        match.equip_id,
                        game_clock_s=game_clock_s,
                        vod_time_s=vod_time_s,
                        confidence=match.confidence,
                        scene=scene,
                        is_valid=is_valid,
                    )
                    if ev is not None:
                        emitted.append(ev)
                    continue
                if jump:
                    # A toast is visibly present but no catalog item explains it. Toasts stay on
                    # screen ~3 s; shorter bright flashes (gold popups on the team bar) don't count.
                    ep = self._episodes.setdefault(key, [0, vod_time_s, False])
                    ep[0] += 1
                    if not ep[2] and ep[0] >= 2 and (vod_time_s - ep[1]) >= 2.0:
                        ep[2] = True
                        self.unresolved_toast_count += 1
                else:
                    self._end_episode(key)
                    self._update_baseline(key, stats)
        return emitted

    @staticmethod
    def _slot_stats(crop: np.ndarray) -> Optional[float]:
        if crop is None or crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        h, w = v.shape
        cy, cx = h // 2, w // 2
        r = int(round(0.35 * min(h, w)))
        yy, xx = np.ogrid[:h, :w]
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        return float((v[disc] > 140).mean())

    def _presence_jump(self, key: Tuple[str, int], stats: Optional[float]) -> bool:
        base = self._baseline.get(key)
        if stats is None or base is None:
            return False
        return stats >= _TOAST_CENTER_BRIGHT and stats - base >= _TOAST_BRIGHT_JUMP

    def _update_baseline(self, key: Tuple[str, int], stats: Optional[float]) -> None:
        if stats is None:
            return
        hist = self._baseline_hist.setdefault(key, [])
        hist.append(stats)
        if len(hist) > 12:
            hist.pop(0)
        if len(hist) >= 4:
            self._baseline[key] = float(np.median(hist))

    def _end_episode(self, key: Tuple[str, int]) -> None:
        self._episodes.pop(key, None)


def save_item_purchases_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    events: Sequence[ItemPurchaseEvent],
    *,
    vod_span: Optional[Tuple[float, float]] = None,
) -> int:
    """Rebuild this window's `vod_item_purchases` rows in one transaction (T-0126).

    Rows of the analysed window are replaced outright so corrections and deletions carry
    over. Rows from overlapping windows that saw the same toast collapse into one: same
    item within 3 s keeps the earliest clock and best confidence; two different items
    reported for one slot within 2 s keep the better-identified one.
    """
    if vod_span is not None:
        lo, hi = vod_span
        conn.execute(
            "DELETE FROM vod_item_purchases WHERE match_id = ? AND vod_time_s >= ? AND vod_time_s < ?",
            (match_id, lo, hi),
        )
    changed = 0
    for ev in events:
        replaced_str = json.dumps(list(ev.replaced_equip_ids)) if ev.replaced_equip_ids else None
        cur = conn.execute(
            """
            INSERT INTO vod_item_purchases (
                match_id, side, slot, hud_slot, hero, equip_id, item_name, item_tier,
                action, source, replaced_equip_ids_json,
                game_clock_s, vod_time_s, team_gold, confidence, dedup_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, dedup_key) DO UPDATE SET
                slot = COALESCE(excluded.slot, vod_item_purchases.slot),
                hero = COALESCE(excluded.hero, vod_item_purchases.hero),
                source = CASE WHEN excluded.source = 'reconciled' THEN 'reconciled' ELSE vod_item_purchases.source END,
                action = CASE WHEN excluded.action IN ('bought', 'upgraded', 'sold') THEN excluded.action ELSE vod_item_purchases.action END,
                replaced_equip_ids_json = COALESCE(excluded.replaced_equip_ids_json, vod_item_purchases.replaced_equip_ids_json),
                game_clock_s = CASE
                    WHEN excluded.game_clock_s IS NOT NULL AND (vod_item_purchases.game_clock_s IS NULL OR excluded.game_clock_s < vod_item_purchases.game_clock_s)
                    THEN excluded.game_clock_s
                    ELSE vod_item_purchases.game_clock_s
                END,
                confidence = CASE
                    WHEN excluded.confidence IS NOT NULL AND (vod_item_purchases.confidence IS NULL OR excluded.confidence > vod_item_purchases.confidence)
                    THEN excluded.confidence
                    ELSE vod_item_purchases.confidence
                END
            WHERE (
                (excluded.game_clock_s IS NOT NULL AND (vod_item_purchases.game_clock_s IS NULL OR excluded.game_clock_s < vod_item_purchases.game_clock_s))
                OR (excluded.confidence IS NOT NULL AND (vod_item_purchases.confidence IS NULL OR excluded.confidence > vod_item_purchases.confidence))
                OR (excluded.source = 'reconciled' AND vod_item_purchases.source != 'reconciled')
                OR (excluded.action IN ('bought', 'upgraded', 'sold') AND excluded.action != vod_item_purchases.action)
            )
            """,
            (
                match_id,
                ev.side,
                ev.slot,
                ev.hud_slot if ev.hud_slot is not None else ev.slot,
                ev.hero,
                ev.equip_id,
                ev.item_name,
                ev.item_tier,
                ev.action,
                ev.source,
                replaced_str,
                ev.game_clock_s,
                ev.vod_time_s,
                ev.team_gold,
                ev.confidence,
                ev.dedup_key,
            ),
        )
        changed += cur.rowcount
    changed += _collapse_toast_rows(conn, match_id)
    conn.commit()
    return changed


def _collapse_toast_rows(conn: sqlite3.Connection, match_id: str) -> int:
    detail = [
        dict(r)
        for r in conn.execute(
            "SELECT purchase_id, side, hud_slot, equip_id, action, game_clock_s, vod_time_s, confidence "
            "FROM vod_item_purchases WHERE match_id = ? ORDER BY side, hud_slot, vod_time_s, purchase_id",
            (match_id,),
        )
    ]
    groups: Dict[Tuple[object, object], List[Dict]] = {}
    for r in detail:
        groups.setdefault((r["side"], r["hud_slot"]), []).append(r)
    removed_ids: List[int] = []
    survivors: List[Dict] = []
    for group in groups.values():
        keep: List[Dict] = []
        for r in group:
            placed = False
            for k in keep:
                clock_k = k["game_clock_s"] if k["game_clock_s"] is not None else k["vod_time_s"]
                clock_r = r["game_clock_s"] if r["game_clock_s"] is not None else r["vod_time_s"]
                same_item = k["equip_id"] == r["equip_id"] and k["action"] == r["action"]
                same_sighting = abs(k["vod_time_s"] - r["vod_time_s"]) <= 2.0
                if same_item and abs(clock_k - clock_r) <= 3.0:
                    k["confidence"] = max(k["confidence"] or 0.0, r["confidence"] or 0.0)
                    if r["game_clock_s"] is not None and (
                        k["game_clock_s"] is None or r["game_clock_s"] < k["game_clock_s"]
                    ):
                        k["game_clock_s"] = r["game_clock_s"]
                    removed_ids.append(r["purchase_id"])
                    placed = True
                    break
                if same_sighting and k["equip_id"] != r["equip_id"]:
                    if (r["confidence"] or 0.0) > (k["confidence"] or 0.0):
                        removed_ids.append(k["purchase_id"])
                        keep[keep.index(k)] = r
                        r["confidence"] = max(r["confidence"] or 0.0, k["confidence"] or 0.0)
                    else:
                        removed_ids.append(r["purchase_id"])
                    placed = True
                    break
            if not placed:
                keep.append(r)
        survivors.extend(keep)
    for pid in removed_ids:
        conn.execute("DELETE FROM vod_item_purchases WHERE purchase_id = ?", (pid,))
    for k in survivors:
        conn.execute(
            "UPDATE vod_item_purchases SET confidence = ?, game_clock_s = ? WHERE purchase_id = ?",
            (k["confidence"], k["game_clock_s"], k["purchase_id"]),
        )
    return len(removed_ids)
