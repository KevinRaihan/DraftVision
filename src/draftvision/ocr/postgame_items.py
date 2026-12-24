"""Final 6-slot item reader for end-of-game broadcast scoreboards (T-0301).

Reads up to 6 final item slots per player in screen order (left-to-right, top row first)
from the settled scoreboard Page-1 frames selected by `postgame_screens`.

Each slot conforms to the postgame data contract:
    {"slot": 0-5, "state": "item"|"empty"|"unread",
     "equip_id": int|null, "base_equip_id": int|null,
     "name": str|null, "confidence": float|null}

Safety & cross-check rules (each verified by synthetic-icon tests):
1. Layout-specific empty detection with an ambiguous dead-zone (`empty_edge_max < edge < filled_edge_min`
   -> `unread`) so empty slots and items are never mixed up.
2. Multi-scale interior matching (dropping icon borders/round masks) with per-layout min score
   and runner-up family margin from profile YAML.
3. Similar-family fallback for boots + roam/jungle enchants: when the base boot is certain but
   the enchant variant cannot be cleanly separated on the top-right corner, store `equip_id=None`,
   `base_equip_id=<base_id>`, `name=<base_name>`.
4. Multi-frame voting across >= 2 scoreboard frames; any disagreement makes the slot `unread`.
5. Catalog existence check: any item not present in the loaded catalog is rejected (`unread`).
6. At-most-one boots-type item (Movement / Roam / Jungle) per player: conflicting boots slots
   become `unread` without touching the player's other slots.
7. Item-cost total vs player gold check logs a QA warning only (never NULLs any slot, since
   selling refunds gold).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.profiles import LayoutProfile, load_profile

_BOOTS_TYPE_NAMES = frozenset({"movement", "roam", "jungle"})
_BOOTS_CATEGORIES = frozenset({"jungle_boot", "roam_boot"})
_DEFAULT_MATCH_SIZE = 48

_BASE_BOOT_NAME_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("warrior boots", "Warrior Boots"),
    ("tough boots", "Tough Boots"),
    ("magic boots", "Magic Boots"),
    ("arcane boots", "Arcane Boots"),
    ("swift boots", "Swift Boots"),
    ("rapid boots", "Rapid Boots"),
    ("demon boots", "Demon Boots"),
    ("speed boots", "Boots"),
    ("roaming boots", "Boots"),
)


@dataclass(frozen=True)
class CatalogEquipment:
    equip_id: int
    name: str
    equip_type_name: str
    category: str
    is_boots: bool
    base_equip_id: Optional[int] = None
    base_name: Optional[str] = None
    cost: Optional[int] = None


@dataclass(frozen=True)
class _IconTemplate:
    equip_id: int
    family_id: int
    is_boots: bool
    is_enchant: bool
    base_equip_id: Optional[int]
    base_name: Optional[str]
    name: str
    source: str  # "layout_ref" | "catalog"
    interiors: Tuple[np.ndarray, ...]  # zero-mean unit-std (48, 48, 3) float32 crops
    corner_tr: Optional[np.ndarray]  # zero-mean unit-std (18, 18, 3) top-right corner for boots badges


@dataclass
class ScoreboardItemsResult:
    """Final 6-slot item readings keyed by `(side, visual_row_0_to_4)`."""

    slots_by_row: Dict[Tuple[str, int], List[Dict[str, Any]]] = field(default_factory=dict)
    qa_warnings: List[str] = field(default_factory=list)
    frames_used: int = 0


def _infer_base_boot(
    name: str,
    equip_id: int,
    base_id_by_lower_name: Mapping[str, Tuple[int, str]],
) -> Tuple[int, str]:
    lo = name.strip().lower()
    for kw, canonical in _BASE_BOOT_NAME_KEYWORDS:
        if kw in lo:
            hit = base_id_by_lower_name.get(canonical.lower())
            if hit is not None:
                return hit
    if lo in base_id_by_lower_name:
        return base_id_by_lower_name[lo]
    return (equip_id, name)


def load_equipment_catalog(catalog_path: Path | str) -> Dict[int, CatalogEquipment]:
    """Load equipment entries from `catalog.json` with boots-family grouping."""
    path = Path(catalog_path)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_items = raw.get("equipment") if isinstance(raw, dict) else raw
    if not isinstance(raw_items, list):
        return {}
    return build_equipment_catalog(raw_items)


def build_equipment_catalog(raw_items: Sequence[Mapping[str, Any]]) -> Dict[int, CatalogEquipment]:
    """Construct a typed `equip_id -> CatalogEquipment` map from raw catalog dicts."""
    base_id_by_lower: Dict[str, Tuple[int, str]] = {}
    for entry in raw_items:
        eid = entry.get("equip_id")
        nm = entry.get("name")
        if eid is None or not nm:
            continue
        cat = str(entry.get("category") or "").strip().lower()
        tname = str(entry.get("equip_type_name") or "").strip().lower()
        if tname == "movement" and cat not in _BOOTS_CATEGORIES:
            base_id_by_lower[str(nm).strip().lower()] = (int(eid), str(nm).strip())

    out: Dict[int, CatalogEquipment] = {}
    for entry in raw_items:
        eid_raw = entry.get("equip_id")
        nm_raw = entry.get("name")
        if eid_raw is None or not nm_raw:
            continue
        eid = int(eid_raw)
        nm = str(nm_raw).strip()
        tname = str(entry.get("equip_type_name") or "").strip()
        cat = str(entry.get("category") or "").strip()
        is_boots = (tname.lower() in _BOOTS_TYPE_NAMES) or (cat.lower() in _BOOTS_CATEGORIES)
        base_id: Optional[int] = None
        base_nm: Optional[str] = None
        if is_boots:
            explicit_base = entry.get("base_equip_id")
            if explicit_base is not None:
                base_id = int(explicit_base)
                base_nm = str(entry.get("base_name") or nm).strip()
            else:
                base_id, base_nm = _infer_base_boot(nm, eid, base_id_by_lower)
        cost_raw = entry.get("cost") if entry.get("cost") is not None else entry.get("price")
        cost = int(cost_raw) if cost_raw is not None else None
        out[eid] = CatalogEquipment(
            equip_id=eid,
            name=nm,
            equip_type_name=tname,
            category=cat,
            is_boots=is_boots,
            base_equip_id=base_id,
            base_name=base_nm,
            cost=cost,
        )
    return out


def _normalize_patch(img_bgr: np.ndarray, size: Tuple[int, int]) -> Optional[np.ndarray]:
    if img_bgr.size == 0 or img_bgr.shape[0] < 4 or img_bgr.shape[1] < 4:
        return None
    resized = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    std = float(resized.std())
    if std < 1e-4:
        return None
    return (resized - float(resized.mean())) / std


def _trim_interior(img_bgr: np.ndarray, trim_frac: float) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    px = max(0, min(w // 3, int(round(w * trim_frac))))
    py = max(0, min(h // 3, int(round(h * trim_frac))))
    return img_bgr[py : h - py, px : w - px]


def _extract_tr_corner(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    h, w = img_bgr.shape[:2]
    y2 = max(4, int(round(h * 0.42)))
    x1 = min(w - 4, int(round(w * 0.58)))
    return _normalize_patch(img_bgr[0:y2, x1:w], (18, 18))


def _slot_edge_and_luma(crop_bgr: np.ndarray, trim_frac: float) -> Tuple[float, float]:
    inner = _trim_interior(crop_bgr, trim_frac)
    if inner.size == 0:
        return (0.0, 0.0)
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mean = float(np.hypot(gx, gy).mean())
    luma_mean = float(gray.mean())
    return (edge_mean, luma_mean)


def _unread_slot(slot: int) -> Dict[str, Any]:
    return {
        "slot": int(slot),
        "state": "unread",
        "equip_id": None,
        "base_equip_id": None,
        "name": None,
        "confidence": None,
    }


def _empty_slot(slot: int) -> Dict[str, Any]:
    return {
        "slot": int(slot),
        "state": "empty",
        "equip_id": None,
        "base_equip_id": None,
        "name": None,
        "confidence": None,
    }


class PostgameItemMatcher:
    """Matches cropped scoreboard item icons against per-layout references + catalog fallback."""

    def __init__(
        self,
        catalog: Mapping[int, CatalogEquipment],
        *,
        layout_refs_dir: Optional[Path | str] = None,
        catalog_icons_dir: Optional[Path | str] = None,
        interior_trim_frac: float = 0.10,
        catalog_pad_fracs: Sequence[float] = (0.04, 0.10, 0.16, 0.21),
        extra_templates: Optional[Mapping[int, np.ndarray]] = None,
    ) -> None:
        self.catalog: Dict[int, CatalogEquipment] = dict(catalog)
        self.interior_trim_frac = float(interior_trim_frac)
        self.catalog_pad_fracs = tuple(float(f) for f in catalog_pad_fracs)
        self._templates: List[_IconTemplate] = []
        self._load_templates(
            layout_refs_dir=Path(layout_refs_dir) if layout_refs_dir is not None else None,
            catalog_icons_dir=Path(catalog_icons_dir) if catalog_icons_dir is not None else None,
            extra_templates=extra_templates,
        )

    def _add_template(
        self,
        entry: CatalogEquipment,
        img_bgr: np.ndarray,
        *,
        source: str,
        pad_fracs: Sequence[float],
    ) -> None:
        interiors: List[np.ndarray] = []
        for pf in pad_fracs:
            sub = _trim_interior(img_bgr, pf)
            norm = _normalize_patch(sub, (_DEFAULT_MATCH_SIZE, _DEFAULT_MATCH_SIZE))
            if norm is not None:
                interiors.append(norm)
        if not interiors:
            return
        is_enchant = bool(
            entry.is_boots
            and entry.base_equip_id is not None
            and entry.base_equip_id != entry.equip_id
        )
        family_id = entry.base_equip_id if (entry.is_boots and entry.base_equip_id is not None) else entry.equip_id
        self._templates.append(
            _IconTemplate(
                equip_id=entry.equip_id,
                family_id=family_id,
                is_boots=entry.is_boots,
                is_enchant=is_enchant,
                base_equip_id=entry.base_equip_id,
                base_name=entry.base_name,
                name=entry.name,
                source=source,
                interiors=tuple(interiors),
                corner_tr=_extract_tr_corner(img_bgr) if entry.is_boots else None,
            )
        )

    def _load_templates(
        self,
        *,
        layout_refs_dir: Optional[Path],
        catalog_icons_dir: Optional[Path],
        extra_templates: Optional[Mapping[int, np.ndarray]],
    ) -> None:
        loaded_layout_ids: set[int] = set()

        if extra_templates:
            for eid, img in extra_templates.items():
                entry = self.catalog.get(int(eid))
                if entry is None:
                    continue
                self._add_template(
                    entry,
                    img,
                    source="layout_ref",
                    pad_fracs=(self.interior_trim_frac,),
                )
                loaded_layout_ids.add(int(eid))

        if layout_refs_dir is not None and layout_refs_dir.is_dir():
            for p in sorted(layout_refs_dir.glob("*.png")):
                if not p.stem.isdigit():
                    continue
                eid = int(p.stem)
                entry = self.catalog.get(eid)
                if entry is None or eid in loaded_layout_ids:
                    continue
                img_ref = cv2.imread(str(p))
                if img_ref is None:
                    continue
                # Per-layout broadcast crop: allow tiny ±2% scale jitter around interior_trim_frac.
                self._add_template(
                    entry,
                    img_ref,
                    source="layout_ref",
                    pad_fracs=(
                        max(0.04, self.interior_trim_frac - 0.02),
                        self.interior_trim_frac,
                        min(0.18, self.interior_trim_frac + 0.02),
                    ),
                )
                loaded_layout_ids.add(eid)

        if catalog_icons_dir is not None and catalog_icons_dir.is_dir():
            for eid, entry in sorted(self.catalog.items()):
                if eid in loaded_layout_ids:
                    continue
                p = catalog_icons_dir / f"{eid}.png"
                if not p.is_file():
                    continue
                img_cat = cv2.imread(str(p))
                if img_cat is None:
                    continue
                self._add_template(
                    entry,
                    img_cat,
                    source="catalog",
                    pad_fracs=self.catalog_pad_fracs,
                )

    @property
    def template_count(self) -> int:
        return len(self._templates)

    def classify_slot_crop(
        self,
        crop_bgr: np.ndarray,
        slot: int,
        cfg: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Classify one cropped item slot into `empty`, `item`, or `unread`."""
        trim = float(cfg.get("interior_trim_frac", self.interior_trim_frac))
        empty_edge_max = float(cfg.get("empty_edge_max", 40.0))
        filled_edge_min = float(cfg.get("filled_edge_min", 62.0))
        empty_style = str(cfg.get("empty_style") or "background_smooth").strip().lower()
        empty_luma_max = cfg.get("empty_luma_max")

        edge_mean, luma_mean = _slot_edge_and_luma(crop_bgr, trim)
        if edge_mean <= empty_edge_max:
            if empty_style == "dark_box" and empty_luma_max is not None and luma_mean > float(empty_luma_max):
                # Bright smooth region on a dark-box layout (e.g. wipe/flash): never guess empty.
                return _unread_slot(slot)
            return _empty_slot(slot)
        if edge_mean < filled_edge_min:
            # Ambiguous dead-zone between empty and filled: stay unread (0 empty/item mix-ups).
            return _unread_slot(slot)

        if not self._templates:
            return _unread_slot(slot)

        query = _normalize_patch(_trim_interior(crop_bgr, trim), (_DEFAULT_MATCH_SIZE, _DEFAULT_MATCH_SIZE))
        if query is None:
            return _unread_slot(slot)

        min_score = float(cfg.get("min_score", 0.72))
        min_margin = float(cfg.get("min_margin", 0.04))
        boots_variant_margin = float(cfg.get("boots_variant_margin", 0.12))

        family_best: Dict[int, Tuple[float, _IconTemplate]] = {}
        all_family_scores: Dict[int, List[Tuple[float, _IconTemplate]]] = {}

        for tpl in self._templates:
            sc = max(float(np.mean(query * ref_arr)) for ref_arr in tpl.interiors)
            all_family_scores.setdefault(tpl.family_id, []).append((sc, tpl))
            prev = family_best.get(tpl.family_id)
            if prev is None or sc > prev[0]:
                family_best[tpl.family_id] = (sc, tpl)

        ranked_families = sorted(family_best.items(), key=lambda kv: kv[1][0], reverse=True)
        if not ranked_families:
            return _unread_slot(slot)

        best_fid, (best_sc, best_tpl) = ranked_families[0]
        second_sc = ranked_families[1][1][0] if len(ranked_families) > 1 else -1.0
        if best_sc < min_score or (best_sc - second_sc) < min_margin:
            return _unread_slot(slot)

        # Catalog existence guard (every stored item must exist in the loaded catalog).
        if best_tpl.is_boots:
            base_id = best_tpl.base_equip_id if best_tpl.base_equip_id is not None else best_tpl.equip_id
            base_entry = self.catalog.get(base_id)
            if base_entry is None:
                return _unread_slot(slot)

            # Check whether a specific variant (plain base boot vs a specific enchant) separates cleanly
            # on the uncropped top-right corner badge. Only resolve to a specific variant when all
            # competing variants in the family share the same template source (so a layout broadcast
            # crop never unfairly outscores a catalog-only enchant icon on corner contrast).
            fam_members = all_family_scores.get(best_fid) or []
            fam_sources = {m_tpl.source for _, m_tpl in fam_members}
            if len(fam_members) > 1 and len(fam_sources) == 1:
                q_tr = _extract_tr_corner(crop_bgr)
                corner_ranked: List[Tuple[float, _IconTemplate]] = []
                if q_tr is not None:
                    for _, m_tpl in fam_members:
                        if m_tpl.corner_tr is not None:
                            c_sc = float(np.mean(q_tr * m_tpl.corner_tr))
                            corner_ranked.append((c_sc, m_tpl))
                corner_ranked.sort(key=lambda it: it[0], reverse=True)
                if (
                    len(corner_ranked) >= 2
                    and (corner_ranked[0][0] - corner_ranked[1][0]) >= boots_variant_margin
                    and corner_ranked[0][0] >= min_score
                    and corner_ranked[0][1].equip_id in self.catalog
                ):
                    win = corner_ranked[0][1]
                    return {
                        "slot": int(slot),
                        "state": "item",
                        "equip_id": int(win.equip_id),
                        "base_equip_id": int(base_id),
                        "name": self.catalog[win.equip_id].name,
                        "confidence": round(float(best_sc), 4),
                    }
                # Base boot is certain, variant is uncertain -> equip_id=None, base_equip_id=base_id.
                return {
                    "slot": int(slot),
                    "state": "item",
                    "equip_id": None,
                    "base_equip_id": int(base_id),
                    "name": base_entry.name,
                    "confidence": round(float(best_sc), 4),
                }

            # Only one template loaded in this boots family (e.g. layout ref for base boot):
            # cannot verify absence of a roam/jungle badge clipped at the edge, so store base_equip_id.
            return {
                "slot": int(slot),
                "state": "item",
                "equip_id": None,
                "base_equip_id": int(base_id),
                "name": base_entry.name,
                "confidence": round(float(best_sc), 4),
            }

        cat_entry = self.catalog.get(best_tpl.equip_id)
        if cat_entry is None:
            return _unread_slot(slot)
        return {
            "slot": int(slot),
            "state": "item",
            "equip_id": int(cat_entry.equip_id),
            "base_equip_id": None,
            "name": cat_entry.name,
            "confidence": round(float(best_sc), 4),
        }


def _crop_slot_box(
    frame_bgr: np.ndarray,
    x_norm: float,
    y_norm: float,
    w_norm: float,
    h_norm: float,
) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, min(fw - 1, int(round(x_norm * fw))))
    y1 = max(0, min(fh - 1, int(round(y_norm * fh))))
    x2 = max(x1 + 1, min(fw, int(round((x_norm + w_norm) * fw))))
    y2 = max(y1 + 1, min(fh, int(round((y_norm + h_norm) * fh))))
    return frame_bgr[y1:y2, x1:x2]


def _vote_slot_across_frames(
    readings: Sequence[Dict[str, Any]],
    slot: int,
    catalog: Mapping[int, CatalogEquipment],
) -> Dict[str, Any]:
    """Vote one item slot across >= 2 scoreboard frames; any concrete disagreement -> `unread`."""
    if len(readings) < 2:
        return _unread_slot(slot)

    concrete = [r for r in readings if r.get("state") in ("empty", "item")]
    if len(concrete) < 2:
        return _unread_slot(slot)

    states = {str(r["state"]) for r in concrete}
    if len(states) > 1:
        # Conflict between empty and item across frames -> unread.
        return _unread_slot(slot)

    if states == {"empty"}:
        return _empty_slot(slot)

    # All concrete readings are "item". Check family/identity agreement.
    families: set[int] = set()
    exact_ids: set[Optional[int]] = set()
    confs: List[float] = []
    for r in concrete:
        eid = r.get("equip_id")
        bid = r.get("base_equip_id")
        fid = int(bid) if bid is not None else (int(eid) if eid is not None else -1)
        if fid < 0 or fid not in catalog:
            return _unread_slot(slot)
        if eid is not None and int(eid) not in catalog:
            return _unread_slot(slot)
        families.add(fid)
        exact_ids.add(int(eid) if eid is not None else None)
        if r.get("confidence") is not None:
            confs.append(float(r["confidence"]))

    if len(families) != 1:
        # Two frames matched different item families -> disagreement -> unread.
        return _unread_slot(slot)

    fid = next(iter(families))
    mean_conf = round(sum(confs) / len(confs), 4) if confs else None
    entry = catalog[fid]

    if entry.is_boots:
        # If every concrete frame agreed on the exact same non-None enchant/boot equip_id, keep it;
        # otherwise fall back cleanly to equip_id=None, base_equip_id=fid, name=base_name.
        if len(exact_ids) == 1:
            only_eid = next(iter(exact_ids))
            if only_eid is not None and only_eid in catalog:
                return {
                    "slot": int(slot),
                    "state": "item",
                    "equip_id": int(only_eid),
                    "base_equip_id": int(fid),
                    "name": catalog[only_eid].name,
                    "confidence": mean_conf,
                }
        return {
            "slot": int(slot),
            "state": "item",
            "equip_id": None,
            "base_equip_id": int(fid),
            "name": entry.name,
            "confidence": mean_conf,
        }

    return {
        "slot": int(slot),
        "state": "item",
        "equip_id": int(entry.equip_id),
        "base_equip_id": None,
        "name": entry.name,
        "confidence": mean_conf,
    }


def _validate_player_slots(
    slots: List[Dict[str, Any]],
    catalog: Mapping[int, CatalogEquipment],
    *,
    side: str,
    row_idx: int,
    player_gold: Optional[int],
    qa_warnings: List[str],
) -> List[Dict[str, Any]]:
    """Apply per-player cross-checks: catalog existence, at-most-1 boots, and gold-vs-cost QA flag."""
    validated: List[Dict[str, Any]] = []
    boots_indices: List[int] = []

    for idx, item in enumerate(slots):
        if item.get("state") != "item":
            validated.append(item)
            continue
        eid = item.get("equip_id")
        bid = item.get("base_equip_id")
        lookup_id = int(eid) if eid is not None else (int(bid) if bid is not None else None)
        if lookup_id is None or lookup_id not in catalog:
            validated.append(_unread_slot(int(item["slot"])))
            continue
        cat_entry = catalog[lookup_id]
        if str(item.get("name") or "") != cat_entry.name:
            validated.append(_unread_slot(int(item["slot"])))
            continue
        if cat_entry.is_boots:
            boots_indices.append(idx)
        validated.append(item)

    # At most one boots-type item per player; conflicting boots slots become unread (Rule 21).
    if len(boots_indices) > 1:
        names = [validated[i].get("name") for i in boots_indices]
        qa_warnings.append(
            f"postgame_items {side}[{row_idx}]: >1 boots detected ({names}); marking conflicting slots unread"
        )
        for i in boots_indices:
            validated[i] = _unread_slot(int(validated[i]["slot"]))

    # Optional item-cost vs player-gold check: QA flag ONLY (never NULLs any slot).
    if player_gold is not None and player_gold > 0:
        cost_sum = 0
        has_cost = False
        for item in validated:
            if item.get("state") != "item":
                continue
            lid = item.get("equip_id") if item.get("equip_id") is not None else item.get("base_equip_id")
            if lid is not None and int(lid) in catalog and catalog[int(lid)].cost is not None:
                cost_sum += int(catalog[int(lid)].cost or 0)
                has_cost = True
        if has_cost and cost_sum > int(player_gold * 1.15) + 500:
            qa_warnings.append(
                f"postgame_items {side}[{row_idx}]: item cost sum {cost_sum} exceeds gold {player_gold} (flag only)"
            )

    return validated


def read_scoreboard_final_items(
    frames: Sequence[Tuple[float, np.ndarray]],
    profile: LayoutProfile,
    matcher: PostgameItemMatcher,
    *,
    player_gold_by_row: Optional[Mapping[Tuple[str, int], Optional[int]]] = None,
) -> ScoreboardItemsResult:
    """Read and vote all 10 players' 6 final item slots across `>= 2` scoreboard Page-1 frames."""
    cfg = profile.postgame_items
    res = ScoreboardItemsResult(frames_used=len(frames))
    if not cfg or len(frames) < 2:
        return res

    blue_cols_x = cfg.get("blue_cols_x") or ()
    red_cols_x = cfg.get("red_cols_x") or ()
    row_ys = cfg.get("row_ys") or ()
    subrow_dy = float(cfg.get("subrow_dy", 0.06))
    icon_w = float(cfg.get("icon_w", 0.03125))
    icon_h = float(cfg.get("icon_h", 0.05556))
    if len(blue_cols_x) != 3 or len(red_cols_x) != 3 or len(row_ys) != 5:
        return res

    cols_by_side = {"blue": blue_cols_x, "red": red_cols_x}
    for side in ("blue", "red"):
        cols_x = cols_by_side[side]
        for row_idx in range(5):
            y0 = float(row_ys[row_idx])
            voted_slots: List[Dict[str, Any]] = []
            for slot in range(6):
                r_sub, c_sub = divmod(slot, 3)
                sx = float(cols_x[c_sub])
                sy = y0 + r_sub * subrow_dy
                per_frame: List[Dict[str, Any]] = []
                for _, img_bgr in frames:
                    crop = _crop_slot_box(img_bgr, sx, sy, icon_w, icon_h)
                    per_frame.append(matcher.classify_slot_crop(crop, slot, cfg))
                voted_slots.append(_vote_slot_across_frames(per_frame, slot, matcher.catalog))
            pgold = player_gold_by_row.get((side, row_idx)) if player_gold_by_row else None
            res.slots_by_row[(side, row_idx)] = _validate_player_slots(
                voted_slots,
                matcher.catalog,
                side=side,
                row_idx=row_idx,
                player_gold=pgold,
                qa_warnings=res.qa_warnings,
            )

    return res


def build_default_item_matcher(
    profile: LayoutProfile,
    *,
    catalog_path: Path | str = "data/catalog/catalog.json",
    refs_root: Path | str = "data/postgame_item_refs",
    catalog_icons_dir: Path | str = "data/assets/items",
) -> Optional[PostgameItemMatcher]:
    """Build a `PostgameItemMatcher` for `profile` using per-layout eye-confirmed refs + catalog fallback."""
    cfg = profile.postgame_items
    if not cfg:
        return None
    catalog = load_equipment_catalog(catalog_path)
    if not catalog:
        return None
    ref_layout = str(cfg.get("ref_layout") or profile.name)
    layout_refs_dir = Path(refs_root) / ref_layout
    return PostgameItemMatcher(
        catalog,
        layout_refs_dir=layout_refs_dir,
        catalog_icons_dir=catalog_icons_dir,
        interior_trim_frac=float(cfg.get("interior_trim_frac", 0.10)),
        catalog_pad_fracs=cfg.get("catalog_pad_fracs") or (0.04, 0.10, 0.16, 0.21),
    )


def rebuild_item_refs(recipe_path: Path | str, frames_dir: Path | str, profiles_dir: Path | str, out_dir: Path | str) -> int:
    """Cut the per-layout item pictures out of saved scoreboard frames again; return how many were written (T-0340).

    The recipe has one line per source slot. Several slots of one item are averaged, so the enchant badge on a pair
    of boots counts for no variant in particular. Frames are `<frames_dir>/<video>/t_<second>s.jpg`. Nothing is
    written when a frame is missing or `out_dir` already holds files.
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files; choose a new folder")
    with Path(recipe_path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    paths = {(r["video"], r["second"]): Path(frames_dir) / r["video"] / f"t_{int(r['second']):04d}s.jpg" for r in rows}
    frames: Dict[Tuple[str, str], np.ndarray] = {}
    missing: List[str] = []
    for key, path in sorted(paths.items()):
        frame = cv2.imread(str(path))
        if frame is None:
            missing.append(str(path))
        else:
            frames[key] = frame
    if missing:
        raise FileNotFoundError(f"{len(missing)} scoreboard frames are missing, first {missing[0]}")
    crops: Dict[Tuple[str, int], List[np.ndarray]] = {}
    layouts = {r["layout"]: load_profile(Path(profiles_dir) / f"{r['layout']}.yaml").postgame_items for r in rows}
    for r in rows:
        cfg = layouts[r["layout"]]
        sub_row, col = divmod(int(r["slot"]), 3)
        y = float(cfg["row_ys"][int(r["row"])]) + sub_row * float(cfg["subrow_dy"])
        source = frames[(r["video"], r["second"])]
        crop = _crop_slot_box(source, float(cfg[f"{r['side']}_cols_x"][col]), y, float(cfg["icon_w"]), float(cfg["icon_h"]))
        crops.setdefault((r["layout"], int(r["equip_id"])), []).append(crop)
    for (layout, equip_id), same in crops.items():
        (out / layout).mkdir(parents=True, exist_ok=True)
        picture = np.rint(np.mean(np.stack(same), axis=0)).astype(np.uint8)
        if not cv2.imwrite(str(out / layout / f"{equip_id}.png"), picture):
            raise OSError(f"could not write the picture of item {equip_id} for {layout}")
    return len(crops)
