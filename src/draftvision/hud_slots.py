"""Map live HUD side-strip slots (0..4) to canonical draft players by card IGN (T-0117).

Pro MLBB broadcasts often order HUD side strips differently from draft pick order (for example,
reversed Red side on M6 World Championship or lane-sorted swaps on both sides). Per ADR-0007,
any HUD card whose IGN cannot be matched unambiguously resolves to `canonical_slot=None`
rather than silently inheriting the raw HUD row index.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from draftvision.ocr.draft import DraftResult, _split_vertical
from draftvision.ocr.engines import AppleVisionEngine, OCRBox
from draftvision.profiles import LayoutProfile


_KDA_RE = re.compile(r"\d+\s*/\s*\d+")
_PURE_NUM_RE = re.compile(r"^[\d\s.,:%$£+\-()]+$")


@dataclass(frozen=True)
class DraftPlayerRef:
    side: str
    slot: int
    ign: Optional[str]
    hero: Optional[str] = None
    draft_hero: Optional[str] = None


@dataclass(frozen=True)
class HudSlotBinding:
    side: str
    hud_slot: int
    canonical_slot: Optional[int]
    ign: Optional[str]
    hero: Optional[str]
    hud_ign_raw: Optional[str]
    confidence: Optional[float]


@dataclass
class HudSlotMap:
    bindings: Dict[Tuple[str, int], HudSlotBinding]

    def resolve(self, side: str, hud_slot: int) -> Tuple[Optional[int], Optional[str]]:
        binding = self.bindings.get((side, hud_slot))
        if binding is None:
            return (None, None)
        return (binding.canonical_slot, binding.hero)

    def canonical_slot(self, side: str, hud_slot: int) -> Optional[int]:
        binding = self.bindings.get((side, hud_slot))
        return binding.canonical_slot if binding is not None else None

    def canonical_hero(self, side: str, hud_slot: int) -> Optional[str]:
        binding = self.bindings.get((side, hud_slot))
        return binding.hero if binding is not None else None

    def resolved_count(self, side: Optional[str] = None) -> int:
        return sum(
            1
            for (s, _), b in self.bindings.items()
            if (side is None or s == side) and b.canonical_slot is not None
        )

    def as_dict(self) -> Dict[str, Dict]:
        return {
            f"{side}_{hud_slot}": asdict(binding)
            for (side, hud_slot), binding in sorted(self.bindings.items())
        }

    def save_to_db(self, conn: sqlite3.Connection, match_id: str) -> int:
        """Persist resolved `hud_slot` values onto `vod_players` rows."""
        updated = 0
        for binding in self.bindings.values():
            if binding.canonical_slot is None:
                continue
            cur = conn.execute(
                """
                UPDATE vod_players
                SET hud_slot = ?
                WHERE match_id = ? AND side = ? AND slot = ?
                """,
                (binding.hud_slot, match_id, binding.side, binding.canonical_slot),
            )
            updated += cur.rowcount
        conn.commit()
        return updated


def _norm_ign(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.strip().lower())


def _ocr_confusable_norm(text: str) -> str:
    s = _norm_ign(text)
    return s.translate(str.maketrans({"1": "i", "l": "i", "0": "o", "c": "o"}))


def ign_similarity(a: str, b: str) -> float:
    """Normalized IGN similarity in [0, 1] tolerant to single-char OCR lookalikes."""
    na, nb = _norm_ign(a), _norm_ign(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    raw_ratio = SequenceMatcher(None, na, nb).ratio()
    ca, cb = _ocr_confusable_norm(a), _ocr_confusable_norm(b)
    conf_ratio = SequenceMatcher(None, ca, cb).ratio()
    return round(max(raw_ratio, 0.96 * conf_ratio), 4)


def _filter_ign_candidates(boxes: Sequence[OCRBox]) -> List[Tuple[str, float]]:
    """Keep plausible player IGN text boxes from a HUD card, filtering out KDA and pure digits."""
    out: List[Tuple[str, float]] = []
    for b in boxes:
        txt = b.text.strip()
        if not txt:
            continue
        if _KDA_RE.search(txt) or "/" in txt or _PURE_NUM_RE.match(txt):
            continue
        letters = sum(1 for ch in txt if ch.isalpha())
        if letters < 2:
            continue
        out.append((txt, float(b.confidence)))
    return out


def extract_hud_card_igns(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
) -> Dict[Tuple[str, int], List[Tuple[str, float]]]:
    """Read IGN candidate strings from all 10 live HUD side-strip cards."""
    h, w = frame_bgr.shape[:2]
    vision = vision_engine or AppleVisionEngine(recognition_level="accurate", unit="line")
    crops: Dict[str, np.ndarray] = {}
    for side in ("blue", "red"):
        if "hud_cards" not in profile.groups or f"{side}_strip" not in profile.groups["hud_cards"]:
            continue
        x1, y1, x2, y2 = profile.get("hud_cards", f"{side}_strip").to_pixels(w, h)
        strip = frame_bgr[y1:y2, x1:x2]
        for idx, card in enumerate(_split_vertical(strip, 5)):
            crops[f"{side}_{idx}"] = card

    ocr_map = vision.read_crops_parallel(crops, max_workers=4, upscale=3.0)
    candidates: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
    for side in ("blue", "red"):
        for idx in range(5):
            candidates[(side, idx)] = _filter_ign_candidates(ocr_map.get(f"{side}_{idx}", ()))
    return candidates


def match_side_hud_cards_to_draft(
    side: str,
    card_candidates: Dict[int, List[Tuple[str, float]]],
    draft_players: Sequence[DraftPlayerRef],
    *,
    min_similarity: float = 0.68,
    min_margin: float = 0.08,
) -> Dict[Tuple[str, int], HudSlotBinding]:
    """Optimal one-to-one IGN assignment for one side (5 HUD cards -> up to 5 draft players)."""
    side_drafts = [p for p in draft_players if p.side == side and p.ign and _norm_ign(p.ign)]
    bindings: Dict[Tuple[str, int], HudSlotBinding] = {}

    if not side_drafts:
        for hud_slot in range(5):
            raw = card_candidates.get(hud_slot, [])
            bindings[(side, hud_slot)] = HudSlotBinding(
                side=side,
                hud_slot=hud_slot,
                canonical_slot=None,
                ign=None,
                hero=None,
                hud_ign_raw=raw[0][0] if raw else None,
                confidence=None,
            )
        return bindings

    # Compute similarity matrix: score[hud_slot][draft_idx] = (sim, raw_text, ocr_conf)
    n_draft = len(side_drafts)
    sim_matrix: List[List[Tuple[float, Optional[str], float]]] = []
    for hud_slot in range(5):
        row: List[Tuple[float, Optional[str], float]] = []
        cands = card_candidates.get(hud_slot, [])
        for dp in side_drafts:
            best_sim = 0.0
            best_raw: Optional[str] = None
            best_ocr_conf = 0.0
            for raw_txt, ocr_c in cands:
                s = ign_similarity(raw_txt, dp.ign or "")
                if s > best_sim:
                    best_sim = s
                    best_raw = raw_txt
                    best_ocr_conf = ocr_c
            row.append((best_sim, best_raw, best_ocr_conf))
        sim_matrix.append(row)

    # Exact optimal one-to-one matching over all subsets/injections of {0..4} -> {0..n_draft-1} U {None}.
    # With 5 cards and <=5 draft players, at most 1546 states; solve in <0.5ms.
    best_total = -1.0
    second_total = -1.0
    best_assign: Tuple[Optional[int], ...] = (None,) * 5

    options_per_slot: List[List[Optional[int]]] = []
    for hud_slot in range(5):
        opts: List[Optional[int]] = [None]
        for d_idx in range(n_draft):
            if sim_matrix[hud_slot][d_idx][0] >= min_similarity:
                opts.append(d_idx)
        options_per_slot.append(opts)

    def _search(hud_slot: int, used: int, acc_score: float, current: List[Optional[int]]) -> None:
        nonlocal best_total, second_total, best_assign
        if hud_slot == 5:
            if acc_score > best_total:
                second_total = best_total
                best_total = acc_score
                best_assign = tuple(current)
            elif acc_score > second_total:
                second_total = acc_score
            return
        for opt in options_per_slot[hud_slot]:
            if opt is not None:
                bit = 1 << opt
                if used & bit:
                    continue
                current.append(opt)
                _search(hud_slot + 1, used | bit, acc_score + sim_matrix[hud_slot][opt][0], current)
                current.pop()
            else:
                current.append(None)
                _search(hud_slot + 1, used, acc_score, current)
                current.pop()

    _search(0, 0, 0.0, [])

    # Check per-card ambiguity: if swapping a card to an unassigned draft player (or rival within min_margin)
    # produces nearly the same score, null that card per ADR-0007.
    assigned_set = {d for d in best_assign if d is not None}
    for hud_slot in range(5):
        d_idx = best_assign[hud_slot]
        cands = card_candidates.get(hud_slot, [])
        default_raw = cands[0][0] if cands else None
        if d_idx is None:
            bindings[(side, hud_slot)] = HudSlotBinding(
                side=side,
                hud_slot=hud_slot,
                canonical_slot=None,
                ign=None,
                hero=None,
                hud_ign_raw=default_raw,
                confidence=None,
            )
            continue

        sim, raw_txt, ocr_conf = sim_matrix[hud_slot][d_idx]
        ambiguous = False
        for other_d in range(n_draft):
            if other_d == d_idx:
                continue
            other_sim = sim_matrix[hud_slot][other_d][0]
            if other_d not in assigned_set and (sim - other_sim) < min_margin:
                ambiguous = True
                break
        if not ambiguous and second_total >= 0.0 and (best_total - second_total) < min_margin:
            # Global assignment tie — check if this card participates in a close swap with another card.
            for other_hud in range(5):
                if other_hud == hud_slot:
                    continue
                other_d = best_assign[other_hud]
                if other_d is None:
                    continue
                cur_pair = sim + sim_matrix[other_hud][other_d][0]
                swap_pair = sim_matrix[hud_slot][other_d][0] + sim_matrix[other_hud][d_idx][0]
                if (cur_pair - swap_pair) < min_margin:
                    ambiguous = True
                    break

        if ambiguous:
            bindings[(side, hud_slot)] = HudSlotBinding(
                side=side,
                hud_slot=hud_slot,
                canonical_slot=None,
                ign=None,
                hero=None,
                hud_ign_raw=raw_txt or default_raw,
                confidence=None,
            )
        else:
            dp = side_drafts[d_idx]
            conf = round(min(1.0, sim * max(0.5, min(1.0, ocr_conf))), 4)
            bindings[(side, hud_slot)] = HudSlotBinding(
                side=side,
                hud_slot=hud_slot,
                canonical_slot=dp.slot,
                ign=dp.ign,
                hero=dp.hero,
                hud_ign_raw=raw_txt,
                confidence=conf,
            )

    return bindings


def resolve_hud_slot_mapping(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    draft_players: Sequence[DraftPlayerRef],
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
    min_similarity: float = 0.68,
    min_margin: float = 0.08,
) -> HudSlotMap:
    """Resolve all 10 live HUD side-strip slots to canonical draft players via card IGN OCR."""
    extracted = extract_hud_card_igns(frame_bgr, profile, vision_engine=vision_engine)
    bindings: Dict[Tuple[str, int], HudSlotBinding] = {}
    for side in ("blue", "red"):
        side_cands = {slot: extracted.get((side, slot), []) for slot in range(5)}
        bindings.update(
            match_side_hud_cards_to_draft(
                side,
                side_cands,
                draft_players,
                min_similarity=min_similarity,
                min_margin=min_margin,
            )
        )
    return HudSlotMap(bindings=bindings)


def merge_hud_slot_mapping(
    existing: Optional[HudSlotMap],
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    draft_players: Sequence[DraftPlayerRef],
    *,
    vision_engine: Optional[AppleVisionEngine] = None,
    min_similarity: float = 0.68,
    min_margin: float = 0.08,
) -> HudSlotMap:
    """Retry unresolved HUD cards on a later frame and merge newly resolved bindings without losing prior ones."""
    if existing is not None and existing.resolved_count() >= 10:
        return existing
    fresh = resolve_hud_slot_mapping(
        frame_bgr,
        profile,
        draft_players,
        vision_engine=vision_engine,
        min_similarity=min_similarity,
        min_margin=min_margin,
    )
    if existing is None or not existing.bindings:
        return fresh

    merged = dict(existing.bindings)
    for side in ("blue", "red"):
        used_canonical = {
            b.canonical_slot
            for (s, _), b in merged.items()
            if s == side and b.canonical_slot is not None
        }
        for hud_slot in range(5):
            cur = merged.get((side, hud_slot))
            if cur is not None and cur.canonical_slot is not None:
                continue
            cand = fresh.bindings.get((side, hud_slot))
            if cand is not None and cand.canonical_slot is not None and cand.canonical_slot not in used_canonical:
                merged[(side, hud_slot)] = cand
                used_canonical.add(cand.canonical_slot)
            elif cur is None and cand is not None and cand.canonical_slot is None:
                merged[(side, hud_slot)] = cand
    return HudSlotMap(bindings=merged)


def resolve_played_heroes_from_hud_portraits(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    slot_map: HudSlotMap,
    *,
    portrait_matcher,
    blue_draft_pool: Sequence[str] = (),
    red_draft_pool: Sequence[str] = (),
    min_score: float = 0.48,
    min_margin: float = 0.08,
) -> Dict[Tuple[str, int], Tuple[str, float]]:
    """Match live HUD circular portraits within each team's 5 drafted heroes (T-0133, NULL when unsure).

    Returns `{(side, hud_slot): (hero, confidence)}` for confidently matched slots and updates
    `slot_map.bindings` in place where `hero` was previously `None`.
    """
    from draftvision.detectors.minimap import get_hud_portrait_boxes

    if portrait_matcher is None:
        return {}
    h, w = frame_bgr.shape[:2]
    boxes = get_hud_portrait_boxes(profile, w, h)
    resolved: Dict[Tuple[str, int], Tuple[str, float]] = {}

    for side, pool in (("blue", blue_draft_pool), ("red", red_draft_pool)):
        side_boxes = boxes.get(f"{side}_portraits") or []
        clean_pool = list(dict.fromkeys(p for p in pool if p))
        if len(side_boxes) != 5 or not clean_pool:
            continue
        # Score each HUD portrait against that team's drafted heroes only.
        mat: List[Dict[str, float]] = []
        for x1, y1, x2, y2 in side_boxes:
            crop = frame_bgr[y1:y2, x1:x2]
            mat.append(portrait_matcher.score_hud_portrait(crop, candidate_heroes=clean_pool))

        # Exact optimal 1-to-1 assignment within the team's drafted pool.
        best_total = -1.0
        best_assign: Tuple[Optional[str], ...] = (None,) * 5

        def _dfs(idx: int, used: set[str], acc: float, cur: List[Optional[str]]) -> None:
            nonlocal best_total, best_assign
            if idx == 5:
                if acc > best_total:
                    best_total = acc
                    best_assign = tuple(cur)
                return
            cur.append(None)
            _dfs(idx + 1, used, acc, cur)
            cur.pop()
            for hero, sc in mat[idx].items():
                if hero in used or sc < min_score:
                    continue
                used.add(hero)
                cur.append(hero)
                _dfs(idx + 1, used, acc + sc, cur)
                cur.pop()
                used.remove(hero)

        _dfs(0, set(), 0.0, [])
        for hud_slot, hero in enumerate(best_assign):
            if hero is None:
                continue
            sc = mat[hud_slot].get(hero, 0.0)
            rivals = [v for k, v in mat[hud_slot].items() if k != hero]
            second = max(rivals) if rivals else 0.0
            if sc >= min_score and (sc - second) >= min_margin:
                resolved[(side, hud_slot)] = (hero, round(sc, 4))
                cur_b = slot_map.bindings.get((side, hud_slot))
                if cur_b is not None and cur_b.hero is None:
                    slot_map.bindings[(side, hud_slot)] = HudSlotBinding(
                        side=cur_b.side,
                        hud_slot=cur_b.hud_slot,
                        canonical_slot=cur_b.canonical_slot,
                        ign=cur_b.ign,
                        hero=hero,
                        hud_ign_raw=cur_b.hud_ign_raw,
                        confidence=cur_b.confidence,
                    )
    return resolved


def draft_players_from_result(
    draft: DraftResult,
    *,
    heroes_are_final: bool = False,
) -> List[DraftPlayerRef]:
    return [
        DraftPlayerRef(
            side=s.side,
            slot=s.slot,
            ign=s.ign,
            hero=s.hero if heroes_are_final else None,
            draft_hero=s.hero,
        )
        for s in (*draft.blue_picks, *draft.red_picks)
    ]


def load_draft_players_from_db(conn: sqlite3.Connection, match_id: str) -> List[DraftPlayerRef]:
    rows = conn.execute(
        "SELECT side, slot, ign, hero, draft_hero FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    return [
        DraftPlayerRef(side=r[0], slot=int(r[1]), ign=r[2], hero=r[3], draft_hero=r[4])
        for r in rows
    ]
