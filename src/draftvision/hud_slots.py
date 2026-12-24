"""Map live HUD side-strip slots (0..4) to canonical draft players by card IGN (T-0117).

Pro MLBB broadcasts often order HUD side strips differently from draft pick order (for example,
reversed Red side on M6 World Championship or lane-sorted swaps on both sides). Per ADR-0007,
any HUD card whose IGN cannot be matched unambiguously resolves to `canonical_slot=None`
rather than silently inheriting the raw HUD row index.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.ocr.draft import DraftResult, _split_vertical, normalise_hero_key
from draftvision.ocr.engines import AppleVisionEngine, OCRBox
from draftvision.profiles import LayoutProfile, load_profile


_KDA_RE = re.compile(r"\d+\s*/\s*\d+")
# The level beside the name, as redrawn panels print it: "LV.4", often read as "LY 11" or "L.V. 13".
_LEVEL_RE = re.compile(r"^\W*L\W?[VY]\W*\d{1,2}\W*$", re.IGNORECASE)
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
    return s.translate(str.maketrans("1l0c", "iioo"))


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
        if _KDA_RE.search(txt) or "/" in txt or _PURE_NUM_RE.match(txt) or _LEVEL_RE.match(txt):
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
        assigned_d = best_assign[hud_slot]
        cands = card_candidates.get(hud_slot, [])
        default_raw = cands[0][0] if cands else None
        if assigned_d is None:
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

        sim, matched_raw, ocr_conf = sim_matrix[hud_slot][assigned_d]
        ambiguous = False
        for other_d in range(n_draft):
            if other_d == assigned_d:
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
                swap_d = best_assign[other_hud]
                if swap_d is None:
                    continue
                cur_pair = sim + sim_matrix[other_hud][swap_d][0]
                swap_pair = sim_matrix[hud_slot][swap_d][0] + sim_matrix[other_hud][assigned_d][0]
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
                hud_ign_raw=matched_raw or default_raw,
                confidence=None,
            )
        else:
            dp = side_drafts[assigned_d]
            conf = round(min(1.0, sim * max(0.0, min(1.0, ocr_conf))), 4)
            bindings[(side, hud_slot)] = HudSlotBinding(
                side=side,
                hud_slot=hud_slot,
                canonical_slot=dp.slot,
                ign=dp.ign,
                hero=dp.hero,
                hud_ign_raw=matched_raw,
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
    min_score: float = 0.62,
    min_margin: float = 0.08,
    allow_catalog_fallback: bool = True,
    catalog_min_score: float = 0.80,
    catalog_min_margin: float = 0.06,
) -> Dict[Tuple[str, int], Tuple[str, float]]:
    """Match live HUD side-strip portraits to played heroes (T-0164: NULL when unsure, 0 wrong).

    Stage 1 matches alive unmatched HUD portraits 1-to-1 within each team's drafted hero pool.
    Stage 2 (optional, strict structural gate) checks the remaining catalog for any alive slot
    still unmatched after Stage 1 (e.g. when a draft hero was unread), excluding all heroes
    already assigned on either side. Updates `slot_map.bindings` in place where `hero` is `None`.
    """
    from draftvision.detectors.minimap import get_hud_portrait_boxes, inspect_hud_portraits

    if portrait_matcher is None:
        return {}
    h, w = frame_bgr.shape[:2]
    boxes = get_hud_portrait_boxes(profile, w, h)
    dead_slots, _ = inspect_hud_portraits(frame_bgr, profile)
    resolved: Dict[Tuple[str, int], Tuple[str, float]] = {}

    assigned_global: set[str] = {
        b.hero for b in slot_map.bindings.values() if b.hero is not None
    }
    padded_crops: Dict[Tuple[str, int], np.ndarray] = {}
    pad = 6
    for side in ("blue", "red"):
        side_boxes = boxes.get(f"{side}_portraits") or []
        if len(side_boxes) != 5:
            continue
        for hud_slot, (x1, y1, x2, y2) in enumerate(side_boxes):
            if (side, hud_slot) in dead_slots:
                continue
            cur_b = slot_map.bindings.get((side, hud_slot))
            if cur_b is not None and cur_b.hero is not None:
                continue
            padded_crops[(side, hud_slot)] = frame_bgr[
                max(0, y1 - pad) : min(h, y2 + pad),
                max(0, x1 - pad) : min(w, x2 + pad),
            ]

    def _bind(side: str, hud_slot: int, hero: str, conf: float) -> None:
        resolved[(side, hud_slot)] = (hero, conf)
        assigned_global.add(hero)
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

    # Stage 1: exact optimal 1-to-1 assignment within each side's drafted pool.
    for side, pool in (("blue", blue_draft_pool), ("red", red_draft_pool)):
        clean_pool = [p for p in dict.fromkeys(pool) if p and p not in assigned_global]
        unmatched_slots = [idx for idx in range(5) if (side, idx) in padded_crops]
        if not clean_pool or not unmatched_slots:
            continue
        mat: Dict[int, Dict[str, float]] = {
            idx: portrait_matcher.score_hud_portrait(
                padded_crops[(side, idx)],
                candidate_heroes=clean_pool,
                min_grad_vec=0.35,
                min_grad_mag=0.38,
            )
            for idx in unmatched_slots
        }
        best_total = -1.0
        best_assign: Tuple[Optional[str], ...] = (None,) * len(unmatched_slots)

        def _dfs(
            pos: int,
            used: set[str],
            acc: float,
            cur: List[Optional[str]],
            slots_arg: List[int] = unmatched_slots,
            mat_arg: Dict[int, Dict[str, float]] = mat,
        ) -> None:
            nonlocal best_total, best_assign
            if pos == len(slots_arg):
                if acc > best_total:
                    best_total = acc
                    best_assign = tuple(cur)
                return
            slot_i = slots_arg[pos]
            cur.append(None)
            _dfs(pos + 1, used, acc, cur, slots_arg, mat_arg)
            cur.pop()
            for hero, sc in mat_arg[slot_i].items():
                if hero in used or sc < min_score:
                    continue
                used.add(hero)
                cur.append(hero)
                _dfs(pos + 1, used, acc + sc, cur, slots_arg, mat_arg)
                cur.pop()
                used.remove(hero)

        _dfs(0, set(), 0.0, [])
        for pos, hero in enumerate(best_assign):
            if hero is None:
                continue
            hud_slot = unmatched_slots[pos]
            sc = mat[hud_slot].get(hero, 0.0)
            rivals = [v for k, v in mat[hud_slot].items() if k != hero]
            second = max(rivals) if rivals else 0.0
            if sc >= min_score and (sc - second) >= min_margin:
                _bind(side, hud_slot, hero, round(sc, 4))

    # Stage 2: strict full-catalog fallback for alive unmatched slots (e.g. missed draft pick).
    if allow_catalog_fallback:
        still_open = [key for key in sorted(padded_crops) if key not in resolved]
        if still_open:
            remaining_catalog = [
                h_name for h_name in getattr(portrait_matcher, "_color_64", ()) if h_name not in assigned_global
            ]
            if remaining_catalog:
                provisional: Dict[Tuple[str, int], Tuple[str, float]] = {}
                by_hero: Dict[str, List[Tuple[Tuple[str, int], float]]] = {}
                for key in still_open:
                    scores = portrait_matcher.score_hud_portrait(
                        padded_crops[key],
                        candidate_heroes=remaining_catalog,
                        min_grad_vec=0.50,
                        min_grad_mag=0.50,
                    )
                    if not scores:
                        continue
                    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
                    top_h, top_s = ranked[0]
                    second_s = ranked[1][1] if len(ranked) > 1 else 0.0
                    if top_s >= catalog_min_score and (top_s - second_s) >= catalog_min_margin:
                        provisional[key] = (top_h, round(top_s, 4))
                        by_hero.setdefault(top_h, []).append((key, round(top_s, 4)))
                for hero, entries in by_hero.items():
                    if len(entries) == 1:
                        (s_side, s_slot), sc = entries[0]
                        _bind(s_side, s_slot, hero, sc)
                    else:
                        ranked_e = sorted(entries, key=lambda x: x[1], reverse=True)
                        if (ranked_e[0][1] - ranked_e[1][1]) >= catalog_min_margin:
                            (s_side, s_slot), sc = ranked_e[0]
                            _bind(s_side, s_slot, hero, sc)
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


@dataclass(frozen=True)
class PanelPlayer:
    side: str
    slot: int
    ign: Optional[str]
    ign_confidence: Optional[float]
    hero: Optional[str]
    hero_confidence: Optional[float]


class PanelRoster:
    """Players and heroes read from the in-game side panels alone, for videos with no draft or line-up (T-0331).

    Every sampled frame casts one vote per panel. A name or hero is only used once it has two votes and more than
    half of them, and a hero that two panels claim is given to neither.
    """

    MAX_FRAMES = 12
    MAX_FRAMES_UNSETTLED = 36  # marks drawn over the portraits can leave few clear views of one
    MIN_VOTES = 2
    HERO_MIN_SCORE = 0.80
    HERO_MIN_MARGIN = 0.06

    def __init__(self) -> None:
        self.frames = 0
        self._names: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        self._heroes: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}

    @classmethod
    def _settled(cls, votes: Sequence[Tuple[str, float]]) -> Tuple[Optional[str], Optional[float]]:
        if not votes:
            return (None, None)
        # A broadcast can print a name in capitals on one panel design and as typed on the next.
        folded, n = Counter(v.casefold() for v, _ in votes).most_common(1)[0]
        if n < cls.MIN_VOTES or 2 * n <= len(votes):
            return (None, None)
        same = [(v, c) for v, c in votes if v.casefold() == folded]
        value = Counter(v for v, _ in same).most_common(1)[0][0]
        return (value, round(sum(c for _, c in same) / n, 4))

    def observe(
        self,
        frame_bgr: np.ndarray,
        profile: LayoutProfile,
        *,
        names: Dict[Tuple[str, int], List[Tuple[str, float]]],
        portrait_matcher,
    ) -> None:
        """Add one live frame's votes; `names` is what `extract_hud_card_igns` read on it."""
        from draftvision.detectors.minimap import get_hud_portrait_boxes, inspect_hud_portraits

        for key, candidates in names.items():
            if candidates:
                self._names.setdefault(key, []).append(candidates[0])
        self.frames += 1
        if portrait_matcher is None:
            return
        h, w = frame_bgr.shape[:2]
        dead, _ = inspect_hud_portraits(frame_bgr, profile)
        min_score = self.HERO_MIN_SCORE if profile.panel_hero_min_score is None else profile.panel_hero_min_score
        pad = 6
        for side in ("blue", "red"):
            for slot, (x1, y1, x2, y2) in enumerate(get_hud_portrait_boxes(profile, w, h)[f"{side}_portraits"]):
                key = (side, slot)
                if key in dead or self._settled(self._heroes.get(key, ()))[0] is not None:
                    continue
                crop = frame_bgr[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)]
                ranked = sorted(portrait_matcher.score_hud_portrait(crop).items(), key=lambda kv: -kv[1])
                if not ranked:
                    continue
                hero, score = ranked[0]
                runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
                if score >= min_score and score - runner_up >= self.HERO_MIN_MARGIN:
                    self._heroes.setdefault(key, []).append((hero, score))

    def wants_more(self) -> bool:
        """Whether another frame can still settle something."""
        if self.frames < self.MAX_FRAMES:
            return True
        return self.frames < self.MAX_FRAMES_UNSETTLED and any(p.ign is None or p.hero is None for p in self.players())

    def players(self) -> List[PanelPlayer]:
        """Return the ten panels in screen order; anything not settled stays None."""
        heroes = {key: self._settled(votes) for key, votes in self._heroes.items()}
        claims = Counter(hero for hero, _ in heroes.values() if hero is not None)
        out: List[PanelPlayer] = []
        for side in ("blue", "red"):
            for slot in range(5):
                hero, hero_conf = heroes.get((side, slot), (None, None))
                if hero is not None and claims[hero] > 1:
                    hero, hero_conf = None, None
                ign, ign_conf = self._settled(self._names.get((side, slot), ()))
                out.append(PanelPlayer(side, slot, ign, ign_conf, hero, hero_conf))
        return out

    def slot_map(self) -> HudSlotMap:
        """Without a draft the panel order is the player order, so every panel is its own slot."""
        return HudSlotMap(
            {
                (p.side, p.slot): HudSlotBinding(p.side, p.slot, p.slot, p.ign, p.hero, p.ign, p.ign_confidence)
                for p in self.players()
            }
        )

    def save_to_db(self, conn: sqlite3.Connection, match_id: str) -> int:
        """Store the settled players of a match that has none yet; return how many rows were written."""
        if conn.execute("SELECT 1 FROM vod_players WHERE match_id = ? LIMIT 1", (match_id,)).fetchone():
            return 0
        known = [p for p in self.players() if p.ign is not None or p.hero is not None]
        conn.executemany(
            "INSERT INTO vod_players (match_id, side, slot, ign, ign_source, ign_confidence, hero, hero_confidence) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (match_id, p.side, p.slot, p.ign, "hud" if p.ign else None, p.ign_confidence, p.hero, p.hero_confidence)
                for p in known
            ],
        )
        conn.commit()
        return len(known)


def rebuild_panel_faces(recipe_path: Path | str, frames_dir: Path | str, templates_dir: Path | str, out_dir: Path | str) -> int:
    """Cut the panel faces of heroes out of saved frames again; return how many were written (T-0341).

    The recipe has one line per picture: the hero, the template that places the panels, the frame and the panel.
    Nothing is written when a frame is missing or `out_dir` already holds files.
    """
    from draftvision.detectors.minimap import get_hud_portrait_boxes

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files; choose a new folder")
    with Path(recipe_path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing = sorted({r["frame"] for r in rows if not (Path(frames_dir) / r["frame"]).is_file()})
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames are missing, first {missing[0]}")
    out.mkdir(parents=True, exist_ok=True)
    count: Counter[str] = Counter()
    for r in rows:
        frame = cv2.imread(str(Path(frames_dir) / r["frame"]))
        if frame is None:
            raise OSError(f"could not read {r['frame']}")
        profile = load_profile(Path(templates_dir) / f"{r['template']}.yaml")
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = get_hud_portrait_boxes(profile, w, h)[f"{r['side']}_portraits"][int(r["slot"])]
        key = normalise_hero_key(r["hero"])
        count[key] += 1
        if not cv2.imwrite(str(out / f"{key}__{count[key]:02d}.png"), frame[y1:y2, x1:x2]):
            raise OSError(f"could not write a face of {r['hero']}")
    return sum(count.values())
