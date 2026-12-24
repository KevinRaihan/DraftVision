"""Draft screen OCR (teams, 10 IGNs, 10 picks, 10 bans) and canonical HeroResolver."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Collection, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.ocr.engines import AppleVisionEngine, OCRBox
from draftvision.profiles import LayoutProfile
from draftvision.schema import draft_fingerprints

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
        for name in self.canonical:
            if " and " in name.lower():
                short_key = normalise_hero_key(re.sub(r"\band\b", "", name, flags=re.IGNORECASE))
                if short_key and short_key not in self._by_key:
                    self._by_key[short_key] = name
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
        return sum(1 for x, y in zip(a, b, strict=True) if x != y) == 1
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
    """Circular-masked NCC and inscribed-square splash matcher against locally synced hero portraits."""

    def __init__(
        self,
        heroes_dir: Path | str,
        resolver: HeroResolver,
        *,
        size: int = 48,
        square_heroes_dir: Optional[Path | str] = None,
        without: Collection[str] = (),
    ) -> None:
        """`without` names heroes that can't be in this match, such as ones released after it (T-0338)."""
        self.size = size
        self._templates: List[Tuple[str, np.ndarray]] = []
        self._color_squares: Dict[str, np.ndarray] = {}
        self._extra_color_squares: Dict[str, List[np.ndarray]] = {}
        self._color_64: Dict[str, np.ndarray] = {}
        self._panel_faces: Dict[str, List[np.ndarray]] = {}
        self._ban_gray_sources: Dict[str, List[np.ndarray]] = {}
        self._ban_templates_cache: Optional[List[Tuple[str, List, List]]] = None
        self._ban_result_cache: Dict[Tuple[bytes, Tuple[int, ...], float, float], Tuple[Optional[str], float]] = {}
        self._splash_scaled_cache: Dict[Tuple[str, int], List[np.ndarray]] = {}
        self._splash_result_cache: Dict[
            Tuple[bytes, Tuple[int, ...], float, float, float], Tuple[Optional[str], float]
        ] = {}
        self._mask = self._build_circular_mask(size)
        yy, xx = np.ogrid[:64, :64]
        self._mask_64_u8 = (((xx - 31.5) ** 2 + (yy - 31.5) ** 2) <= (24.0**2)).astype(np.uint8) * 255
        root = Path(heroes_dir)
        if not root.exists():
            return
        for png in sorted(root.glob("*.png")):
            canonical = resolver.resolve(png.stem, allow_fuzzy=False, allow_prefix=False)
            if not canonical or canonical in without:
                continue
            img = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if img is None:
                continue
            resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
            self._templates.append((canonical, self._normalize(gray)))
            hh, ww = img.shape[:2]
            margin = max(1, int(round(min(hh, ww) * 0.15)))
            self._color_squares[canonical] = img[margin : hh - margin, margin : ww - margin]
            self._color_64[canonical] = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            b_mg = max(1, int(round(min(hh, ww) * 0.06)))
            self._ban_gray_sources.setdefault(canonical, []).append(
                cv2.cvtColor(img[b_mg : hh - b_mg, b_mg : ww - b_mg], cv2.COLOR_BGR2GRAY)
            )

        sq_root = Path(square_heroes_dir) if square_heroes_dir is not None else (root.parent / "heroes_square")
        if sq_root.exists():
            for png in sorted(sq_root.glob("*.png")):
                canonical = resolver.resolve(png.stem, allow_fuzzy=False, allow_prefix=False)
                if not canonical or canonical in without:
                    continue
                img = cv2.imread(str(png), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                hh, ww = img.shape[:2]
                margin = max(1, int(round(min(hh, ww) * 0.15)))
                sq = img[margin : hh - margin, margin : ww - margin]
                if canonical in self._color_squares:
                    self._extra_color_squares.setdefault(canonical, []).append(sq)
                else:
                    self._color_squares[canonical] = sq
                b_mg = max(1, int(round(min(hh, ww) * 0.06)))
                self._ban_gray_sources.setdefault(canonical, []).append(
                    cv2.cvtColor(img[b_mg : hh - b_mg, b_mg : ww - b_mg], cv2.COLOR_BGR2GRAY)
                )

        # Optional sibling broadcast portrait variants (community_head & upper bust of squareheadbig, T-0177).
        for sib_name, crop_bust in (("heroes_chead", False), ("heroes_sqbig", True)):
            sib_root = root.parent / sib_name
            if not sib_root.exists():
                continue
            for png in sorted(sib_root.glob("*.png")):
                canonical = resolver.resolve(png.stem, allow_fuzzy=False, allow_prefix=False)
                if not canonical or canonical in without:
                    continue
                c_img = cv2.imread(str(png), cv2.IMREAD_COLOR)
                if c_img is None or c_img.size == 0:
                    continue
                hh, ww = c_img.shape[:2]
                if crop_bust:
                    sub_bgr = c_img[0 : max(8, int(hh * 0.62)), int(ww * 0.18) : max(8, int(ww * 0.82))]
                else:
                    b_mg = max(1, int(round(min(hh, ww) * 0.06)))
                    sub_bgr = c_img[b_mg : hh - b_mg, b_mg : ww - b_mg]
                if sub_bgr.size == 0:
                    continue
                if not crop_bust:
                    self._ban_gray_sources.setdefault(canonical, []).append(
                        cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
                    )
                # Also register distinct color square variants for draft splash matching (skip near-duplicates).
                sh, sw = sub_bgr.shape[:2]
                if crop_bust:
                    sq_bgr = sub_bgr
                else:
                    cm = max(1, int(round(min(sh, sw) * 0.06)))
                    sq_bgr = sub_bgr[cm : sh - cm, cm : sw - cm] if (sh > 2 * cm and sw > 2 * cm) else sub_bgr
                if sq_bgr.size > 0:
                    cand24 = cv2.resize(sq_bgr, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
                    cand24 = (cand24 - float(cand24.mean())) / (float(cand24.std()) + 1e-6)
                    existing_sq = (
                        [self._color_squares[canonical]] if canonical in self._color_squares else []
                    ) + self._extra_color_squares.get(canonical, [])
                    is_dup = False
                    for ex in existing_sq:
                        ex24 = cv2.resize(ex, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
                        ex24 = (ex24 - float(ex24.mean())) / (float(ex24.std()) + 1e-6)
                        if float((cand24 * ex24).mean()) >= 0.94:
                            is_dup = True
                            break
                    if not is_dup:
                        if canonical in self._color_squares:
                            self._extra_color_squares.setdefault(canonical, []).append(sq_bgr)
                        else:
                            self._color_squares[canonical] = sq_bgr

        # Faces as the player panels print them, several per hero: `<hero>__<n>.png` (T-0341).
        for png in sorted((root.parent / "heroes_panel").glob("*__*.png")):
            canonical = resolver.resolve(png.stem.split("__")[0], allow_fuzzy=False, allow_prefix=False)
            face = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if canonical and canonical not in without and face is not None:
                self._panel_faces.setdefault(canonical, []).append(face)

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

    @staticmethod
    def _sobel_feats(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        gf = gray.astype(np.float32)
        gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
        return (gx, gy, np.hypot(gx, gy))

    def _ensure_ban_templates(self) -> List[Tuple[str, List, List]]:
        if self._ban_templates_cache is not None:
            return self._ban_templates_cache
        built: List[Tuple[str, List, List]] = []
        for hero, srcs in sorted(self._ban_gray_sources.items()):
            small_tmpls = []
            big_tmpls = []
            uniq: List[np.ndarray] = []
            for s in srcs:
                s32 = cv2.resize(s, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                s32 = (s32 - float(s32.mean())) / (float(s32.std()) + 1e-6)
                if all(float((s32 * u).mean()) < 0.94 for u in uniq):
                    uniq.append(s32)
                    sh, sw = s.shape[:2]
                    m_in = max(1, int(round(min(sh, sw) * 0.11)))
                    s_inner = s[m_in : sh - m_in, m_in : sw - m_in] if (sh > 2 * m_in + 4 and sw > 2 * m_in + 4) else s
                    s_top = s[0 : max(8, int(round(sh * 0.68))), max(0, int(round(sw * 0.04))) : max(8, int(round(sw * 0.96)))]
                    for s_var in (s, s_inner):
                        for t0 in (s_var, cv2.flip(s_var, 1)):
                            for sz in (36, 44, 52, 60):
                                tg = cv2.resize(t0, (sz, sz), interpolation=cv2.INTER_AREA)
                                tx, ty, tmag = self._sobel_feats(tg)
                                tvec = np.concatenate([tx.ravel(), ty.ravel()])
                                tn = float(np.linalg.norm(tvec)) + 1e-6
                                small_tmpls.append((sz, sz, tg, tmag, tvec / tn))
                    # Upper-head rectangular crop for bottom-clipped horizontal ban strips (T-0250).
                    if s_top.size > 0 and s_top.shape[0] >= 8 and s_top.shape[1] >= 8:
                        top_aspect = s_top.shape[0] / float(s_top.shape[1])
                        for t0 in (s_top, cv2.flip(s_top, 1)):
                            for tw in (48, 58, 68):
                                th = max(24, int(round(tw * top_aspect)))
                                tg = cv2.resize(t0, (tw, th), interpolation=cv2.INTER_AREA)
                                tx, ty, tmag = self._sobel_feats(tg)
                                tvec = np.concatenate([tx.ravel(), ty.ravel()])
                                tn = float(np.linalg.norm(tvec)) + 1e-6
                                small_tmpls.append((tw, th, tg, tmag, tvec / tn))
                    for t0 in (s, cv2.flip(s, 1)):
                        for bsz in (72, 86):
                            tg_b = cv2.resize(t0, (bsz, bsz), interpolation=cv2.INTER_AREA)
                            tx_b, ty_b, tmag_b = self._sobel_feats(tg_b)
                            big_tmpls.append((tg_b, tx_b, ty_b, tmag_b))
            if small_tmpls or big_tmpls:
                built.append((hero, small_tmpls, big_tmpls))
        self._ban_templates_cache = built
        return built

    def _score_ban_gray(self, g_query: np.ndarray) -> List[Tuple[float, str]]:
        """Score a resized grayscale ban crop against all hero ban templates (descending score)."""
        nh, nw = g_query.shape[:2]
        px_q, py_q, pmag_q = self._sobel_feats(g_query)
        cy, cx = nh // 2, nw // 2
        g_in = g_query[cy - 26 : cy + 26, cx - 26 : cx + 26]
        px_in, py_in, pmag_in = self._sobel_feats(g_in)
        pvec_in = np.concatenate([px_in.ravel(), py_in.ravel()])
        pvec_in_u = pvec_in / (float(np.linalg.norm(pvec_in)) + 1e-6)

        scored: List[Tuple[float, str]] = []
        for hero, small_tmpls, big_tmpls in self._ensure_ban_templates():
            best_comb = -1.0
            for tw, th, tg, tmag, tvec_u in small_tmpls:
                if th > nh or tw > nw:
                    continue
                r_g = cv2.matchTemplate(g_query, tg, cv2.TM_CCOEFF_NORMED)
                r_m = cv2.matchTemplate(pmag_q, tmag, cv2.TM_CCOEFF_NORMED)
                r_comb = 0.50 * r_g + 0.50 * r_m
                _, mv, _, ml = cv2.minMaxLoc(r_comb)
                if mv < 0.30:
                    continue
                x, y = ml
                ncc = float(r_g[y, x])
                gm = float(r_m[y, x])
                pvec = np.concatenate([px_q[y : y + th, x : x + tw].ravel(), py_q[y : y + th, x : x + tw].ravel()])
                gv = float(np.dot(pvec, tvec_u) / (float(np.linalg.norm(pvec)) + 1e-6))
                comb = 0.35 * ncc + 0.35 * gv + 0.30 * gm
                if comb > best_comb:
                    best_comb = comb
            for tg, tx, ty, tmag in big_tmpls:
                r_g = cv2.matchTemplate(tg, g_in, cv2.TM_CCOEFF_NORMED)
                r_m = cv2.matchTemplate(tmag, pmag_in, cv2.TM_CCOEFF_NORMED)
                r_comb = 0.50 * r_g + 0.50 * r_m
                _, mv, _, ml = cv2.minMaxLoc(r_comb)
                if mv < 0.30:
                    continue
                x, y = ml
                ncc = float(r_g[y, x])
                gm = float(r_m[y, x])
                tvec = np.concatenate([tx[y : y + 52, x : x + 52].ravel(), ty[y : y + 52, x : x + 52].ravel()])
                gv = float(np.dot(pvec_in_u, tvec) / (float(np.linalg.norm(tvec)) + 1e-6))
                comb = 0.35 * ncc + 0.35 * gv + 0.30 * gm
                if comb > best_comb:
                    best_comb = comb
            if best_comb > 0.24:
                scored.append((best_comb, hero))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return scored

    @staticmethod
    def _ban_z_score(scored: List[Tuple[float, str]]) -> float:
        c1 = scored[0][0]
        bg_scores = [s for s, _ in scored[1:] if s > 0.0]
        return (
            (c1 - float(np.mean(bg_scores))) / (float(np.std(bg_scores)) + 1e-6)
            if len(bg_scores) >= 10
            else 10.0
        )

    def match_ban(
        self,
        crop_bgr: np.ndarray,
        *,
        min_score: float = 0.485,
        min_margin: float = 0.04,
    ) -> Tuple[Optional[str], float]:
        """Aspect-preserving, flip- and mild-rotation-invariant grayscale + Sobel matcher with z-score calibration (T-0177, T-0250)."""
        if not self._ban_gray_sources or crop_bgr is None or crop_bgr.size == 0:
            return (None, 0.0)
        ch, cw = crop_bgr.shape[:2]
        scale = 64.0 / max(1, min(ch, cw))
        nh = min(112, max(64, int(round(ch * scale))))
        nw = min(112, max(64, int(round(cw * scale))))
        g_query = cv2.cvtColor(cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if float(g_query.std()) < 10.0:
            return (None, 0.0)
        digest = hashlib.blake2b(crop_bgr.tobytes(), digest_size=16).digest()
        cache_key = (digest, crop_bgr.shape, float(min_score), float(min_margin))
        cached = self._ban_result_cache.get(cache_key)
        if cached is not None:
            return cached

        scored = self._score_ban_gray(g_query)
        result: Tuple[Optional[str], float]
        if not scored:
            result = (None, 0.0)
        else:
            c1, h1 = scored[0]
            c2 = scored[1][0] if len(scored) > 1 else 0.0
            z_score = self._ban_z_score(scored)
            if (c1 >= min_score and (c1 - c2) >= min_margin and z_score >= 3.8) or (
                c1 >= (min_score - 0.04) and (c1 - c2) >= max(min_margin + 0.04, 0.08) and z_score >= 4.8
            ):
                result = (h1, min(1.0, round(c1, 4)))
            else:
                result = (None, max(0.0, round(c1, 4)))

        # Fallback for mildly tilted broadcast ban portraits (e.g. ~18 deg head tilt):
        # only runs when the 0-deg pass found no match and enforces a stricter score/margin/z bar.
        if result[0] is None:
            rot_min_score = max(min_score + 0.065, 0.55)
            rot_min_margin = max(min_margin + 0.02, 0.06)
            best_rot: Optional[Tuple[str, float]] = None
            for ang in (18.0, -18.0):
                mat = cv2.getRotationMatrix2D((nw / 2.0, nh / 2.0), ang, 1.0)
                g_rot = cv2.warpAffine(g_query, mat, (nw, nh), borderMode=cv2.BORDER_REPLICATE)
                r_scored = self._score_ban_gray(g_rot)
                if not r_scored:
                    continue
                rc1, rh1 = r_scored[0]
                rc2 = r_scored[1][0] if len(r_scored) > 1 else 0.0
                rz = self._ban_z_score(r_scored)
                if rc1 >= rot_min_score and (rc1 - rc2) >= rot_min_margin and rz >= 4.5:
                    if best_rot is None or rc1 > best_rot[1]:
                        best_rot = (rh1, min(1.0, round(rc1, 4)))
            if best_rot is not None:
                result = best_rot

        if len(self._ban_result_cache) >= 256:
            self._ban_result_cache.clear()
        self._ban_result_cache[cache_key] = result
        return result

    @staticmethod
    def _gradient_alignment(patch_bgr: np.ndarray, tmpl_bgr: np.ndarray) -> Tuple[float, float]:
        """Compute oriented Sobel vector cosine similarity and gradient-magnitude Pearson correlation."""
        pg = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        tg = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        px = cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3)
        py = cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3)
        tx = cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3)
        ty = cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3)
        pvec = np.concatenate([px.ravel(), py.ravel()])
        tvec = np.concatenate([tx.ravel(), ty.ravel()])
        pn = float(np.linalg.norm(pvec))
        tn = float(np.linalg.norm(tvec))
        if pn < 1e-4 or tn < 1e-4:
            return (0.0, 0.0)
        gv = float(np.dot(pvec, tvec) / (pn * tn))
        pm = np.hypot(px, py).ravel()
        tm = np.hypot(tx, ty).ravel()
        pm_std = float(pm.std())
        tm_std = float(tm.std())
        if pm_std < 1e-4 or tm_std < 1e-4:
            return (gv, 0.0)
        gm = float(np.dot(pm - pm.mean(), tm - tm.mean()) / (pm.size * pm_std * tm_std))
        return (gv, gm)

    @classmethod
    def _splash_gradient_ok(cls, patch_bgr: np.ndarray, tmpl_bgr: np.ndarray, sz: int) -> bool:
        """Verify structural edge alignment (oriented Sobel + magnitude NCC) to reject color-blob false matches (T-0152)."""
        gv, gm = cls._gradient_alignment(patch_bgr, tmpl_bgr)
        if sz <= 24:
            return gv >= 0.62 and gm >= 0.58
        if sz <= 40:
            return gv >= 0.38 and gm >= 0.42
        return gv >= 0.28 and gm >= 0.38

    def _get_splash_templates(self, hero: str, sz: int) -> List[np.ndarray]:
        key = (hero, sz)
        cached = self._splash_scaled_cache.get(key)
        if cached is not None:
            return cached
        hero_squares = [self._color_squares[hero], *self._extra_color_squares.get(hero, ())]
        tmpls: List[np.ndarray] = []
        for sq in hero_squares:
            r = cv2.resize(sq, (sz, sz), interpolation=cv2.INTER_AREA)
            tmpls.append(r)
            tmpls.append(cv2.flip(r, 1))
        self._splash_scaled_cache[key] = tmpls
        return tmpls

    def _score_splash_with_raw(
        self,
        crop_bgr: np.ndarray,
        *,
        candidate_heroes: Optional[Iterable[str]] = None,
        scales: Sequence[int] = (24, 34, 46, 58),
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Return `(gated_scores, raw_scores)` across candidate heroes for structural + competitor checks (T-0152, T-0169)."""
        if not self._color_squares or crop_bgr is None or crop_bgr.size == 0:
            return ({}, {})
        ch, cw = crop_bgr.shape[:2]
        if ch < 24 or cw < 24:
            return ({}, {})
        card_s = cv2.resize(crop_bgr, (max(16, cw // 2), max(16, ch // 2)), interpolation=cv2.INTER_AREA)
        if float(cv2.cvtColor(card_s, cv2.COLOR_BGR2GRAY).std()) < 10.0:
            return ({}, {})
        pool = (
            [h for h in candidate_heroes if h in self._color_squares]
            if candidate_heroes is not None
            else list(self._color_squares.keys())
        )
        valid_scales = [sz for sz in scales if sz <= card_s.shape[0] and sz <= card_s.shape[1]]
        scores: Dict[str, float] = {}
        raw_scores: Dict[str, float] = {}
        for hero in pool:
            best_s = -1.0
            best_raw = -1.0
            for sz in valid_scales:
                for t in self._get_splash_templates(hero, sz):
                    r1 = cv2.matchTemplate(card_s, t, cv2.TM_CCOEFF_NORMED)
                    _, mv1, _, _ = cv2.minMaxLoc(r1)
                    # Upper bound: r2 <= 1.0, so 0.55*r1 + 0.45*r2 <= 0.55*mv1 + 0.45.
                    # Skip TM_SQDIFF_NORMED whenever it cannot beat best_raw or the 0.45 floor.
                    if 0.55 * float(mv1) + 0.45 <= max(best_raw, 0.45):
                        continue
                    r2 = 1.0 - cv2.matchTemplate(card_s, t, cv2.TM_SQDIFF_NORMED)
                    comb = 0.55 * r1 + 0.45 * r2
                    _, mv, _, ml = cv2.minMaxLoc(comb)
                    v = float(mv)
                    if v > best_raw:
                        best_raw = v
                    if v <= best_s or v < 0.45:
                        continue
                    px, py = ml
                    if self._splash_gradient_ok(card_s[py : py + sz, px : px + sz], t, sz):
                        best_s = v
            if best_raw > 0.0:
                raw_scores[hero] = round(min(1.0, best_raw), 4)
            if best_s > 0.0:
                scores[hero] = round(min(1.0, best_s), 4)
        return (scores, raw_scores)

    def score_splash(
        self,
        crop_bgr: np.ndarray,
        *,
        candidate_heroes: Optional[Iterable[str]] = None,
        scales: Sequence[int] = (24, 34, 46, 58),
    ) -> Dict[str, float]:
        """Multi-scale inscribed-square color+NCC splash portrait similarity with structural edge verification."""
        scores, _ = self._score_splash_with_raw(
            crop_bgr, candidate_heroes=candidate_heroes, scales=scales
        )
        return scores

    def match_splash(
        self,
        crop_bgr: np.ndarray,
        *,
        candidate_heroes: Optional[Iterable[str]] = None,
        scales: Sequence[int] = (24, 34, 46, 58),
        min_score: float = 0.77,
        min_margin: float = 0.035,
        max_raw_competitor_lead: float = 0.025,
    ) -> Tuple[Optional[str], float]:
        cache_key = None
        if candidate_heroes is None and crop_bgr is not None and crop_bgr.size > 0:
            thumb = hashlib.blake2b(crop_bgr.tobytes(), digest_size=16).digest()
            cache_key = (thumb, tuple(scales), min_score, min_margin, max_raw_competitor_lead)
            cached = self._splash_result_cache.get(cache_key)
            if cached is not None:
                return cached
        scores, raw_scores = self._score_splash_with_raw(
            crop_bgr, candidate_heroes=candidate_heroes, scales=scales
        )
        result: Tuple[Optional[str], float]
        if not scores:
            result = (None, 0.0)
        else:
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best_h, best_s = ranked[0]
            second_s = ranked[1][1] if len(ranked) > 1 else 0.0
            if best_s < min_score or (best_s - second_s) < min_margin:
                result = (None, max(0.0, best_s))
            else:
                # Reject accidental edge hits when another hero beats best_h on raw template score
                # (e.g. shifted/sliced mid-draft cards where 132 heroes failed the edge gate, T-0169).
                best_raw = raw_scores.get(best_h, best_s)
                max_raw_other = max((v for h, v in raw_scores.items() if h != best_h), default=0.0)
                if max_raw_other - best_raw > max_raw_competitor_lead:
                    result = (None, max(0.0, best_s))
                else:
                    result = (best_h, best_s)
        if cache_key is not None:
            if len(self._splash_result_cache) > 4096:
                self._splash_result_cache.clear()
            self._splash_result_cache[cache_key] = result
        return result

    def match_team_splashes(
        self,
        crops: Sequence[np.ndarray],
        *,
        candidate_heroes: Optional[Sequence[str]] = None,
        scales: Sequence[int] = (46, 58, 70, 82),
        min_pool_score: float = 0.62,
        min_catalog_score: float = 0.77,
        min_margin: float = 0.03,
    ) -> List[Tuple[Optional[str], Optional[float]]]:
        """Match 5 team line-up splash cards 1-to-1 within `candidate_heroes` (or full catalog)."""
        n = len(crops)
        pool = [h for h in dict.fromkeys(candidate_heroes or ()) if h in self._color_squares]
        out: List[Tuple[Optional[str], Optional[float]]] = [(None, None)] * n
        assigned_heroes: set[str] = set()

        # Only restrict to bipartite pool assignment when we have a COMPLETE n-hero draft pool.
        # Partial pools (< n heroes) must not force a missing card onto the wrong hero from the partial set.
        if len(pool) == n:
            mat = [self.score_splash(c, candidate_heroes=pool, scales=scales) for c in crops]
            best_total = -1.0
            best_assign: Tuple[Optional[str], ...] = (None,) * n

            def _dfs(idx: int, used: set[str], acc: float, cur: List[Optional[str]]) -> None:
                nonlocal best_total, best_assign
                if idx == n:
                    if acc > best_total:
                        best_total = acc
                        best_assign = tuple(cur)
                    return
                opts: List[Optional[str]] = [None]
                for h in pool:
                    if h not in used:
                        opts.append(h)
                for opt in opts:
                    if opt is None:
                        cur.append(None)
                        _dfs(idx + 1, used, acc, cur)
                        cur.pop()
                    else:
                        s = mat[idx].get(opt, 0.0)
                        if s < 0.45:
                            continue
                        used.add(opt)
                        cur.append(opt)
                        _dfs(idx + 1, used, acc + s, cur)
                        cur.pop()
                        used.remove(opt)

            _dfs(0, set(), 0.0, [])
            strong_count = sum(
                1 for idx, h in enumerate(best_assign) if h is not None and mat[idx].get(h, 0.0) >= 0.72
            )
            for idx, h in enumerate(best_assign):
                if h is None:
                    continue
                s = mat[idx].get(h, 0.0)
                if s >= max(min_pool_score, 0.70) or (strong_count >= n - 1 and s >= 0.50):
                    out[idx] = (h, round(s, 4))
                    assigned_heroes.add(h)
            if all(h is not None for h, _ in out):
                return out

        # Match any unmatched cards against full catalog (excluding already-assigned heroes).
        # If a partial draft pool exists, give a gentle tie-break bonus only when the pool hero
        # is already a strong visual match (>= 0.72), never hijacking an absent hero.
        unmatched_idxs = [idx for idx, (h, _) in enumerate(out) if h is None]
        if unmatched_idxs:
            remaining_catalog = [h for h in self._color_squares if h not in assigned_heroes]
            chosen: Dict[str, List[int]] = {}
            for idx in unmatched_idxs:
                smap = self.score_splash(crops[idx], candidate_heroes=remaining_catalog, scales=scales)
                if not smap:
                    continue
                ranked = sorted(smap.items(), key=lambda kv: kv[1], reverse=True)
                best_h, best_s = ranked[0]
                second_s = ranked[1][1] if len(ranked) > 1 else 0.0
                if best_s >= min_catalog_score and (best_s - second_s) >= min_margin:
                    out[idx] = (best_h, round(best_s, 4))
                    chosen.setdefault(best_h, []).append(idx)
            for _hero, idxs in chosen.items():
                if len(idxs) > 1:
                    best_idx = max(idxs, key=lambda k: out[k][1] or 0.0)
                    for k in idxs:
                        if k != best_idx:
                            out[k] = (None, None)
            # Final pass: if 4 of 5 cards matched cleanly against the catalog AND a partial draft pool
            # contains 1 unassigned hero that wasn't matched yet (e.g. revamped skin/splash art),
            # assign that unique remaining pool hero when its visual score is plausible (>= 0.50).
            still_unmatched = [idx for idx, (h, _) in enumerate(out) if h is None]
            matched_now = {h for h, _ in out if h is not None}
            leftover_pool = [h for h in pool if h not in matched_now]
            if len(still_unmatched) == 1 and len(leftover_pool) == 1:
                u_idx = still_unmatched[0]
                l_hero = leftover_pool[0]
                s_map = self.score_splash(crops[u_idx], candidate_heroes=[l_hero], scales=scales)
                l_score = s_map.get(l_hero, 0.0)
                if l_score >= 0.50:
                    out[u_idx] = (l_hero, round(l_score, 4))
        return out

    def score_hud_portrait(
        self,
        crop_bgr: np.ndarray,
        *,
        candidate_heroes: Optional[Iterable[str]] = None,
        scales: Sequence[int] = (36, 44, 52),
        min_grad_vec: float = 0.35,
        min_grad_mag: float = 0.38,
    ) -> Dict[str, float]:
        """Shift-tolerant, flip-invariant live HUD portrait matcher across head + squarehead with edge verification (T-0164)."""
        if not self._color_64 or crop_bgr is None or crop_bgr.size == 0:
            return {}
        c_big = cv2.resize(crop_bgr, (76, 76), interpolation=cv2.INTER_AREA)
        if float(cv2.cvtColor(c_big, cv2.COLOR_BGR2GRAY).std()) < 10.0:
            return {}
        pool = (
            [h for h in candidate_heroes if h in self._color_64]
            if candidate_heroes is not None
            else list(self._color_64.keys())
        )
        scores: Dict[str, float] = {}
        for hero in pool:
            best_v = -1.0
            sources = [
                self._color_64[hero],
                *self._extra_color_squares.get(hero, ()),
                *self._panel_faces.get(hero, ()),
            ]
            for src in sources:
                sh, sw = src.shape[:2]
                mg = max(1, int(round(min(sh, sw) * 0.14)))
                inner = src[mg : sh - mg, mg : sw - mg]
                if inner.size == 0:
                    continue
                for t0 in (inner, cv2.flip(inner, 1)):
                    for sz in scales:
                        if sz > c_big.shape[0] or sz > c_big.shape[1]:
                            continue
                        t = cv2.resize(t0, (sz, sz), interpolation=cv2.INTER_AREA)
                        r1 = cv2.matchTemplate(c_big, t, cv2.TM_CCOEFF_NORMED)
                        r2 = 1.0 - cv2.matchTemplate(c_big, t, cv2.TM_SQDIFF_NORMED)
                        comb = 0.65 * r1 + 0.35 * r2
                        _, mv, _, ml = cv2.minMaxLoc(comb)
                        v = float(mv)
                        if v <= best_v or v < 0.45:
                            continue
                        px, py = ml
                        gv, gm = self._gradient_alignment(c_big[py : py + sz, px : px + sz], t)
                        if gv >= min_grad_vec and gm >= min_grad_mag:
                            best_v = v
            if best_v > 0.0:
                scores[hero] = round(min(1.0, best_v), 4)
        return scores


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


_NOISE_PATTERNS = re.compile(r"^(pick/ban|rate|last|\d+(\.\d+)?%|\d+x|best of \d+|game \d+)$", re.IGNORECASE)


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
    ordered = sorted(clean, key=lambda b: (b.bbox[1] + b.bbox[3], b.bbox[1], b.text))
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


def _strip_team_edge_noise(text: str) -> str:
    """Strip trailing/leading flag-icon OCR noise tokens (e.g. 'C=', '=') from a team tag."""
    cleaned = re.sub(r"\s+[A-Za-z]?[^A-Za-z0-9\s]+\s*$", "", text.strip())
    cleaned = re.sub(r"^\s*[^A-Za-z0-9\s]+[A-Za-z]?\s+", "", cleaned)
    return cleaned.strip()


def _select_draft_team_from_boxes(
    boxes: Sequence[OCRBox],
) -> Tuple[Optional[str], Optional[float]]:
    """Select the primary broadcast team tag from a draft team-badge ROI (T-0144, T-0177).

    Draft team badges often contain small emblem subtext above or beside the main tag.
    When multiple text lines are present, prefer a dominant larger-font line (>= 1.5x taller),
    otherwise take the bottom-most clean line (standard tag position below the emblem).
    """
    valid: List[Tuple[str, OCRBox]] = []
    for b in boxes:
        txt = _strip_team_edge_noise(b.text)
        if txt and not _NOISE_PATTERNS.match(txt) and sum(1 for ch in txt if ch.isalpha()) >= 2:
            valid.append((txt, b))
    if not valid:
        return (None, None)
    # Drop mixed lowercase+digit logo-noise tokens (e.g. 'n03' before a tag) when clean tokens exist (T-0144).
    clean_boxes = [
        (txt, b)
        for txt, b in valid
        if not (re.match(r"^(?:[a-z]+\d+|\d+[a-z]+)$", txt) and any(ch.islower() for ch in txt))
    ]
    use_boxes = clean_boxes if clean_boxes else valid
    if len(use_boxes) == 1:
        txt0, b0 = use_boxes[0]
        return (txt0, round(float(b0.confidence), 4))

    # Prefer ASCII-clean tags when non-ASCII diacritics appear from logo art.
    ascii_boxes = [(txt, b) for txt, b in use_boxes if txt.isascii()]
    if ascii_boxes:
        use_boxes = ascii_boxes
        if len(use_boxes) == 1:
            txt0, b0 = use_boxes[0]
            return (txt0, round(float(b0.confidence), 4))

    # 1. Dominant large-font line (>= 1.5x taller than the runner-up): e.g. large tag next to small crest text.
    by_height = sorted(use_boxes, key=lambda pair: float(pair[1].bbox[3]), reverse=True)
    if float(by_height[0][1].bbox[3]) >= 1.5 * max(1.0, float(by_height[1][1].bbox[3])):
        txt_h, top_h = by_height[0]
        return (txt_h, round(float(top_h.confidence), 4))

    # 2. Same-row multi-word team names stay joined; stacked emblem-over-tag keeps the bottom-most row.
    max_bottom = max(float(b.bbox[1] + b.bbox[3]) for _, b in use_boxes)
    ref_h = max(float(b.bbox[3]) for _, b in use_boxes)
    bottom_row = [
        (txt, b)
        for txt, b in use_boxes
        if (max_bottom - float(b.bbox[1] + b.bbox[3])) <= 0.45 * max(1.0, ref_h)
    ]
    bottom_row.sort(key=lambda pair: float(pair[1].bbox[0]))
    name = " ".join(txt for txt, _ in bottom_row)
    conf = round(min(float(b.confidence) for _, b in bottom_row), 4)
    return (name, conf)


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
    card_unpicked: Dict[str, bool] = {}
    is_bottom_dock = profile.draft_layout == "bottom_dock"
    is_vertical_hero = profile.draft_card_style == "vertical_hero"
    ign_band = profile.draft_ign_band
    for side in ("blue", "red"):
        x1, y1, x2, y2 = profile.get("draft", f"{side}_picks").to_pixels(w, h)
        panel = frame_bgr[y1:y2, x1:x2]
        cards = _split_horizontal(panel, 5) if is_bottom_dock else _split_vertical(panel, 5)
        for idx, card in enumerate(cards):
            card_crops[f"{side}_card_{idx}"] = card
            if is_vertical_hero:
                ch, cw = card.shape[:2]
                portrait_top = card[: int(ch * 0.78), :]
                hsv_top = cv2.cvtColor(portrait_top, cv2.COLOR_BGR2HSV) if portrait_top.size > 0 else None
                wf = (
                    float(((hsv_top[:, :, 1] < 30) & (hsv_top[:, :, 2] > 215)).mean())
                    if hsv_top is not None
                    else 0.0
                )
                is_blank_card = wf >= 0.30
                card_unpicked[f"{side}_card_{idx}"] = is_blank_card
                if not is_blank_card:
                    label_w = max(8, int(cw * 0.24))
                    on_right = side == "red" and profile.draft_red_label == "right"
                    vstrip = card[int(ch * 0.02) : int(ch * 0.78), cw - label_w : cw] if on_right else (
                        card[int(ch * 0.02) : int(ch * 0.78), 0:label_w]
                    )
                    crops[f"{side}_vhero_{idx}"] = cv2.rotate(vstrip, cv2.ROTATE_90_COUNTERCLOCKWISE)
                crops[f"{side}_footer_{idx}"] = card[int(ch * 0.80) :, :]
            elif is_bottom_dock:
                band_lo, band_hi = ign_band if ign_band is not None else (0.78, 1.0)
                crops[f"{side}_footer_{idx}"] = card[
                    int(card.shape[0] * band_lo) : int(round(card.shape[0] * band_hi)), :
                ]
                if profile.draft_hero_band is not None:
                    hero_lo, hero_hi = profile.draft_hero_band
                    crops[f"{side}_hero_{idx}"] = card[
                        int(card.shape[0] * hero_lo) : int(round(card.shape[0] * hero_hi)), :
                    ]
            else:
                crops[f"{side}_footer_{idx}"] = card

    ocr_results = vision.read_crops_parallel(crops, max_workers=4, upscale=3.0)

    blue_team, blue_team_conf = _select_draft_team_from_boxes(ocr_results.get("blue_team_name", ()))
    red_team, red_team_conf = _select_draft_team_from_boxes(ocr_results.get("red_team_name", ()))

    picks_by_side: Dict[str, List[DraftSlot]] = {"blue": [], "red": []}
    for side in ("blue", "red"):
        for idx in range(5):
            if is_vertical_hero:
                # Vertical hero label along the left card edge + horizontal IGN in bottom footer.
                hero = None
                hero_conf = None
                match_kind = None
                for hb in ocr_results.get(f"{side}_vhero_{idx}", ()):
                    h_name, h_kind, h_mult = resolver.resolve_with_kind(
                        hb.text.strip(),
                        allow_fuzzy=True,
                        allow_prefix=False,
                    )
                    if h_name is not None:
                        hero = h_name
                        hero_conf = round(hb.confidence * h_mult, 4)
                        match_kind = h_kind
                        break
                if hero is None and not card_unpicked.get(f"{side}_card_{idx}", False):
                    # Active-pick card expansion can shift vertical labels slightly right past 24% width (T-0177).
                    card_v = card_crops[f"{side}_card_{idx}"]
                    ch_v, cw_v = card_v.shape[:2]
                    wide_w = max(8, int(cw_v * 0.38))
                    wide_strip = card_v[int(ch_v * 0.02) : int(ch_v * 0.78), :][:, :wide_w]
                    if side == "red" and profile.draft_red_label == "right":
                        wide_strip = card_v[int(ch_v * 0.02) : int(ch_v * 0.78), cw_v - wide_w :]
                    wide_rot = cv2.rotate(wide_strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    wide_boxes = vision.read_crops_parallel(
                        {"wide": wide_rot}, max_workers=1, upscale=3.0
                    ).get("wide", ())
                    for hb in wide_boxes:
                        h_name, h_kind, h_mult = resolver.resolve_with_kind(
                            hb.text.strip(),
                            allow_fuzzy=True,
                            allow_prefix=False,
                        )
                        if h_name is not None:
                            hero = h_name
                            hero_conf = round(hb.confidence * h_mult, 4)
                            match_kind = h_kind
                            break
                ign = None
                ign_conf = None
                footer_boxes = [
                    b
                    for b in ocr_results.get(f"{side}_footer_{idx}", ())
                    if b.text.strip() and any(ch.isalpha() for ch in b.text)
                ]
                if footer_boxes:
                    best_ib = max(footer_boxes, key=lambda b: (len(b.text.strip()), b.confidence, b.text.strip()))
                    ign = best_ib.text.strip()
                    ign_conf = round(best_ib.confidence, 4)
            else:
                ign, ign_conf, hero, hero_conf, match_kind = parse_card_ocr_boxes(
                    ocr_results.get(f"{side}_footer_{idx}", ()),
                    resolver,
                )
                for hb in ocr_results.get(f"{side}_hero_{idx}", ()):
                    h_name, h_kind, h_mult = resolver.resolve_with_kind(
                        hb.text.strip(), allow_fuzzy=True, allow_prefix=False
                    )
                    if h_name is not None:
                        hero, hero_conf, match_kind = h_name, round(hb.confidence * h_mult, 4), h_kind
                        break
            if hero is None:
                card = card_crops[f"{side}_card_{idx}"]
                portrait = card[: int(card.shape[0] * 0.78), :]
                # Skip portrait splash matching on bright-white unpicked / player-cam cards (T-0169).
                hsv_p = cv2.cvtColor(portrait, cv2.COLOR_BGR2HSV) if portrait.size > 0 else None
                white_frac = (
                    float(((hsv_p[:, :, 1] < 30) & (hsv_p[:, :, 2] > 215)).mean())
                    if hsv_p is not None
                    else 0.0
                )
                if hero_classifier is not None:
                    c_hero, c_conf = hero_classifier(portrait)
                    resolved_c = resolver.resolve(c_hero, allow_fuzzy=False, allow_prefix=False)
                    if resolved_c is not None:
                        hero, hero_conf, match_kind = resolved_c, round(float(c_conf), 4), "classifier"
                elif matcher is not None and white_frac < 0.30:
                    m_hero, m_conf = matcher.match_splash(portrait, scales=(20, 28, 38, 48, 58))
                    if m_hero is not None and m_conf >= (profile.draft_pick_min_score or 0.0):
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
                if hasattr(matcher, "match_ban"):
                    m_hero, m_conf = matcher.match_ban(b_crop)
                    if profile.draft_ban_min_score is not None and m_conf < profile.draft_ban_min_score:
                        m_hero = None
                else:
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


def drop_unconfirmed_names(
    draft: DraftResult,
    name_crops: Sequence[np.ndarray],
    read_line: Callable[[np.ndarray], Tuple[Optional[str], float]],
) -> DraftResult:
    """Leave out player names Vision isn't sure of, unless a second reader sees about the same (T-0342).

    Vision turns some short names upside down: STOWM comes back as WMOIS. `name_crops` holds the ten name bands,
    blue first.
    """
    from draftvision.hud_slots import ign_similarity

    slots: List[DraftSlot] = []
    for slot, crop in zip((*draft.blue_picks, *draft.red_picks), name_crops, strict=True):
        if slot.ign is not None and (slot.ign_confidence or 0.0) < 0.6:
            if ign_similarity(slot.ign, read_line(crop)[0] or "") < 0.6:
                slot = replace(slot, ign=None, ign_confidence=None)
        slots.append(slot)
    return replace(draft, blue_picks=slots[:5], red_picks=slots[5:])


def names_enough_players(draft: DraftResult) -> bool:
    """A draft screen prints ten names; a wipe or an advert in the same colours prints next to none (T-0342)."""
    return sum(slot.ign is not None for slot in (*draft.blue_picks, *draft.red_picks)) >= 3


def fill_draft_portraits(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    resolver: HeroResolver,
    draft_result: DraftResult,
    matcher: PortraitTemplateMatcher,
    *,
    ban_min_score: float = 0.58,
    ban_min_margin: float = 0.04,
) -> DraftResult:
    """Fill missing pick heroes (via splash matching) and bans on an existing OCR-only DraftResult (T-0177)."""
    h, w = frame_bgr.shape[:2]
    is_bottom_dock = profile.draft_layout == "bottom_dock"
    picks_by_side: Dict[str, List[DraftSlot]] = {
        "blue": list(draft_result.blue_picks),
        "red": list(draft_result.red_picks),
    }
    for side in ("blue", "red"):
        x1, y1, x2, y2 = profile.get("draft", f"{side}_picks").to_pixels(w, h)
        panel = frame_bgr[y1:y2, x1:x2]
        cards = _split_horizontal(panel, 5) if is_bottom_dock else _split_vertical(panel, 5)
        for idx, slot in enumerate(picks_by_side[side]):
            if slot.hero is not None or idx >= len(cards):
                continue
            card = cards[idx]
            portrait = card[: int(card.shape[0] * 0.78), :]
            hsv_p = cv2.cvtColor(portrait, cv2.COLOR_BGR2HSV) if portrait.size > 0 else None
            white_frac = (
                float(((hsv_p[:, :, 1] < 30) & (hsv_p[:, :, 2] > 215)).mean())
                if hsv_p is not None
                else 0.0
            )
            if white_frac < 0.30:
                m_hero, m_conf = matcher.match_splash(portrait, scales=(20, 28, 38, 48, 58))
                if m_hero is not None and m_conf >= (profile.draft_pick_min_score or 0.0):
                    picks_by_side[side][idx] = DraftSlot(
                        side=slot.side,
                        slot=slot.slot,
                        ign=slot.ign,
                        hero=m_hero,
                        ign_confidence=slot.ign_confidence,
                        hero_confidence=m_conf,
                        hero_match_kind="portrait_ncc",
                    )

    bans_by_side: Dict[str, List[Optional[str]]] = {
        "blue": list(draft_result.blue_bans),
        "red": list(draft_result.red_bans),
    }
    ban_confs_by_side: Dict[str, List[Optional[float]]] = {
        "blue": list(draft_result.blue_ban_confidences) if draft_result.blue_ban_confidences else [None] * 5,
        "red": list(draft_result.red_ban_confidences) if draft_result.red_ban_confidences else [None] * 5,
    }
    for side in ("blue", "red"):
        x1, y1, x2, y2 = profile.get("draft", f"{side}_bans").to_pixels(w, h)
        ban_strip = frame_bgr[y1:y2, x1:x2]
        for idx, b_crop in enumerate(_split_horizontal(ban_strip, 5)):
            if bans_by_side[side][idx] is not None:
                continue
            if hasattr(matcher, "match_ban"):
                m_hero, m_conf = matcher.match_ban(b_crop)
                if profile.draft_ban_min_score is not None and m_conf < profile.draft_ban_min_score:
                    m_hero = None
            else:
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
        blue_team=draft_result.blue_team,
        red_team=draft_result.red_team,
        blue_picks=picks_by_side["blue"],
        red_picks=picks_by_side["red"],
        blue_bans=bans_by_side["blue"],
        red_bans=bans_by_side["red"],
        fp_picks=fps.fp_picks,
        fp_full=fps.fp_full,
        fp_unordered=fps.fp_unordered,
        blue_ban_confidences=ban_confs_by_side["blue"],
        red_ban_confidences=ban_confs_by_side["red"],
        blue_team_confidence=draft_result.blue_team_confidence,
        red_team_confidence=draft_result.red_team_confidence,
    )


def _names_of_last_card_order(
    ordered: Sequence[Tuple[float, DraftResult]],
) -> Dict[Tuple[str, int], List[Tuple[str, float]]]:
    """Collect name reads per card, only since the names last changed places (T-0342).

    Broadcasts move a player's name to the card of the hero they will play, so a name seen earlier on another card
    says nothing about who holds that card at the end.
    """
    from draftvision.hud_slots import ign_similarity

    reads: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
    for side in ("blue", "red"):
        for _, dr in reversed(ordered):
            slots = dr.blue_picks if side == "blue" else dr.red_picks
            frame = [(s.slot, s.ign.strip(), float(s.ign_confidence or 0.0)) for s in slots if s.ign and s.ign.strip()]
            cards = {
                name: {c for c in range(5) if any(ign_similarity(name, t) >= 0.85 for t, _ in reads.get((side, c), ()))}
                for _, name, _ in frame
            }
            if any(cards[name] and idx not in cards[name] for idx, name, _ in frame):
                break
            for idx, name, conf in frame:
                reads.setdefault((side, idx), []).insert(0, (name, conf))
    return reads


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
    - Player IGNs are voted to one canonical spelling per slot across the sequence (T-0136 gap).
    """
    from draftvision.hud_slots import ign_similarity as _ign_sim

    if not draft_frames:
        raise ValueError("draft_frames must not be empty")

    ordered = sorted(draft_frames, key=lambda item: item[0])
    bt_reads: List[Tuple[str, float]] = []
    rt_reads: List[Tuple[str, float]] = []

    ign_best: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float]]] = {}
    ign_reads = _names_of_last_card_order(ordered)
    hero_best: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float], Optional[str], float]] = {}
    ban_best: Dict[Tuple[str, int], Tuple[Optional[str], Optional[float]]] = {}

    # Pre-count per-slot and per-side hero support so a single moderate (~0.80) portrait_ncc
    # misread cannot populate an unsure slot or overwrite a confirmed hero (T-0169).
    n_frames = len(ordered)
    slot_hero_count: Dict[Tuple[str, int, str], int] = {}
    slot_hero_has_text: Dict[Tuple[str, int, str], bool] = {}
    side_confirmed_heroes: Dict[str, set[str]] = {"blue": set(), "red": set()}
    side_hero_count: Dict[Tuple[str, str], int] = {}
    for _, dr in ordered:
        for slot in (*dr.blue_picks, *dr.red_picks):
            if slot.hero is None:
                continue
            sk = (slot.side, slot.slot, slot.hero)
            slot_hero_count[sk] = slot_hero_count.get(sk, 0) + 1
            side_hero_count[(slot.side, slot.hero)] = side_hero_count.get((slot.side, slot.hero), 0) + 1
            if slot.hero_match_kind != "portrait_ncc":
                slot_hero_has_text[sk] = True
                side_confirmed_heroes[slot.side].add(slot.hero)
    for (sd, h_name), cnt in side_hero_count.items():
        if cnt >= 2:
            side_confirmed_heroes[sd].add(h_name)

    # Identify the latest settled draft frame (>= 6 picked heroes) so a genuine final-pick hero
    # appearing on only 1 sparse frame at the end of a completed draft is kept on an empty slot (T-0177).
    settled_ts = [
        ts_f
        for ts_f, dr_f in ordered
        if sum(1 for s in (*dr_f.blue_picks, *dr_f.red_picks) if s.hero is not None) >= 6
    ]
    last_settled_ts = max(settled_ts) if settled_ts else None

    for ts, dr in ordered:
        if dr.blue_team is not None and dr.blue_team.strip():
            bt_reads.append((dr.blue_team.strip(), float(dr.blue_team_confidence or 0.0)))
        if dr.red_team is not None and dr.red_team.strip():
            rt_reads.append((dr.red_team.strip(), float(dr.red_team_confidence or 0.0)))

        for slot in (*dr.blue_picks, *dr.red_picks):
            key = (slot.side, slot.slot)
            if slot.hero is not None:
                cur_h, cur_hc, cur_mk, cur_ts = hero_best.get(key, (None, None, None, -1.0))
                new_hc = slot.hero_confidence or 0.0
                sk = (slot.side, slot.slot, slot.hero)
                is_settled_final_empty = (
                    cur_h is None
                    and last_settled_ts is not None
                    and ts == last_settled_ts
                    and new_hc >= 0.82
                )
                is_single_weak_portrait = (
                    slot.hero_match_kind == "portrait_ncc"
                    and slot_hero_count.get(sk, 0) < 2
                    and not slot_hero_has_text.get(sk, False)
                    and new_hc < 0.86
                    and not is_settled_final_empty
                    and slot.hero not in side_confirmed_heroes[slot.side]
                )
                if n_frames >= 4 and is_single_weak_portrait:
                    continue
                if cur_h is None:
                    hero_best[key] = (slot.hero, slot.hero_confidence, slot.hero_match_kind, ts)
                elif slot.hero == cur_h:
                    best_hc = slot.hero_confidence if new_hc >= (cur_hc or -1.0) else cur_hc
                    best_mk = slot.hero_match_kind if new_hc >= (cur_hc or -1.0) else cur_mk
                    hero_best[key] = (slot.hero, best_hc, best_mk, max(cur_ts, ts))
                else:
                    # Hero changed across frames: allow a confident post-swap frame to override,
                    # but never let an unconfirmed single-frame moderate portrait_ncc overwrite a hero (T-0169).
                    if is_single_weak_portrait:
                        continue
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
        for _h, occ in by_hero.items():
            if len(occ) <= 1:
                continue
            max_ts = max(t for _, t in occ)
            newest = [idx for idx, t in occ if t == max_ts]
            if len(newest) == 1:
                for idx, t in occ:
                    if t < max_ts:
                        hero_best.pop((side, idx), None)

    # One canonical spelling per player: keep every read across frames, cluster
    # lookalike spellings, and pick the most frequent cluster and spelling (T-0146).
    for key, reads in ign_reads.items():
        if not reads:
            continue
        # A short lowercase fragment (hero-label overflow like 'usa') never outvotes a full IGN.
        full = [
            (t, c)
            for t, c in reads
            if len(re.sub(r"[^A-Za-z0-9]", "", t)) >= 4 or not t.strip().islower()
        ]
        candidates = full if full else reads
        clusters: List[List[Tuple[str, float]]] = []
        for text, conf in candidates:
            target = next(
                (c for c in clusters if any(_ign_sim(text, m[0]) >= 0.85 for m in c)),
                None,
            )
            if target is None:
                clusters.append([(text, conf)])
            else:
                target.append((text, conf))
        best_cluster = max(
            clusters,
            key=lambda c: (
                len(c),
                sum(x[1] for x in c),
                max(x[1] for x in c),
            ),
        )
        by_spelling: Dict[str, List[float]] = {}
        for text, conf in best_cluster:
            by_spelling.setdefault(text, []).append(conf)
        canon_text, canon_confs = max(
            by_spelling.items(),
            key=lambda kv: (len(kv[1]), sum(kv[1]), max(kv[1])),
        )
        canon_conf = max(canon_confs)
        ign_best[key] = (canon_text, round(canon_conf, 4) if canon_conf else None)

    def _vote_team_name(reads: List[Tuple[str, float]]) -> Tuple[Optional[str], Optional[float]]:
        """Vote team names across frames, preferring clean tokens that repeat over transient logo noise (T-0144)."""
        if not reads:
            return (None, None)

        def _is_noisy(name: str) -> bool:
            toks = name.split()
            return len(toks) >= 2 and any(
                re.match(r"^(?:[a-z]+\d+|\d+[a-z]+)$", tok) and any(ch.islower() for ch in tok)
                for tok in toks
            )

        clean = [(t, c) for t, c in reads if not _is_noisy(t)]
        pool = clean if clean else reads

        # Count how many frames each token appears in so transient logo noise (e.g. 'COU AE' vs 'AE')
        # does not beat the consistent team name even when read with slightly higher single-frame confidence.
        tok_frames: Dict[str, int] = {}
        for t, _ in pool:
            for tok in set(t.upper().split()):
                tok_frames[tok] = tok_frames.get(tok, 0) + 1
        max_tok_support = max(tok_frames.values()) if tok_frames else 1

        by_norm: Dict[str, List[Tuple[str, float]]] = {}
        for t, c in pool:
            by_norm.setdefault(t.upper(), []).append((t, c))

        def _group_rank(item: Tuple[str, List[Tuple[str, float]]]) -> Tuple[int, int, int, float, float]:
            norm_name, grp = item
            toks = norm_name.split()
            all_consistent = int(all(tok_frames.get(tok, 0) == max_tok_support for tok in toks))
            min_sup = min(tok_frames.get(tok, 0) for tok in toks) if toks else 0
            return (
                all_consistent,
                len(grp),
                min_sup,
                max(c for _, c in grp),
                sum(c for _, c in grp),
            )

        _, best_group = max(by_norm.items(), key=_group_rank)
        winner = max(best_group, key=lambda x: (sum(1 for y in best_group if y[0] == x[0]), x[1]))
        # When OCR never exceeds low confidence (<= 0.55) AND frames disagree across multiple distinct
        # spellings (e.g. 'VXQ' vs 'VXO' at 0.3/0.5), leave team name NULL rather than guessing (T-0177).
        if len(by_norm) >= 2 and max(c for _, c in best_group) <= 0.55:
            return (None, None)
        return (winner[0], round(winner[1], 4) if winner[1] else None)

    best_bt, best_bt_c = _vote_team_name(bt_reads)
    best_rt, best_rt_c = _vote_team_name(rt_reads)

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


def parse_lineup_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    resolver: HeroResolver,
    *,
    matcher: Optional[PortraitTemplateMatcher] = None,
    vision_engine: Optional[AppleVisionEngine] = None,
    blue_draft_pool: Optional[Sequence[str]] = None,
    red_draft_pool: Optional[Sequence[str]] = None,
) -> DraftResult:
    """Parse a 10-card post-swap pre-game line-up screen (e.g. M6 m6_345s) for final heroes."""
    lineup = profile.groups.get("lineup") or {}
    if "blue_cards" not in lineup or "red_cards" not in lineup:
        raise ValueError(f"Profile {profile.name} defines no lineup ROI group")
    h, w = frame_bgr.shape[:2]
    vision = vision_engine or AppleVisionEngine(recognition_level="accurate", unit="line")

    crops: Dict[str, np.ndarray] = {}
    for key in ("blue_team_name", "red_team_name"):
        if key in lineup:
            x1, y1, x2, y2 = lineup[key].to_pixels(w, h)
            crops[key] = frame_bgr[y1:y2, x1:x2]

    portrait_crops: Dict[str, List[np.ndarray]] = {"blue": [], "red": []}
    for side in ("blue", "red"):
        x1, y1, x2, y2 = lineup[f"{side}_cards"].to_pixels(w, h)
        panel = frame_bgr[y1:y2, x1:x2]
        for idx, card in enumerate(_split_horizontal(panel, 5)):
            ch = card.shape[0]
            # Upper ~45% is hero splash art; lower ~12% is player IGN text.
            portrait_crops[side].append(card[: int(ch * 0.45), :])
            crops[f"{side}_ign_{idx}"] = card[int(ch * 0.88) :, :]

    ocr_map = vision.read_crops_parallel(crops, max_workers=4, upscale=2.0)

    def _clean_team(boxes: Sequence[OCRBox]) -> Tuple[Optional[str], Optional[float]]:
        valid = [
            b
            for b in boxes
            if b.text.strip() and any(ch.isalpha() for ch in b.text) and all(ord(ch) < 128 for ch in b.text)
        ]
        if not valid:
            return (None, None)
        return (" ".join(b.text.strip() for b in valid), round(min(b.confidence for b in valid), 4))

    blue_team, blue_team_conf = _clean_team(ocr_map.get("blue_team_name", ()))
    red_team, red_team_conf = _clean_team(ocr_map.get("red_team_name", ()))

    # The printed IGN band is one typeset block: ASCII glyphs, complete boxes (a box clipped by
    # the card edge is a bleed from the neighbour, not a name), and one dominant letter case.
    # Readings outside that typeset (Cyrillic hallucinations, '-Daxx' edge bleeds, title-case
    # fabrications among capitals) are not the printed name and stay unreadable.
    ign_boxes_by_card: Dict[Tuple[str, int], List[OCRBox]] = {}
    for side in ("blue", "red"):
        for idx in range(5):
            crop = crops[f"{side}_ign_{idx}"]
            cw = float(crop.shape[1])
            ign_boxes_by_card[(side, idx)] = [
                b
                for b in ocr_map.get(f"{side}_ign_{idx}", ())
                if b.text.strip()
                and any(ch.isalpha() for ch in b.text)
                and all(ord(ch) < 128 for ch in b.text)
                and b.bbox[0] > 1.0
                and b.bbox[0] + b.bbox[2] < cw - 1.0
            ]

    def _upper_case(text: str) -> bool:
        return all(ch.isupper() for ch in text if ch.isalpha())

    upper_n = sum(1 for bs in ign_boxes_by_card.values() for b in bs if _upper_case(b.text))
    mixed_n = sum(1 for bs in ign_boxes_by_card.values() for b in bs if not _upper_case(b.text))
    if upper_n != mixed_n:
        keep_upper = upper_n > mixed_n
        for card_key, bs in ign_boxes_by_card.items():
            ign_boxes_by_card[card_key] = [b for b in bs if _upper_case(b.text) == keep_upper]

    picks_by_side: Dict[str, List[DraftSlot]] = {"blue": [], "red": []}
    for side, pool in (("blue", blue_draft_pool), ("red", red_draft_pool)):
        matched_heroes: List[Tuple[Optional[str], Optional[float]]] = (
            matcher.match_team_splashes(portrait_crops[side], candidate_heroes=pool, scales=(46, 58, 70, 82))
            if matcher is not None
            else [(None, None)] * 5
        )
        for idx in range(5):
            ign_boxes = ign_boxes_by_card[(side, idx)]
            ign = None
            ign_conf = None
            if ign_boxes:
                best_b = max(ign_boxes, key=lambda b: (len(b.text.strip()), b.confidence, b.text.strip()))
                ign = best_b.text.strip()
                ign_conf = round(best_b.confidence, 4)
            hero, hero_conf = matched_heroes[idx]
            if hero_conf is None:
                hero = None
            picks_by_side[side].append(
                DraftSlot(
                    side=side,
                    slot=idx,
                    ign=ign,
                    hero=hero,
                    ign_confidence=ign_conf,
                    hero_confidence=hero_conf,
                    hero_match_kind="lineup_portrait" if hero is not None else None,
                )
            )

    _null_colliding_picks(picks_by_side)
    fps = draft_fingerprints(
        [s.hero for s in picks_by_side["blue"]],
        [s.hero for s in picks_by_side["red"]],
        resolver=resolver,
    )
    return DraftResult(
        blue_team=blue_team,
        red_team=red_team,
        blue_picks=picks_by_side["blue"],
        red_picks=picks_by_side["red"],
        blue_bans=[None] * 5,
        red_bans=[None] * 5,
        fp_picks=fps.fp_picks,
        fp_full=fps.fp_full,
        fp_unordered=fps.fp_unordered,
        blue_team_confidence=blue_team_conf,
        red_team_confidence=red_team_conf,
    )


def save_draft_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    draft: DraftResult,
    *,
    vod_time_s: float,
    profile_name: Optional[str] = None,
    source_url: Optional[str] = None,
    heroes_are_final: bool = False,
) -> None:
    """Persist Draft OCR output idempotently (T-0133: keeps draft_hero apart from final played hero).

    By default (`heroes_are_final=False`), draft-card picks are persisted in `vod_players.draft_hero`
    and `vod_events(DRAFT_PICK)` while `vod_players.hero` remains `NULL` until confirmed post-swap
    (via line-up screen, HUD portrait matching, or post-game results). Set `heroes_are_final=True`
    only for post-swap final line-up screens.
    """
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

    rank_new = (
        "CASE excluded.ign_source WHEN 'lineup' THEN 1 WHEN 'draft' THEN 3 "
        "WHEN 'hud' THEN 3 WHEN 'postgame' THEN 3 ELSE 2 END"
    )
    rank_old = rank_new.replace("excluded.", "vod_players.")
    ign_wins = (
        f"excluded.ign IS NOT NULL AND (vod_players.ign IS NULL OR {rank_new} > {rank_old} "
        f"OR ({rank_new} = {rank_old} "
        "AND COALESCE(excluded.ign_confidence, -1.0) >= COALESCE(vod_players.ign_confidence, -1.0)))"
    )
    for slot in (*draft.blue_picks, *draft.red_picks):
        played_hero = slot.hero if heroes_are_final else None
        played_conf = slot.hero_confidence if heroes_are_final else None
        ign_source = "lineup" if heroes_are_final else "draft"
        conn.execute(
            f"""
            INSERT INTO vod_players (
                match_id, side, slot, ign, ign_source, draft_hero, draft_hero_confidence,
                hero, hero_confidence, ign_confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_id, side, slot) DO UPDATE SET
                ign=CASE WHEN {ign_wins} THEN excluded.ign ELSE vod_players.ign END,
                ign_source=CASE WHEN {ign_wins} THEN excluded.ign_source ELSE vod_players.ign_source END,
                ign_confidence=CASE WHEN {ign_wins} THEN excluded.ign_confidence ELSE vod_players.ign_confidence END,
                draft_hero=CASE
                    WHEN excluded.draft_hero IS NOT NULL AND (
                        vod_players.draft_hero IS NULL
                        OR COALESCE(excluded.draft_hero_confidence, -1.0) >= COALESCE(vod_players.draft_hero_confidence, -1.0)
                    ) THEN excluded.draft_hero
                    ELSE vod_players.draft_hero
                END,
                draft_hero_confidence=CASE
                    WHEN excluded.draft_hero IS NOT NULL AND (
                        vod_players.draft_hero IS NULL
                        OR COALESCE(excluded.draft_hero_confidence, -1.0) >= COALESCE(vod_players.draft_hero_confidence, -1.0)
                    ) THEN excluded.draft_hero_confidence
                    ELSE vod_players.draft_hero_confidence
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
            (
                match_id,
                slot.side,
                slot.slot,
                slot.ign,
                ign_source,
                slot.hero,
                slot.hero_confidence,
                played_hero,
                played_conf,
                slot.ign_confidence,
            ),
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
    for col, conf_col in (("draft_hero", "draft_hero_confidence"), ("hero", "hero_confidence")):
        pick_rows = conn.execute(
            f"SELECT side, slot, {col} FROM vod_players WHERE match_id = ? AND {col} IS NOT NULL",
            (match_id,),
        ).fetchall()
        pick_counts: Dict[str, int] = {}
        for _, _, hero in pick_rows:
            pick_counts[hero] = pick_counts.get(hero, 0) + 1
        dup_picks = {h for h, c in pick_counts.items() if c > 1}
        if dup_picks:
            for dup_h in dup_picks:
                conn.execute(
                    f"UPDATE vod_players SET {col} = NULL, {conf_col} = NULL WHERE match_id = ? AND {col} = ?",
                    (match_id, dup_h),
                )
                if col == "draft_hero":
                    conn.execute(
                        "DELETE FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_PICK' AND actor_hero = ?",
                        (match_id, dup_h),
                    )

    final_pick_rows = conn.execute(
        "SELECT side, slot, COALESCE(hero, draft_hero) FROM vod_players WHERE match_id = ? ORDER BY side, slot",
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


def save_lineup_to_db(
    conn: sqlite3.Connection,
    match_id: str,
    lineup: DraftResult,
    *,
    vod_time_s: float,
    profile_name: Optional[str] = None,
    source_url: Optional[str] = None,
) -> int:
    """Persist post-swap line-up heroes onto `vod_players.hero` matched by IGN (or by slot if empty)."""
    from draftvision.hud_slots import ign_similarity

    existing = conn.execute(
        "SELECT side, slot, ign FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    if not existing:
        save_draft_to_db(
            conn,
            match_id,
            lineup,
            vod_time_s=vod_time_s,
            profile_name=profile_name,
            source_url=source_url,
            heroes_are_final=True,
        )
        return sum(1 for s in (*lineup.blue_picks, *lineup.red_picks) if s.hero is not None)

    by_side: Dict[str, List[Tuple[int, Optional[str]]]] = {"blue": [], "red": []}
    for side, slot_idx, ign in existing:
        by_side[side].append((int(slot_idx), ign))

    updated = 0
    for side, cards in (("blue", lineup.blue_picks), ("red", lineup.red_picks)):
        used_slots: set[int] = set()
        for card in cards:
            if card.hero is None or card.hero_confidence is None:
                continue
            target_slot: Optional[int] = None
            if card.ign:
                best_sim = 0.0
                best_slot: Optional[int] = None
                for slot_idx, p_ign in by_side[side]:
                    if slot_idx in used_slots or not p_ign:
                        continue
                    sim = ign_similarity(card.ign, p_ign)
                    if sim > best_sim:
                        best_sim = sim
                        best_slot = slot_idx
                if best_slot is not None and best_sim >= 0.72:
                    target_slot = best_slot
            if target_slot is None and card.slot not in used_slots:
                target_slot = card.slot
            if target_slot is None:
                continue
            used_slots.add(target_slot)
            cur = conn.execute(
                """
                UPDATE vod_players
                SET hero = ?, hero_confidence = ?
                WHERE match_id = ? AND side = ? AND slot = ?
                """,
                (card.hero, card.hero_confidence, match_id, side, target_slot),
            )
            updated += cur.rowcount

    # Recompute fingerprints from final heroes (falling back to draft_hero per slot).
    rows = conn.execute(
        "SELECT side, slot, COALESCE(hero, draft_hero) FROM vod_players WHERE match_id = ? ORDER BY side, slot",
        (match_id,),
    ).fetchall()
    b_p: List[Optional[str]] = [None] * 5
    r_p: List[Optional[str]] = [None] * 5
    for side, slot_idx, h in rows:
        if side == "blue" and 0 <= slot_idx < 5:
            b_p[slot_idx] = h
        elif side == "red" and 0 <= slot_idx < 5:
            r_p[slot_idx] = h
    ban_rows = conn.execute(
        "SELECT side, actor_slot, actor_hero FROM vod_events WHERE match_id = ? AND event_type = 'DRAFT_BAN'",
        (match_id,),
    ).fetchall()
    b_b: List[Optional[str]] = [None] * 5
    r_b: List[Optional[str]] = [None] * 5
    for side, slot_idx, h in ban_rows:
        if slot_idx is not None and 0 <= slot_idx < 5:
            if side == "blue":
                b_b[slot_idx] = h
            elif side == "red":
                r_b[slot_idx] = h
    fps = draft_fingerprints(b_p, r_p, b_b, r_b)
    if fps.fp_picks or fps.fp_unordered:
        conn.execute(
            """
            UPDATE vod_matches
            SET fp_picks = COALESCE(?, fp_picks),
                fp_full = COALESCE(?, fp_full),
                fp_unordered = COALESCE(?, fp_unordered)
            WHERE match_id = ?
            """,
            (fps.fp_picks, fps.fp_full, fps.fp_unordered, match_id),
        )
    conn.commit()
    return updated


def read_top_bar_team_tags(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    *,
    vision_engine: object,
) -> Tuple[Optional[Tuple[str, float]], Optional[Tuple[str, float]]]:
    """Read team tags from in-game `top_bar.blue_team_tag` / `red_team_tag` ROIs when configured (T-0248)."""
    tb = profile.groups.get("top_bar") or {}
    if "blue_team_tag" not in tb or "red_team_tag" not in tb:
        return (None, None)
    h, w = frame_bgr.shape[:2]
    crops: Dict[str, np.ndarray] = {}
    for key in ("blue_team_tag", "red_team_tag"):
        x1, y1, x2, y2 = tb[key].to_pixels(w, h)
        crops[key] = frame_bgr[y1:y2, x1:x2]
    res: Dict[str, Sequence[OCRBox]] = vision_engine.read_crops_parallel(  # type: ignore[attr-defined]
        crops, max_workers=2, upscale=3.0
    )

    def _clean(boxes: Sequence[OCRBox]) -> Optional[Tuple[str, float]]:
        ascii_boxes = [b for b in boxes if b.text.strip() and b.text.strip().isascii()]
        if not ascii_boxes:
            return None
        tag, conf = _select_draft_team_from_boxes(ascii_boxes)
        if not tag or conf is None:
            return None
        return (tag, conf)

    return (_clean(res.get("blue_team_tag", ())), _clean(res.get("red_team_tag", ())))


def is_concise_team_tag(text: Optional[str]) -> bool:
    """Return True iff `text` is a concise single-token broadcast team tag (2..6 alnum chars, no spaces)."""
    if not text:
        return False
    s = text.strip()
    return " " not in s and 2 <= len(s) <= 6 and s.isalnum()


def team_from_top_bar_alone(
    reads: Sequence[Tuple[str, float]],
) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    """Return `(tag, printed name, confidence)` when at least 3 frames, and most of them, print the same team (T-0331)."""
    groups: Dict[str, List[Tuple[str, float]]] = {}
    for text, conf in reads:
        groups.setdefault(text.strip().upper(), []).append((text.strip(), conf))
    best = max(groups.values(), key=len, default=[])
    if len(best) < 3 or 2 * len(best) <= len(reads):
        return (None, None, None)
    text, conf = best[0][0], round(sum(c for _, c in best) / len(best), 4)
    return (text, None, conf) if is_concise_team_tag(text) else (None, text, conf)


def reconcile_team_identity(
    draft_tag: Optional[str],
    draft_conf: Optional[float],
    other_screen_tags: Sequence[Tuple[str, str, Optional[float]]],
    *,
    known_teams: Optional[Iterable[str]] = None,
    known_tags_by_team: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    """Confirm team identity across screens or a data-built competition list, separating tag from full printed name (T-0248, T-0275).

    Returns `(team_tag, printed_team_name, confidence)`:
    - `team_tag` ONLY ever holds a concise broadcast tag (2..6 alnum chars, no spaces) read from a screen
      or explicitly provided by the data-built competition list (`known_tags_by_team` / concise `known_teams`
      entry) — never a multi-word full org name and never a guessed acronym.
    - `printed_team_name` holds a confirmed longer/multi-word printed team name (e.g. from the results screen
      when no draft screen exists), kept in its own column so `blue_team`/`red_team` store one consistent form.
    - Contradictions or unconfirmed readings return `(None, None, None)`.
    """
    from draftvision.bridge import strict_tag_matches_team

    all_reads: List[Tuple[str, str, Optional[float]]] = []
    if draft_tag and draft_tag.strip():
        all_reads.append(("draft", draft_tag.strip(), draft_conf))
    for src, tag, conf in other_screen_tags:
        if tag and tag.strip():
            all_reads.append((src, tag.strip(), conf))
    if not all_reads:
        return (None, None, None)

    src_rank = {"draft": 4, "top_bar": 3, "lineup": 2, "postgame": 1}
    known_list = [k.strip() for k in (known_teams or ()) if k and k.strip()]
    norm_tag_map: Dict[str, str] = {}
    if known_tags_by_team:
        for k_name, k_tag in known_tags_by_team.items():
            if k_name and k_name.strip() and is_concise_team_tag(k_tag):
                norm_tag_map[k_name.strip().upper()] = k_tag.strip()

    def _agree(a: str, b: str) -> bool:
        return strict_tag_matches_team(a, b) or strict_tag_matches_team(b, a)

    def _resolve_from_group(
        group: List[Tuple[str, str, Optional[float]]],
        matched_known: Optional[Iterable[str]] = None,
    ) -> Tuple[Optional[str], Optional[str], Optional[float]]:
        best_per_src_tag: Dict[Tuple[str, str], Tuple[str, str, Optional[float]]] = {}
        for src, tag, conf in group:
            k = (src, tag.upper())
            prev = best_per_src_tag.get(k)
            if prev is None or float(conf or 0.0) > float(prev[2] or 0.0):
                best_per_src_tag[k] = (src, tag, conf)
        dedup = list(best_per_src_tag.values())

        def _cand_key(item: Tuple[str, str, Optional[float]]) -> Tuple[int, int, int, int, float, int]:
            src, tag, conf = item
            is_tag = 1 if is_concise_team_tag(tag) else 0
            strict_covers = sum(1 for _, other_t, _ in dedup if strict_tag_matches_team(tag, other_t))
            exact_sources = len({s for s, t, _ in dedup if t.upper() == tag.upper()})
            return (
                is_tag,
                strict_covers,
                exact_sources,
                src_rank.get(src, 0),
                float(conf or 0.0),
                -len(tag),
            )

        concise_reads = [it for it in dedup if is_concise_team_tag(it[1])]
        full_reads = [it for it in dedup if not is_concise_team_tag(it[1])]

        chosen_name: Optional[str] = None
        chosen_name_conf: Optional[float] = None
        if full_reads:
            _, fn, fc = max(
                full_reads,
                key=lambda it: (
                    len({s for s, t, _ in full_reads if t.upper() == it[1].upper()}),
                    float(it[2] or 0.0),
                    src_rank.get(it[0], 0),
                ),
            )
            chosen_name = fn
            chosen_name_conf = round(float(fc), 4) if fc is not None else None

        if concise_reads:
            _, best_tag, best_conf = max(concise_reads, key=_cand_key)
            return (
                best_tag,
                chosen_name,
                round(float(best_conf), 4) if best_conf is not None else chosen_name_conf,
            )

        # No screen read a concise tag (only full printed team name). Check if the data-built
        # competition team list explicitly provides a unique concise tag for this team; NEVER guess.
        data_tags: set[str] = set()
        candidates_known = list(matched_known) if matched_known is not None else known_list
        if chosen_name is not None:
            mapped_direct = norm_tag_map.get(chosen_name.strip().upper())
            if mapped_direct:
                data_tags.add(mapped_direct)
            for kt in candidates_known:
                if strict_tag_matches_team(chosen_name, kt):
                    mapped_kt = norm_tag_map.get(kt.strip().upper())
                    if mapped_kt:
                        data_tags.add(mapped_kt)
                    elif is_concise_team_tag(kt):
                        data_tags.add(kt.strip())
        if len(data_tags) == 1:
            return (next(iter(data_tags)), chosen_name, chosen_name_conf)
        return (None, chosen_name, chosen_name_conf)

    if known_list:
        valid_with_teams: List[Tuple[Tuple[str, str, Optional[float]], frozenset[str]]] = []
        for item in all_reads:
            matched = frozenset(kt for kt in known_list if strict_tag_matches_team(item[1], kt))
            if matched:
                valid_with_teams.append((item, matched))
        if not valid_with_teams:
            return (None, None, None)

        clusters: List[Tuple[List[Tuple[str, str, Optional[float]]], set[str]]] = []
        for item, matched in valid_with_teams:
            placed = False
            for grp, team_set in clusters:
                if (team_set & matched) or any(_agree(item[1], g[1]) for g in grp):
                    grp.append(item)
                    team_set.update(matched)
                    placed = True
                    break
            if not placed:
                clusters.append(([item], set(matched)))

        scored_k = [
            (len({r[0] for r in grp}), max(float(r[2] or 0.0) for r in grp), grp, team_set)
            for grp, team_set in clusters
        ]
        max_src = max(s[0] for s in scored_k)
        top_k = [s for s in scored_k if s[0] == max_src]
        if len(top_k) > 1:
            return (None, None, None)
        return _resolve_from_group(top_k[0][2], matched_known=top_k[0][3])

    # Standalone mode (no external team list): require >= 2 distinct agreeing screens.
    groups_by_idx: List[Tuple[int, List[Tuple[str, str, Optional[float]]]]] = []
    for item in all_reads:
        grp = [r for r in all_reads if _agree(item[1], r[1])]
        n_src = len({r[0] for r in grp})
        if n_src >= 2:
            # If draft read a tag and this agreeing group excludes draft, require >= 0.70 confidence
            # on the non-draft screens so low-confidence lookalike misreads cannot override draft.
            has_draft_in_grp = any(r[0] == "draft" for r in grp)
            if draft_tag and draft_tag.strip() and not has_draft_in_grp:
                by_s: Dict[str, float] = {}
                for s_name, _, s_conf in grp:
                    by_s[s_name] = max(by_s.get(s_name, 0.0), float(s_conf or 0.0))
                if sum(1 for c_val in by_s.values() if c_val >= 0.70) < 2:
                    continue
            groups_by_idx.append((n_src, grp))

    if not groups_by_idx:
        return (None, None, None)

    merged_groups: List[List[Tuple[str, str, Optional[float]]]] = []
    for _, grp in groups_by_idx:
        g_tags = {r[1].upper() for r in grp}
        target = next(
            (mg for mg in merged_groups if any(r[1].upper() in g_tags for r in mg)),
            None,
        )
        if target is None:
            merged_groups.append(list(grp))
        else:
            seen = {(r[0], r[1].upper(), r[2]) for r in target}
            for r in grp:
                k = (r[0], r[1].upper(), r[2])
                if k not in seen:
                    target.append(r)
                    seen.add(k)

    scored = [
        (len({r[0] for r in mg}), any(r[0] == "draft" for r in mg), mg)
        for mg in merged_groups
    ]
    max_src = max(s[0] for s in scored)
    top = [s for s in scored if s[0] == max_src]
    if len(top) > 1:
        with_draft = [s for s in top if s[1]]
        if len(with_draft) == 1:
            return _resolve_from_group(with_draft[0][2])
        return (None, None, None)
    return _resolve_from_group(top[0][2])


def reconcile_team_tag(
    draft_tag: Optional[str],
    draft_conf: Optional[float],
    other_screen_tags: Sequence[Tuple[str, str, Optional[float]]],
    *,
    known_teams: Optional[Iterable[str]] = None,
) -> Tuple[Optional[str], Optional[float]]:
    """Confirm a concise broadcast team tag across independent screens or a competition list; else NULL (T-0248, T-0275)."""
    tag, _printed_name, conf = reconcile_team_identity(
        draft_tag,
        draft_conf,
        other_screen_tags,
        known_teams=known_teams,
    )
    if tag is None:
        return (None, None)
    return (tag, conf)
