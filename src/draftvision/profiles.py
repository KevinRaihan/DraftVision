"""Typed competition/region broadcast layout profiles, inheritance, and auto-detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import yaml

VALID_DRAFT_LAYOUTS = ("bottom_dock", "side_columns")
VALID_DRAFT_CARD_STYLES = ("horizontal_footer", "vertical_hero")
VALID_HUD_LAYOUTS = ("side_strips", "bottom_bar")
VALID_POSTGAME_LAYOUTS = ("standard_table", "mirrored_cards")


@dataclass(frozen=True)
class ROI:
    """Normalized [x, y, w, h] box relative to frame width and height."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.x < 1.0 and 0.0 <= self.y < 1.0):
            raise ValueError(f"ROI origin out of [0, 1): ({self.x}, {self.y})")
        if not (0.0 < self.w <= 1.0 and 0.0 < self.h <= 1.0):
            raise ValueError(f"ROI size out of (0, 1]: ({self.w}, {self.h})")
        if self.x + self.w > 1.0 + 1e-6 or self.y + self.h > 1.0 + 1e-6:
            raise ValueError(
                f"ROI exceeds frame bounds: ({self.x}+{self.w}, {self.y}+{self.h})"
            )

    def to_pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """Convert normalized box to clamped `(x1, y1, x2, y2)` pixel bounds."""
        x1 = max(0, min(width - 1, round(self.x * width)))
        y1 = max(0, min(height - 1, round(self.y * height)))
        x2 = max(x1 + 1, min(width, round((self.x + self.w) * width)))
        y2 = max(y1 + 1, min(height, round((self.y + self.h) * height)))
        return (x1, y1, x2, y2)


@dataclass(frozen=True)
class LayoutProfile:
    name: str
    description: str
    reference_resolution: Tuple[int, int]
    groups: Dict[str, Dict[str, ROI]]
    competition: str = "unknown"
    region: str = "GLOBAL"
    season: str = ""
    draft_layout: str = "side_columns"
    draft_card_style: str = "horizontal_footer"
    hud_layout: str = "side_strips"
    postgame_layout: str = "standard_table"
    postgame_bands: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    postgame_screens: Dict[str, Any] = field(default_factory=dict)
    postgame_items: Dict[str, Any] = field(default_factory=dict)
    postgame_damage: Dict[str, Any] = field(default_factory=dict)
    postgame_mvp: Dict[str, Any] = field(default_factory=dict)
    match_patterns: Tuple[str, ...] = ()
    inherits: Optional[str] = None
    panel_hero_min_score: Optional[float] = None  # a surer match for clients drawn with older portraits (T-0338)
    draft_marks: Tuple[Tuple[float, float, int, int, int], ...] = ()  # x, y, r, g, b: fixed colours of the draft screen (T-0342)
    draft_ign_band: Optional[Tuple[float, float]] = None  # where a card prints the player name, top to bottom (T-0342)
    draft_hero_band: Optional[Tuple[float, float]] = None  # where a card prints the hero name, if apart from it (T-0342)
    draft_pick_min_score: Optional[float] = None  # lowest splash score to keep: player photos reach 0.87 (T-0342)
    draft_ban_min_score: Optional[float] = None  # lowest ban score to keep: empty ban cells show the video behind (T-0342)
    draft_red_label: str = "left"  # card edge that carries the upright hero name on the red side (T-0342)

    def iter_rois(self) -> Iterator[Tuple[str, str, ROI]]:
        for group_name, entries in self.groups.items():
            for roi_name, roi in entries.items():
                yield group_name, roi_name, roi

    def get(self, group: str, name: str) -> ROI:
        return self.groups[group][name]

    def top_bar_signature(self) -> Tuple[Tuple[str, ROI], ...]:
        top = self.groups.get("top_bar") or {}
        return tuple(sorted(top.items()))


def _deep_merge_dicts(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def _deep_merge_rois(
    base: Dict[str, Dict[str, ROI]],
    overrides: Dict[str, Dict[str, ROI]],
) -> Dict[str, Dict[str, ROI]]:
    merged: Dict[str, Dict[str, ROI]] = {g: dict(entries) for g, entries in base.items()}
    for group_name, entries in overrides.items():
        merged.setdefault(group_name, {}).update(entries)
    return merged


def _parse_rois_dict(raw_rois: object, profile_path: Path) -> Dict[str, Dict[str, ROI]]:
    if not isinstance(raw_rois, dict):
        raise ValueError(f"Profile {profile_path} rois must be a mapping")
    groups: Dict[str, Dict[str, ROI]] = {}
    for group_name, entries in raw_rois.items():
        if not isinstance(entries, dict):
            raise ValueError(f"ROI group {group_name!r} must be a mapping")
        parsed_group: Dict[str, ROI] = {}
        for roi_name, coords in entries.items():
            if not (isinstance(coords, list) and len(coords) == 4):
                raise ValueError(f"ROI {group_name}.{roi_name} must be [x, y, w, h]")
            parsed_group[str(roi_name)] = ROI(*(float(c) for c in coords))
        groups[str(group_name)] = parsed_group
    return groups


def load_profile(path: Path | str, *, _seen: Optional[set[Path]] = None) -> LayoutProfile:
    """Parse and validate a competition/region YAML profile with optional `inherits`."""
    profile_path = Path(path).resolve()
    seen = set(_seen or ())
    if profile_path in seen:
        raise ValueError(f"Cyclic profile inheritance detected at {profile_path}")
    seen.add(profile_path)

    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Profile {profile_path} must be a YAML mapping")

    parent: Optional[LayoutProfile] = None
    inherits_rel = raw.get("inherits")
    if inherits_rel:
        parent_path = (profile_path.parent / str(inherits_rel)).resolve()
        parent = load_profile(parent_path, _seen=seen)

    name = str(raw.get("name") or profile_path.stem)
    description = str(raw.get("description") or (parent.description if parent else ""))

    if "reference_resolution" in raw:
        res = raw["reference_resolution"]
        if not (isinstance(res, list) and len(res) == 2 and all(isinstance(v, int) and v > 0 for v in res)):
            raise ValueError(f"Invalid reference_resolution in {profile_path}: {res!r}")
        reference_resolution = (res[0], res[1])
    elif parent is not None:
        reference_resolution = parent.reference_resolution
    else:
        reference_resolution = (1920, 1080)

    raw_rois = raw.get("rois")
    own_groups = _parse_rois_dict(raw_rois, profile_path) if raw_rois is not None else {}
    groups = _deep_merge_rois(parent.groups, own_groups) if parent is not None else own_groups
    if not groups:
        raise ValueError(f"Profile {profile_path} defines no rois")

    competition = str(raw.get("competition") or (parent.competition if parent else "unknown"))
    region = str(raw.get("region") or (parent.region if parent else "GLOBAL"))
    season = str(raw.get("season") if "season" in raw else (parent.season if parent else ""))

    draft_layout = str(raw.get("draft_layout") or (parent.draft_layout if parent else "side_columns"))
    if draft_layout not in VALID_DRAFT_LAYOUTS:
        raise ValueError(f"Invalid draft_layout {draft_layout!r} in {profile_path}")

    draft_card_style = str(
        raw.get("draft_card_style") or (parent.draft_card_style if parent else "horizontal_footer")
    )
    if draft_card_style not in VALID_DRAFT_CARD_STYLES:
        raise ValueError(f"Invalid draft_card_style {draft_card_style!r} in {profile_path}")

    hud_layout = str(raw.get("hud_layout") or (parent.hud_layout if parent else "side_strips"))
    if hud_layout not in VALID_HUD_LAYOUTS:
        raise ValueError(f"Invalid hud_layout {hud_layout!r} in {profile_path}")

    postgame_layout = str(raw.get("postgame_layout") or (parent.postgame_layout if parent else "standard_table"))
    if postgame_layout not in VALID_POSTGAME_LAYOUTS:
        raise ValueError(f"Invalid postgame_layout {postgame_layout!r} in {profile_path}")

    postgame_bands: Dict[str, Tuple[float, float]] = dict(parent.postgame_bands) if parent else {}
    raw_pg_bands = raw.get("postgame_bands")
    if isinstance(raw_pg_bands, dict):
        for k, pair in raw_pg_bands.items():
            if not (isinstance(pair, list) and len(pair) == 2):
                raise ValueError(f"postgame_bands.{k} must be [lo, hi] in {profile_path}")
            lo, hi = float(pair[0]), float(pair[1])
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(f"postgame_bands.{k} out of range [0, 1] in {profile_path}: {pair!r}")
            postgame_bands[str(k)] = (lo, hi)

    raw_pg_screens = raw.get("postgame_screens")
    postgame_screens: Dict[str, Any] = _deep_merge_dicts(
        parent.postgame_screens if parent else {},
        raw_pg_screens if isinstance(raw_pg_screens, dict) else {},
    )

    raw_pg_items = raw.get("postgame_items")
    postgame_items: Dict[str, Any] = _deep_merge_dicts(
        parent.postgame_items if parent else {},
        raw_pg_items if isinstance(raw_pg_items, dict) else {},
    )

    raw_pg_damage = raw.get("postgame_damage")
    postgame_damage: Dict[str, Any] = _deep_merge_dicts(
        parent.postgame_damage if parent else {},
        raw_pg_damage if isinstance(raw_pg_damage, dict) else {},
    )

    raw_pg_mvp = raw.get("postgame_mvp")
    postgame_mvp: Dict[str, Any] = _deep_merge_dicts(
        parent.postgame_mvp if parent else {},
        raw_pg_mvp if isinstance(raw_pg_mvp, dict) else {},
    )

    raw_min_score = raw.get("panel_hero_min_score", parent.panel_hero_min_score if parent else None)
    panel_hero_min_score = None if raw_min_score is None else float(raw_min_score)

    draft_marks = parent.draft_marks if parent else ()
    if raw.get("draft_marks") is not None:
        marks: List[Tuple[float, float, int, int, int]] = []
        for mark in raw["draft_marks"]:
            if not (isinstance(mark, list) and len(mark) == 5 and 0 <= mark[0] < 1 and 0 <= mark[1] < 1):
                raise ValueError(f"draft_marks must be [x, y, r, g, b] in {profile_path}: {mark!r}")
            marks.append((float(mark[0]), float(mark[1]), int(mark[2]), int(mark[3]), int(mark[4])))
        draft_marks = tuple(marks)

    bands: Dict[str, Optional[Tuple[float, float]]] = {
        "draft_ign_band": parent.draft_ign_band if parent else None,
        "draft_hero_band": parent.draft_hero_band if parent else None,
    }
    for band_name in bands:
        if raw.get(band_name) is not None:
            lo, hi = (float(v) for v in raw[band_name])
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(f"{band_name} out of range [0, 1] in {profile_path}")
            bands[band_name] = (lo, hi)

    raw_pick_score = raw.get("draft_pick_min_score", parent.draft_pick_min_score if parent else None)
    draft_pick_min_score = None if raw_pick_score is None else float(raw_pick_score)
    raw_ban_score = raw.get("draft_ban_min_score", parent.draft_ban_min_score if parent else None)
    draft_ban_min_score = None if raw_ban_score is None else float(raw_ban_score)

    draft_red_label = str(raw.get("draft_red_label") or (parent.draft_red_label if parent else "left"))
    if draft_red_label not in ("left", "right"):
        raise ValueError(f"Invalid draft_red_label {draft_red_label!r} in {profile_path}")

    raw_patterns = raw.get("match_patterns")
    patterns = tuple(str(p) for p in raw_patterns) if isinstance(raw_patterns, list) else ()

    return LayoutProfile(
        name=name,
        description=description,
        reference_resolution=reference_resolution,
        groups=groups,
        competition=competition,
        region=region,
        season=season,
        draft_layout=draft_layout,
        draft_card_style=draft_card_style,
        hud_layout=hud_layout,
        postgame_layout=postgame_layout,
        postgame_bands=postgame_bands,
        postgame_screens=postgame_screens,
        postgame_items=postgame_items,
        postgame_damage=postgame_damage,
        postgame_mvp=postgame_mvp,
        match_patterns=patterns,
        inherits=str(inherits_rel) if inherits_rel else None,
        panel_hero_min_score=panel_hero_min_score,
        draft_marks=draft_marks,
        draft_ign_band=bands["draft_ign_band"],
        draft_hero_band=bands["draft_hero_band"],
        draft_pick_min_score=draft_pick_min_score,
        draft_ban_min_score=draft_ban_min_score,
        draft_red_label=draft_red_label,
    )


def load_profile_registry(profiles_dir: Path | str) -> Dict[str, LayoutProfile]:
    """Load every `*.yaml` broadcast layout profile in `profiles_dir`."""
    root = Path(profiles_dir)
    if not root.exists():
        raise FileNotFoundError(f"Profiles directory not found: {root}")
    registry: Dict[str, LayoutProfile] = {}
    for yml in sorted(root.glob("*.yaml")):
        prof = load_profile(yml)
        if prof.name in registry:
            raise ValueError(f"Duplicate profile name {prof.name!r}: {yml} and an earlier file in {root}")
        registry[prof.name] = prof
    return registry


def profiles_for_stage(profiles_dir: Path | str, stage: str) -> List[Path]:
    """Return every profile file that lists this tournament stage under `stages` (T-0322).

    A stage is written as the game list writes it, e.g. `Cup/Season 2/Playoffs`. It has more than one profile when
    its games were not all shown with the same top bar.
    """
    root = Path(profiles_dir)
    return [
        path
        for path in sorted([*root.glob("*.yaml"), *root.glob("broadcasts/*.yaml")])
        if stage in ((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("stages") or ())
    ]


def region_season_undetermined(
    registry: Dict[str, LayoutProfile],
    matched: LayoutProfile,
    *,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
) -> bool:
    """True when other profiles (including inherited ones) share the matched geometry but disagree on region or season (T-0105, T-0147)."""
    sig = matched.top_bar_signature()
    if any((competition, region, season, title)):
        same_sig_registry = {
            p.name: p for p in registry.values() if p.top_bar_signature() == sig
        }
        meta_pick = select_profile_by_metadata(
            same_sig_registry,
            competition=competition,
            region=region,
            season=season,
            title=title,
        )
        if meta_pick is not None and meta_pick.name == matched.name:
            return False
    tags = {
        (p.region.lower(), p.season.lower())
        for p in registry.values()
        if p.top_bar_signature() == sig
    }
    return len(tags) > 1


def select_profile_by_metadata(
    registry: Dict[str, LayoutProfile],
    *,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
) -> Optional[LayoutProfile]:
    """Select a profile by explicit competition/region/season tags or VOD title patterns."""
    candidates = list(registry.values())

    if competition or region or season:
        filtered = []
        for p in candidates:
            if competition and p.competition.lower() != competition.strip().lower():
                continue
            if region and p.region.lower() != region.strip().lower():
                continue
            if season and p.season.lower() != season.strip().lower():
                continue
            filtered.append(p)
        if len(filtered) == 1:
            return filtered[0]
        if filtered:
            candidates = filtered

    if title:
        matched_scored: List[Tuple[int, LayoutProfile]] = []
        for p in candidates:
            best_len = 0
            for pat in p.match_patterns:
                m = re.search(pat, title, re.IGNORECASE)
                if m is not None:
                    span_len = m.end() - m.start()
                    if span_len > best_len:
                        best_len = span_len
            if best_len > 0:
                matched_scored.append((best_len, p))
        if len(matched_scored) == 1:
            return matched_scored[0][1]
        if len(matched_scored) > 1:
            matched_scored.sort(key=lambda item: item[0], reverse=True)
            top = matched_scored[0]
            runner = matched_scored[1]
            # Only return a metadata pick when one pattern is strictly more specific;
            # ties across distinct layouts (e.g. MPL ID S16 RS vs GF) must be decided from the picture (T-0166).
            if top[0] > runner[0]:
                return top[1]

    return None


@dataclass(frozen=True)
class ProfileMatchScore:
    profile_name: str
    competition: str
    region: str
    season: str
    score: float
    has_minimap: bool
    clock_s: Optional[float]
    blue_gold: Optional[int]
    red_gold: Optional[int]
    blue_kills: Optional[int]
    red_kills: Optional[int]


def _parse_int_digits(text: Optional[str]) -> Optional[int]:
    from draftvision.ocr.engines import has_non_ascii_digit

    if not text:
        return None
    cleaned = text.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
    if has_non_ascii_digit(cleaned):
        return None
    digits = re.sub(r"[^0-9]", "", cleaned)
    if not digits or len(digits) > 3:
        return None
    return int(digits)


def score_profile_on_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    rapid_engine=None,
) -> ProfileMatchScore:
    """Score how cleanly a profile's ROIs extract valid live HUD values from `frame_bgr`."""
    from draftvision.ocr.engines import RapidOCREngine, parse_game_clock, parse_gold_value
    from draftvision.scene import detect_minimap_present

    ocr = rapid_engine or RapidOCREngine()
    h, w = frame_bgr.shape[:2]
    has_minimap = detect_minimap_present(frame_bgr, profile)

    def _crop(group: str, key: str) -> Optional[np.ndarray]:
        if group not in profile.groups or key not in profile.groups[group]:
            return None
        x1, y1, x2, y2 = profile.get(group, key).to_pixels(w, h)
        return frame_bgr[y1:y2, x1:x2]

    def _read(group: str, key: str) -> Tuple[Optional[str], float]:
        c = _crop(group, key)
        if c is None or c.size == 0:
            return (None, 0.0)
        return ocr.read_line(c)

    clk_txt, clk_conf = _read("top_bar", "game_clock")
    clock_s = parse_game_clock(clk_txt)

    bg_txt, bg_conf = _read("top_bar", "blue_gold")
    blue_gold = parse_gold_value(bg_txt) if bg_txt and ("k" in bg_txt.lower() or (parse_gold_value(bg_txt) or 0) >= 1000) else None

    rg_txt, rg_conf = _read("top_bar", "red_gold")
    red_gold = parse_gold_value(rg_txt) if rg_txt and ("k" in rg_txt.lower() or (parse_gold_value(rg_txt) or 0) >= 1000) else None

    bk_txt, bk_conf = _read("top_bar", "blue_kills")
    blue_kills = _parse_int_digits(bk_txt)

    rk_txt, rk_conf = _read("top_bar", "red_kills")
    red_kills = _parse_int_digits(rk_txt)

    # Weighted validity score in [0, 1] over live top-bar HUD ROIs.
    # Require minimap presence and a readable game_clock so profiles whose clock box
    # misses the broadcast overlay (e.g. mpl_id_s16 on mpl_id_s16_gf) cannot score high (T-0166).
    score = 0.0
    if has_minimap:
        golds = [g for g in (blue_gold, red_gold) if g is not None and 500 <= g <= 200000]
        golds_plausible = len(golds) == 2 and abs(golds[0] - golds[1]) <= 0.5 * max(golds)
        if clock_s is not None and 0.0 <= clock_s <= 5400.0:
            score += 0.20 * min(1.0, clk_conf)
        if golds_plausible:
            if blue_gold is not None:
                score += 0.30 * min(1.0, bg_conf)
            if red_gold is not None:
                score += 0.30 * min(1.0, rg_conf)
        if blue_kills is not None and 0 <= blue_kills <= 40:
            score += 0.10 * min(1.0, bk_conf)
        if red_kills is not None and 0 <= red_kills <= 40:
            score += 0.10 * min(1.0, rk_conf)
        if clock_s is None:
            score = min(score, 0.40)

    return ProfileMatchScore(
        profile_name=profile.name,
        competition=profile.competition,
        region=profile.region,
        season=profile.season,
        score=round(score, 4),
        has_minimap=has_minimap,
        clock_s=clock_s,
        blue_gold=blue_gold,
        red_gold=red_gold,
        blue_kills=blue_kills,
        red_kills=red_kills,
    )


def detect_profile_from_frame(
    frame_bgr: np.ndarray,
    registry: Dict[str, LayoutProfile],
    *,
    rapid_engine=None,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
    min_score: float = 0.65,
    min_margin: float = 0.08,
) -> Tuple[Optional[LayoutProfile], List[ProfileMatchScore]]:
    """
    Auto-detect the matching competition/region profile from a live gameplay frame.

    Scores unique top-bar geometries once, applies optional metadata tie-breaking
    among profiles that inherit identical coordinates, and returns `None` when no
    profile clears `min_score` or distinct geometries are ambiguous (ADR-0007).
    """
    from draftvision.ocr.engines import RapidOCREngine

    ocr = rapid_engine or RapidOCREngine()

    # Score each distinct top-bar geometry once so inherited profiles reuse the same OCR pass.
    sig_cache: Dict[Tuple[Tuple[str, ROI], ...], ProfileMatchScore] = {}
    scores: List[ProfileMatchScore] = []
    for prof in registry.values():
        sig = prof.top_bar_signature()
        if sig in sig_cache:
            cached = sig_cache[sig]
            scores.append(
                ProfileMatchScore(
                    profile_name=prof.name,
                    competition=prof.competition,
                    region=prof.region,
                    season=prof.season,
                    score=cached.score,
                    has_minimap=cached.has_minimap,
                    clock_s=cached.clock_s,
                    blue_gold=cached.blue_gold,
                    red_gold=cached.red_gold,
                    blue_kills=cached.blue_kills,
                    red_kills=cached.red_kills,
                )
            )
        else:
            s = score_profile_on_frame(frame_bgr, prof, rapid_engine=ocr)
            sig_cache[sig] = s
            scores.append(s)

    scores.sort(key=lambda s: (-s.score, s.inherits if hasattr(s, "inherits") else 0, s.profile_name))
    if not scores or scores[0].score < min_score:
        return (None, scores)

    top_score = scores[0].score
    top_sig = registry[scores[0].profile_name].top_bar_signature()

    # Check margin against the strongest profile with a *different* top-bar geometry.
    runner_up_other = next(
        (s for s in scores[1:] if registry[s.profile_name].top_bar_signature() != top_sig),
        None,
    )
    if runner_up_other is not None and (top_score - runner_up_other.score) < min_margin:
        return (None, scores)

    # Among profiles sharing the winning geometry, prefer metadata match, else root (non-inheriting) profile.
    tied = [s for s in scores if registry[s.profile_name].top_bar_signature() == top_sig]
    tied_registry = {s.profile_name: registry[s.profile_name] for s in tied}
    meta_pick = select_profile_by_metadata(
        tied_registry, competition=competition, region=region, season=season, title=title
    )
    if meta_pick is not None:
        return (meta_pick, scores)
    roots = [registry[s.profile_name] for s in tied if registry[s.profile_name].inherits is None]
    return (roots[0] if roots else registry[tied[0].profile_name], scores)


def rank_profiles_on_frames(
    frames_bgr: Sequence[np.ndarray],
    registry: Dict[str, LayoutProfile],
    *,
    rapid_engine=None,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
    exclude_names: Sequence[str] = (),
    min_score: float = 0.65,
) -> List[LayoutProfile]:
    """
    Rank untried profiles across multiple live gameplay frames (T-0212).

    A geometry clears the visual bar only when it passes `min_score` on at least
    half the sampled frames (and at least 2 frames when >=2 frames are given) with
    a median score >= `min_score`, preventing single-frame flukes from winning.
    When `competition`/`region`/`season`/`title` uniquely identify a single untried
    profile in `registry`, it is appended as a fallback candidate if not already ranked.
    """
    from draftvision.ocr.engines import RapidOCREngine

    excluded = set(exclude_names)
    excluded_sigs = {
        registry[name].top_bar_signature() for name in excluded if name in registry
    }

    sig_groups: Dict[Tuple[Tuple[str, ROI], ...], List[LayoutProfile]] = {}
    for prof in registry.values():
        if prof.name in excluded:
            continue
        sig = prof.top_bar_signature()
        if sig in excluded_sigs:
            continue
        sig_groups.setdefault(sig, []).append(prof)

    ocr = rapid_engine or RapidOCREngine()
    visual_ranked: List[Tuple[int, float, str, LayoutProfile]] = []

    if frames_bgr and sig_groups:
        n_frames = len(frames_bgr)
        required_passes = max(2, (n_frames + 1) // 2) if n_frames >= 2 else 1
        for group_profs in sig_groups.values():
            group_reg = {p.name: p for p in group_profs}
            meta_rep = select_profile_by_metadata(
                group_reg,
                competition=competition,
                region=region,
                season=season,
                title=title,
            )
            if meta_rep is not None:
                rep = meta_rep
            else:
                roots = sorted(
                    (p for p in group_profs if p.inherits is None),
                    key=lambda p: p.name,
                )
                rep = roots[0] if roots else sorted(group_profs, key=lambda p: p.name)[0]

            frame_scores = [
                score_profile_on_frame(frame, rep, rapid_engine=ocr).score
                for frame in frames_bgr
            ]
            passing = sum(1 for sc in frame_scores if sc >= min_score)
            mean_score = sum(frame_scores) / n_frames
            median_score = float(median(frame_scores))
            if passing >= required_passes and median_score >= min_score:
                visual_ranked.append((passing, mean_score, rep.name, rep))

    visual_ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    ranked: List[LayoutProfile] = [item[3] for item in visual_ranked]

    meta_unique = select_profile_by_metadata(
        registry,
        competition=competition,
        region=region,
        season=season,
        title=title,
    )
    if (
        meta_unique is not None
        and meta_unique.name not in excluded
        and meta_unique.top_bar_signature() not in excluded_sigs
        and all(p.name != meta_unique.name for p in ranked)
    ):
        ranked.append(meta_unique)

    return ranked
