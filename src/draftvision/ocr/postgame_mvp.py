"""End-of-game MVP card reader, player matching, and stat cross-checks (T-0303).

Reads the MVP card from the settled frames selected by `postgame_screens`:
- MPL (`mpl_id_s16`, `mpl_id_s16_gf`): full-screen "PLAYER OF THE GAME/MATCH" card (both
  Regular Season right-column layout and Playoffs/Grand Finals radar-chart layout), plus
  fallback parsing of the bottom highlight strip. Extracts player name, KDA, and whichever
  card stats are printed (`GPM`, `TP%`, `DAMAGE`).
- M6 (`m6_world`): extracts player name, optional hero name, `GPM`, rounded `TOTAL DMG`
  (cross-check only, never stored as integer), and `KDA`.

Safety & cross-check rules (Rule 21 — each with a synthetic test that fails if removed):
1. Player matching requires exact KDA == scoreboard row KDA AND name/hero compatibility
   (disagreement rejects the candidate) AND at least 2 independent confirming signals AND
   uniqueness (`len(matches) == 1`); otherwise `is_mvp` stays NULL for all 10 players.
2. GPM cross-check within 3% of `gold / (game_duration_s / 60.0)`: failure NULLs `gpm` ONLY,
   keeping `is_mvp = 1` and `teamfight_participation` intact.
3. `teamfight_participation` integer bounds `0..100` (out-of-range NULLs TP% only).
4. M6 rounded `TOTAL DMG` (`"68.2K"`) cross-check against the matched player's damage-page
   `hero_damage` within `0.25K` tolerance; sharp disagreement rejects the match.
5. Multi-frame voting across settled MVP frames (disagreement on a stat NULLs that stat).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from draftvision.ocr.draft import normalise_hero_key
from draftvision.ocr.postgame_damage import _fold_name, _has_real_name, _names_compatible
from draftvision.profiles import LayoutProfile

BoxDetector = Callable[[np.ndarray], Sequence[Any]]
LineReader = Callable[[np.ndarray], Tuple[Optional[str], float]]


@dataclass(frozen=True)
class ScoreboardPlayerCandidate:
    """One player row from `vod_player_postgame` + `vod_players` eligible for MVP matching."""

    side: str
    slot: int
    ign: Optional[str]
    hero: Optional[str]
    kills: Optional[int]
    deaths: Optional[int]
    assists: Optional[int]
    gold: Optional[int]
    hero_damage: Optional[int] = None


@dataclass(frozen=True)
class MvpCardReading:
    """Parsed values from a single MVP card frame (never computed from other fields)."""

    ign: Optional[str] = None
    hero: Optional[str] = None
    kda: Optional[Tuple[int, int, int]] = None
    gpm: Optional[int] = None
    teamfight_participation: Optional[int] = None
    exact_damage: Optional[int] = None
    rounded_dmg_k: Optional[float] = None


@dataclass
class MvpMatchResult:
    """Validated MVP player match and printed card stats ready to persist."""

    matched_side: Optional[str] = None
    matched_slot: Optional[int] = None
    gpm: Optional[float] = None
    teamfight_participation: Optional[int] = None
    card_reading: Optional[MvpCardReading] = None
    qa_warnings: List[str] = field(default_factory=list)
    frames_used: int = 0

    @property
    def is_matched(self) -> bool:
        return self.matched_side is not None and self.matched_slot is not None


def _crop_xywh(frame_bgr: np.ndarray, box: Sequence[float]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    x1 = max(0, min(w - 1, int(round(x * w))))
    y1 = max(0, min(h - 1, int(round(y * h))))
    x2 = max(x1 + 1, min(w, int(round((x + bw) * w))))
    y2 = max(y1 + 1, min(h, int(round((y + bh) * h))))
    return frame_bgr[y1:y2, x1:x2]


def parse_kda_text(text: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not text:
        return None
    m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})", str(text))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _parse_int_digits(text: Optional[str]) -> Optional[int]:
    if not text:
        return None
    s = re.sub(r"[^0-9]", "", str(text))
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_rounded_k(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Kk]", str(text))
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _clean_m6_ign(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    # Strip trailing standalone single-letter lane glyph (e.g. "KESTREL S" -> "KESTREL").
    parts = s.split()
    if len(parts) >= 2 and len(parts[-1]) == 1 and parts[-1].isalpha():
        s = " ".join(parts[:-1])
    return s.strip() or None


def _parse_mpl_mvp_frame(
    frame_bgr: np.ndarray,
    cfg: Mapping[str, Any],
    detect_boxes: BoxDetector,
    *,
    read_line: Optional[LineReader] = None,
) -> MvpCardReading:
    fh, fw = frame_bgr.shape[:2]

    # 1. Try full-card layout (name bar + right stat panel).
    name_box = cfg.get("name_bar") or (0.430, 0.845, 0.180, 0.055)
    panel_box = cfg.get("stat_panel") or (0.650, 0.230, 0.350, 0.710)

    ign: Optional[str] = None
    name_crop = _crop_xywh(frame_bgr, name_box)
    if read_line is not None:
        t_ln, c_ln = read_line(name_crop)
        if t_ln and c_ln >= 0.70 and _has_real_name(_fold_name(t_ln)):
            ign = str(t_ln).strip()
    if ign is None:
        name_hits = list(detect_boxes(name_crop))
        real_name_hits = [b for b in name_hits if _has_real_name(_fold_name(getattr(b, "text", "")))]
        if real_name_hits:
            # Prefer widest box with >= 2 letters (ignores single-char jersey/sponsor artifacts).
            best_nb = max(real_name_hits, key=lambda b: (b.bbox[2], float(getattr(b, "confidence", 0.0))))
            ign = str(best_nb.text).strip()

    rx1 = int(round(float(panel_box[0]) * fw))
    ry1 = int(round(float(panel_box[1]) * fh))
    panel_crop = _crop_xywh(frame_bgr, panel_box)
    panel_hits = list(detect_boxes(panel_crop))
    items: List[Tuple[float, float, str, float]] = []
    for b in panel_hits:
        bx, by, bw, bh = b.bbox
        cx = (rx1 + float(bx) + float(bw) / 2.0) / float(fw)
        cy = (ry1 + float(by) + float(bh) / 2.0) / float(fh)
        items.append((cx, cy, str(b.text).strip(), float(getattr(b, "confidence", 0.0))))

    stats: Dict[str, str] = {}
    for cx, cy, txt, _ in items:
        up = txt.upper().replace(" ", "")
        key: Optional[str] = None
        if up == "KDA":
            key = "kda"
        elif up in ("TP%", "TP"):
            key = "tp"
        elif up == "GPM":
            key = "gpm"
        elif up == "DAMAGE":
            key = "damage"
        if key is None:
            continue
        cands: List[Tuple[float, str]] = []
        for cx2, cy2, txt2, conf2 in items:
            dy = cy2 - cy
            dx = abs(cx2 - cx)
            if 0.010 <= dy <= 0.085 and dx <= 0.085 and conf2 >= 0.65 and any(ch.isdigit() for ch in txt2):
                cands.append((dy + dx, txt2))
        if cands:
            cands.sort(key=lambda it: it[0])
            stats.setdefault(key, cands[0][1])

    kda = parse_kda_text(stats.get("kda"))

    # 2. If full-card KDA wasn't found, fall back to highlight-strip bottom bar.
    if kda is None:
        strip_name_box = cfg.get("strip_name") or (0.040, 0.825, 0.180, 0.065)
        strip_stats_box = cfg.get("strip_stats") or (0.220, 0.885, 0.420, 0.105)
        sn_hits = [
            b
            for b in detect_boxes(_crop_xywh(frame_bgr, strip_name_box))
            if _has_real_name(_fold_name(getattr(b, "text", "")))
        ]
        if sn_hits and ign is None:
            ign = str(max(sn_hits, key=lambda b: b.bbox[2]).text).strip()
        sx1 = int(round(float(strip_stats_box[0]) * fw))
        sy1 = int(round(float(strip_stats_box[1]) * fh))
        s_items: List[Tuple[float, float, str, float]] = []
        for b in detect_boxes(_crop_xywh(frame_bgr, strip_stats_box)):
            bx, by, bw, bh = b.bbox
            s_items.append(
                (
                    (sx1 + float(bx) + float(bw) / 2.0) / float(fw),
                    (sy1 + float(by) + float(bh) / 2.0) / float(fh),
                    str(b.text).strip(),
                    float(getattr(b, "confidence", 0.0)),
                )
            )
        for cx, cy, txt, _ in s_items:
            up = txt.upper().replace(" ", "")
            skey: Optional[str] = None
            if up == "KDA":
                skey = "kda"
            elif up in ("TP%", "TP"):
                skey = "tp"
            elif up == "GPM":
                skey = "gpm"
            elif up == "DAMAGE":
                skey = "damage"
            if skey is None:
                continue
            scands = [
                (abs(cx2 - cx) + (cy2 - cy), txt2)
                for cx2, cy2, txt2, conf2 in s_items
                if 0.010 <= (cy2 - cy) <= 0.075 and abs(cx2 - cx) <= 0.085 and conf2 >= 0.65 and any(ch.isdigit() for ch in txt2)
            ]
            if scands:
                scands.sort(key=lambda it: it[0])
                stats.setdefault(skey, scands[0][1])
        kda = parse_kda_text(stats.get("kda"))

    return MvpCardReading(
        ign=ign,
        hero=None,
        kda=kda,
        gpm=_parse_int_digits(stats.get("gpm")),
        teamfight_participation=_parse_int_digits(stats.get("tp")),
        exact_damage=_parse_int_digits(stats.get("damage")),
        rounded_dmg_k=None,
    )


def _parse_m6_mvp_frame(
    frame_bgr: np.ndarray,
    cfg: Mapping[str, Any],
    detect_boxes: BoxDetector,
    *,
    vision_detect: Optional[BoxDetector] = None,
    known_heroes: Optional[Mapping[str, str]] = None,
) -> MvpCardReading:
    bar_box = cfg.get("stat_bar") or (0.030, 0.650, 0.930, 0.160)
    bar = _crop_xywh(frame_bgr, bar_box)
    bh, bw = bar.shape[:2]

    r_boxes = list(detect_boxes(bar))
    v_boxes = list(vision_detect(bar)) if vision_detect is not None else []

    def _collect_texts(boxes: Sequence[Any], xlo: float, xhi: float, ylo: float, yhi: float) -> List[Tuple[float, str]]:
        hits: List[Tuple[float, str]] = []
        for b in boxes:
            bx, by, w0, h0 = b.bbox
            cx = (float(bx) + float(w0) / 2.0) / float(max(bw, 1))
            cy = (float(by) + float(h0) / 2.0) / float(max(bh, 1))
            if xlo <= cx <= xhi and ylo <= cy <= yhi:
                hits.append((float(getattr(b, "confidence", 0.0)), str(b.text).strip()))
        hits.sort(key=lambda it: it[0], reverse=True)
        return hits

    # Prefer Vision first for clean IGN/GPM/TOTAL DMG, falling back to RapidOCR; for KDA try all
    # candidates from BOTH engines and accept the first clean `K/D/A` slash triple.
    ign_cands = _collect_texts(v_boxes, 0.80, 0.99, 0.08, 0.72) + _collect_texts(r_boxes, 0.80, 0.99, 0.08, 0.72)
    ign: Optional[str] = None
    for conf, txt in ign_cands:
        cleaned = _clean_m6_ign(txt)
        if cleaned and conf >= 0.65 and _has_real_name(_fold_name(cleaned)):
            ign = cleaned
            break

    gpm: Optional[int] = None
    for conf, txt in _collect_texts(v_boxes, 0.01, 0.16, 0.28, 0.99) + _collect_texts(r_boxes, 0.01, 0.16, 0.28, 0.99):
        v = _parse_int_digits(txt)
        if v is not None and conf >= 0.65:
            gpm = v
            break

    dmg_k: Optional[float] = None
    for conf, txt in _collect_texts(v_boxes, 0.20, 0.38, 0.28, 0.99) + _collect_texts(r_boxes, 0.20, 0.38, 0.28, 0.99):
        v_k = _parse_rounded_k(txt)
        if v_k is not None and conf >= 0.65:
            dmg_k = v_k
            break

    kda: Optional[Tuple[int, int, int]] = None
    for conf, txt in _collect_texts(v_boxes, 0.42, 0.60, 0.28, 0.99) + _collect_texts(r_boxes, 0.42, 0.60, 0.28, 0.99):
        parsed_k = parse_kda_text(txt)
        if parsed_k is not None and conf >= 0.65:
            kda = parsed_k
            break

    # Optional hero name from top stylized script banner (only accepted if cleanly matching a catalog hero).
    hero: Optional[str] = None
    hero_box = cfg.get("hero_banner")
    if hero_box and known_heroes:
        hc = _crop_xywh(frame_bgr, hero_box)
        h_hits = list(vision_detect(hc)) if vision_detect is not None else list(detect_boxes(hc))
        for b in h_hits:
            hk = normalise_hero_key(str(getattr(b, "text", "")))
            if hk and hk in known_heroes and float(getattr(b, "confidence", 0.0)) >= 0.75:
                hero = known_heroes[hk]
                break

    return MvpCardReading(
        ign=ign,
        hero=hero,
        kda=kda,
        gpm=gpm,
        teamfight_participation=None,
        exact_damage=None,
        rounded_dmg_k=dmg_k,
    )


def _vote_optional(values: Sequence[Optional[Any]]) -> Optional[Any]:
    concrete = [v for v in values if v is not None]
    if not concrete:
        return None
    if len(set(concrete)) > 1:
        return None
    return concrete[0]


def _vote_ign(values: Sequence[Optional[str]]) -> Optional[str]:
    concrete = [v for v in values if v and _has_real_name(_fold_name(v))]
    if not concrete:
        return None
    base = concrete[0]
    for other in concrete[1:]:
        if not _names_compatible(base, other):
            return None
    return base


def vote_mvp_readings(readings: Sequence[MvpCardReading]) -> Optional[MvpCardReading]:
    """Vote parsed MVP readings across settled frames; disagreement on a field NULLs that field."""
    if not readings:
        return None
    return MvpCardReading(
        ign=_vote_ign([r.ign for r in readings]),
        hero=_vote_optional([r.hero for r in readings]),
        kda=_vote_optional([r.kda for r in readings]),
        gpm=_vote_optional([r.gpm for r in readings]),
        teamfight_participation=_vote_optional([r.teamfight_participation for r in readings]),
        exact_damage=_vote_optional([r.exact_damage for r in readings]),
        rounded_dmg_k=_vote_optional([r.rounded_dmg_k for r in readings]),
    )


def validate_mvp_card_stats(
    card: MvpCardReading,
    matched: ScoreboardPlayerCandidate,
    *,
    game_duration_s: Optional[float],
    gpm_ratio_tol: float,
    qa_warnings: List[str],
) -> Tuple[Optional[float], Optional[int]]:
    """Cross-check GPM (within 3% of gold/game_minutes) and TP% (0..100).

    Rule 21: a check failure NULLs ONLY the single failing stat, keeping `is_mvp = 1` intact.
    """
    valid_gpm: Optional[float] = None
    if card.gpm is not None:
        if not (100 <= card.gpm <= 2500):
            qa_warnings.append(f"postgame_mvp: card gpm={card.gpm} out of bounds [100..2500]; NULLed")
        elif matched.gold is not None and matched.gold > 0 and game_duration_s is not None and game_duration_s > 60.0:
            expected_gpm = float(matched.gold) / (float(game_duration_s) / 60.0)
            rel_err = abs(float(card.gpm) - expected_gpm) / max(expected_gpm, 1.0)
            if rel_err <= gpm_ratio_tol:
                valid_gpm = float(card.gpm)
            else:
                qa_warnings.append(
                    f"postgame_mvp: card gpm={card.gpm} disagrees with gold/min={expected_gpm:.1f} "
                    f"(err={rel_err:.1%} > {gpm_ratio_tol:.0%}); NULLing gpm only"
                )
        else:
            valid_gpm = float(card.gpm)

    valid_tp: Optional[int] = None
    if card.teamfight_participation is not None:
        if 0 <= int(card.teamfight_participation) <= 100:
            valid_tp = int(card.teamfight_participation)
        else:
            qa_warnings.append(
                f"postgame_mvp: card teamfight_participation={card.teamfight_participation} out of [0..100]; NULLed"
            )

    return (valid_gpm, valid_tp)


def match_mvp_to_scoreboard(
    card: MvpCardReading,
    candidates: Sequence[ScoreboardPlayerCandidate],
    *,
    game_duration_s: Optional[float] = None,
    gpm_ratio_tol: float = 0.03,
    rounded_dmg_k_tol: float = 0.25,
    qa_warnings: Optional[List[str]] = None,
) -> MvpMatchResult:
    """Match a parsed MVP card to EXACTLY ONE scoreboard player row or return unmatched (is_mvp NULL for all)."""
    warns = qa_warnings if qa_warnings is not None else []
    if not candidates or card.kda is None:
        return MvpMatchResult(card_reading=card, qa_warnings=warns)

    ck, cd, ca = card.kda
    fitting: List[ScoreboardPlayerCandidate] = []

    for cand in candidates:
        # 1. KDA MUST equal the scoreboard row's exact K/D/A.
        if (cand.kills, cand.deaths, cand.assists) != (ck, cd, ca):
            continue

        confirmations = 1  # KDA matched.

        # 2. Player name check: disagreement rejects candidate; compatibility counts as confirmation.
        if card.ign and _has_real_name(_fold_name(card.ign)) and cand.ign and _has_real_name(_fold_name(cand.ign)):
            if not _names_compatible(card.ign, cand.ign):
                continue
            confirmations += 1

        # 3. Hero name check: disagreement rejects candidate; match counts as confirmation.
        if card.hero and cand.hero:
            if normalise_hero_key(card.hero) != normalise_hero_key(cand.hero):
                continue
            confirmations += 1

        # 4. Exact damage check (MPL card DAMAGE vs damage-page hero_damage).
        if card.exact_damage is not None and cand.hero_damage is not None:
            if int(card.exact_damage) != int(cand.hero_damage):
                warns.append(
                    f"postgame_mvp: card exact damage={card.exact_damage} != row hero_damage={cand.hero_damage} "
                    f"for {cand.side}[{cand.slot}]; rejecting candidate"
                )
                continue
            confirmations += 1

        # 5. Rounded total damage check (M6 TOTAL DMG "68.2K" vs damage-page hero_damage).
        if card.rounded_dmg_k is not None and cand.hero_damage is not None:
            row_k = round(float(cand.hero_damage) / 1000.0, 1)
            if abs(row_k - float(card.rounded_dmg_k)) > rounded_dmg_k_tol:
                warns.append(
                    f"postgame_mvp: card rounded dmg={card.rounded_dmg_k:.1f}K != damage-page {row_k:.1f}K "
                    f"for {cand.side}[{cand.slot}]; rejecting candidate"
                )
                continue
            confirmations += 1

        # 6. GPM consistency bonus confirmation (handles rare case where scoreboard IGN was NULL).
        if (
            card.gpm is not None
            and cand.gold is not None
            and cand.gold > 0
            and game_duration_s is not None
            and game_duration_s > 60.0
        ):
            expected_gpm = float(cand.gold) / (float(game_duration_s) / 60.0)
            if abs(float(card.gpm) - expected_gpm) / max(expected_gpm, 1.0) <= gpm_ratio_tol:
                confirmations += 1

        # Require at least 2 independent signals (KDA + at least one of name / hero / damage / GPM).
        if confirmations >= 2:
            fitting.append(cand)

    if len(fitting) != 1:
        if len(fitting) > 1:
            warns.append(
                f"postgame_mvp: ambiguous match ({len(fitting)} rows fit card {card}); leaving is_mvp NULL for all"
            )
        return MvpMatchResult(card_reading=card, qa_warnings=warns)

    winner = fitting[0]
    valid_gpm, valid_tp = validate_mvp_card_stats(
        card,
        winner,
        game_duration_s=game_duration_s,
        gpm_ratio_tol=gpm_ratio_tol,
        qa_warnings=warns,
    )
    return MvpMatchResult(
        matched_side=winner.side,
        matched_slot=winner.slot,
        gpm=valid_gpm,
        teamfight_participation=valid_tp,
        card_reading=card,
        qa_warnings=warns,
    )


def read_mvp_card(
    mvp_frames: Sequence[Tuple[float, np.ndarray]],
    profile: LayoutProfile,
    detect_boxes: BoxDetector,
    candidates: Sequence[ScoreboardPlayerCandidate],
    *,
    game_duration_s: Optional[float] = None,
    read_line: Optional[LineReader] = None,
    vision_detect: Optional[BoxDetector] = None,
    known_heroes: Optional[Mapping[str, str]] = None,
) -> MvpMatchResult:
    """Read settled MVP frames, vote card fields, match to exactly one scoreboard row, and validate stats."""
    cfg = profile.postgame_mvp
    if not cfg or not mvp_frames or not candidates:
        return MvpMatchResult(frames_used=len(mvp_frames))

    style = str(cfg.get("style") or "").strip().lower()
    per_frame: List[MvpCardReading] = []
    for _, img in mvp_frames:
        if style == "mpl_card":
            per_frame.append(_parse_mpl_mvp_frame(img, cfg, detect_boxes, read_line=read_line))
        elif style == "m6_card":
            per_frame.append(
                _parse_m6_mvp_frame(
                    img,
                    cfg,
                    detect_boxes,
                    vision_detect=vision_detect,
                    known_heroes=known_heroes,
                )
            )
    voted = vote_mvp_readings(per_frame)
    if voted is None:
        return MvpMatchResult(frames_used=len(mvp_frames))

    res = match_mvp_to_scoreboard(
        voted,
        candidates,
        game_duration_s=game_duration_s,
        gpm_ratio_tol=float(cfg.get("gpm_ratio_tol", 0.03)),
        rounded_dmg_k_tol=float(cfg.get("rounded_dmg_k_tol", 0.25)),
    )
    res.frames_used = len(mvp_frames)
    return res
