"""End-of-game broadcast screen detection, classification, and state tracking (T-0300).

Samples the end-of-game window (from the game's end boundary to the end of the video)
at >= 1 fps using cheap layout anchors from each profile YAML, classifies each frame into
`scoreboard`, `scoreboard_p2`, `damage`, `mvp`, or `other`, selects the 2-3 sharpest
settled frames per screen for downstream OCR, and computes `pg_scoreboard_state`,
`pg_damage_state`, and `pg_mvp_state` under the postgame data contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.profiles import LayoutProfile
from draftvision.video import Frame, stream_frames

POSTGAME_SCREEN_TYPES: Tuple[str, ...] = (
    "scoreboard",
    "scoreboard_p2",
    "damage",
    "mvp",
    "other",
)

TextReader = Callable[[np.ndarray], Tuple[Optional[str], float]]


@dataclass(frozen=True)
class PostgameFrameClassification:
    vod_time_s: Optional[float]
    screen_type: str  # scoreboard | scoreboard_p2 | damage | mvp | other
    variant: Optional[str] = None  # e.g. "full_card" | "highlight_strip" | None
    sharpness: float = 0.0
    anchor_text: Optional[str] = None


@dataclass
class PostgameWindowScan:
    window_start_s: float
    window_end_s: float
    sampled_to_eof: bool
    frames_scanned: int
    classifications: List[PostgameFrameClassification] = field(default_factory=list)
    best_frames: Dict[str, List[Tuple[float, np.ndarray]]] = field(default_factory=dict)
    pg_scoreboard_state: Optional[str] = None
    pg_damage_state: Optional[str] = None
    pg_mvp_state: Optional[str] = None

    def screen_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {k: 0 for k in POSTGAME_SCREEN_TYPES}
        for c in self.classifications:
            counts[c.screen_type] = counts.get(c.screen_type, 0) + 1
        return counts


def _crop_norm(frame_bgr: np.ndarray, box: Sequence[float]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    x1 = max(0, min(w - 1, int(round(x * w))))
    y1 = max(0, min(h - 1, int(round(y * h))))
    x2 = max(x1 + 1, min(w, int(round((x + bw) * w))))
    y2 = max(y1 + 1, min(h, int(round((y + bh) * h))))
    return frame_bgr[y1:y2, x1:x2]


def _frame_sharpness(frame_bgr: np.ndarray) -> float:
    """Fast sharpness estimate on downscaled center region (higher = sharper, non-faded)."""
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    if roi.size == 0:
        return 0.0
    small = cv2.resize(roi, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _is_mpl_scoreboard_page2(frame_bgr: np.ndarray, cfg: Dict[str, Any]) -> bool:
    """Distinguish MPL scoreboard page 2 (centered emblems) from page 1 (2x3 square items).

    On page 2, the outer column of each player's icon grid contains one vertically-centered
    emblem with blank top and bottom bands (top/mid <= 0.45, bot/mid <= 0.27), whereas
    page 1 fills the top row with a full square item icon (top/mid >= 0.83, bot/mid >= 0.74).
    """
    anchors = cfg.get("anchors") or {}
    blue_x = anchors.get("blue_item_grid_x") or (0.295, 0.400)
    red_x = anchors.get("red_item_grid_x") or (0.600, 0.705)
    row_ys = anchors.get("row_ys") or (0.195, 0.342, 0.489, 0.636, 0.783)
    row_h = float(anchors.get("row_h", 0.118))
    top_max = float(cfg.get("p2_col0_top_max", 0.62))
    bot_max = float(cfg.get("p2_col0_bot_max", 0.50))

    top_ratios: List[float] = []
    bot_ratios: List[float] = []
    for (x1_n, x2_n), flip in ((blue_x, False), (red_x, True)):
        bw = float(x2_n) - float(x1_n)
        for ry in row_ys:
            grid = _crop_norm(frame_bgr, (float(x1_n), float(ry), bw, row_h))
            if grid.size == 0:
                continue
            gray = cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY)
            gh, gw = gray.shape
            if gh < 12 or gw < 9:
                continue
            grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
                cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            )
            c0 = grad[:, : gw // 3] if not flip else grad[:, (2 * gw) // 3 :]
            top_g = float(c0[: max(2, int(gh * 0.18)), :].mean())
            mid_g = float(c0[int(gh * 0.30) : int(gh * 0.70), :].mean())
            bot_g = float(c0[int(gh * 0.82) :, :].mean())
            denom = max(1.0, mid_g)
            top_ratios.append(top_g / denom)
            bot_ratios.append(bot_g / denom)

    if not top_ratios:
        return False
    return float(np.median(top_ratios)) < top_max and float(np.median(bot_ratios)) < bot_max


def _is_m6_scoreboard_page2(frame_bgr: np.ndarray, cfg: Dict[str, Any]) -> bool:
    """Distinguish M6 scoreboard page 2 (tall tan emblem block) from page 1 (2x3 item boxes)."""
    anchors = cfg.get("anchors") or {}
    blue_x = anchors.get("blue_p2_col_x") or (0.318, 0.365)
    red_x = anchors.get("red_p2_col_x") or (0.635, 0.682)
    row_ys = anchors.get("row_ys") or (0.185, 0.340, 0.495, 0.650, 0.805)
    row_h = float(anchors.get("row_h", 0.125))
    tan_min = float(cfg.get("p2_tan_block_min", 0.42))

    tan_fracs: List[float] = []
    for x1_n, x2_n in (blue_x, red_x):
        bw = float(x2_n) - float(x1_n)
        for ry in row_ys:
            box = _crop_norm(frame_bgr, (float(x1_n), float(ry), bw, row_h))
            if box.size == 0:
                continue
            hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV)
            tan_mask = (
                (hsv[:, :, 0] >= 8)
                & (hsv[:, :, 0] <= 32)
                & (hsv[:, :, 1] >= 15)
                & (hsv[:, :, 1] <= 85)
                & (hsv[:, :, 2] >= 60)
                & (hsv[:, :, 2] <= 150)
            )
            tan_fracs.append(float(tan_mask.mean()))
    if not tan_fracs:
        return False
    return float(np.median(tan_fracs)) >= tan_min


def _classify_mpl_frame(
    frame_bgr: np.ndarray,
    cfg: Dict[str, Any],
    text_reader: TextReader,
    vod_time_s: Optional[float],
) -> PostgameFrameClassification:
    anchors = cfg.get("anchors") or {}
    stats_hdr_box = anchors.get("stats_header")
    if stats_hdr_box:
        txt_dur, conf_dur = text_reader(_crop_norm(frame_bgr, stats_hdr_box))
        if txt_dur and conf_dur >= 0.50 and "DURAT" in txt_dur.upper():
            metric_boxes = anchors.get("row_metric_boxes") or ()
            dmg_hits = 0
            kda_hits = 0
            for m_box in metric_boxes:
                m_txt, m_conf = text_reader(_crop_norm(frame_bgr, m_box))
                if not m_txt or m_conf < 0.45:
                    continue
                up = m_txt.upper()
                if "DMG" in up or "DEALT" in up or "TAKEN" in up:
                    dmg_hits += 1
                    break
                if "KDA" in up or "GOLD" in up:
                    kda_hits += 1
                    break
            if dmg_hits >= 1:
                return PostgameFrameClassification(
                    vod_time_s=vod_time_s,
                    screen_type="damage",
                    sharpness=_frame_sharpness(frame_bgr),
                    anchor_text=txt_dur,
                )
            if kda_hits >= 1:
                stype = "scoreboard_p2" if _is_mpl_scoreboard_page2(frame_bgr, cfg) else "scoreboard"
                return PostgameFrameClassification(
                    vod_time_s=vod_time_s,
                    screen_type=stype,
                    sharpness=_frame_sharpness(frame_bgr),
                    anchor_text=txt_dur,
                )
            return PostgameFrameClassification(vod_time_s=vod_time_s, screen_type="other")

    mvp_full_box = anchors.get("mvp_full_banner")
    if mvp_full_box:
        txt_f, conf_f = text_reader(_crop_norm(frame_bgr, mvp_full_box))
        if txt_f and conf_f >= 0.50:
            up = txt_f.upper()
            if "PLAYER" in up and ("GAME" in up or "MATCH" in up):
                return PostgameFrameClassification(
                    vod_time_s=vod_time_s,
                    screen_type="mvp",
                    variant="full_card",
                    sharpness=_frame_sharpness(frame_bgr),
                    anchor_text=txt_f,
                )

    mvp_strip_box = anchors.get("mvp_strip_banner")
    if mvp_strip_box:
        txt_s, conf_s = text_reader(_crop_norm(frame_bgr, mvp_strip_box))
        if txt_s and conf_s >= 0.50:
            up = txt_s.upper()
            if "PLAYER" in up and ("GAME" in up or "MATCH" in up):
                return PostgameFrameClassification(
                    vod_time_s=vod_time_s,
                    screen_type="mvp",
                    variant="highlight_strip",
                    sharpness=_frame_sharpness(frame_bgr),
                    anchor_text=txt_s,
                )

    return PostgameFrameClassification(vod_time_s=vod_time_s, screen_type="other")


def _classify_m6_frame(
    frame_bgr: np.ndarray,
    cfg: Dict[str, Any],
    text_reader: TextReader,
    vod_time_s: Optional[float],
) -> PostgameFrameClassification:
    anchors = cfg.get("anchors") or {}
    stats_hdr_box = anchors.get("stats_header")
    if stats_hdr_box:
        txt_gt, conf_gt = text_reader(_crop_norm(frame_bgr, stats_hdr_box))
        if txt_gt and conf_gt >= 0.50 and "GAME" in txt_gt.upper() and "TIME" in txt_gt.upper():
            dmg_box = anchors.get("damage_legend")
            if dmg_box:
                txt_dl, conf_dl = text_reader(_crop_norm(frame_bgr, dmg_box))
                if txt_dl and conf_dl >= 0.50 and "DAMAGE" in txt_dl.upper():
                    return PostgameFrameClassification(
                        vod_time_s=vod_time_s,
                        screen_type="damage",
                        sharpness=_frame_sharpness(frame_bgr),
                        anchor_text=txt_dl,
                    )
            stype = "scoreboard_p2" if _is_m6_scoreboard_page2(frame_bgr, cfg) else "scoreboard"
            return PostgameFrameClassification(
                vod_time_s=vod_time_s,
                screen_type=stype,
                sharpness=_frame_sharpness(frame_bgr),
                anchor_text=txt_gt,
            )

    equip_box = anchors.get("mvp_equip_label")
    if equip_box:
        txt_eq, conf_eq = text_reader(_crop_norm(frame_bgr, equip_box))
        if txt_eq and conf_eq >= 0.50 and "EQUIP" in txt_eq.upper():
            return PostgameFrameClassification(
                vod_time_s=vod_time_s,
                screen_type="mvp",
                variant="full_card",
                sharpness=_frame_sharpness(frame_bgr),
                anchor_text=txt_eq,
            )

    td_box = anchors.get("mvp_total_dmg_label")
    if td_box:
        txt_td, conf_td = text_reader(_crop_norm(frame_bgr, td_box))
        if txt_td and conf_td >= 0.50 and "TOTAL" in txt_td.upper() and "DMG" in txt_td.upper():
            return PostgameFrameClassification(
                vod_time_s=vod_time_s,
                screen_type="mvp",
                variant="full_card",
                sharpness=_frame_sharpness(frame_bgr),
                anchor_text=txt_td,
            )

    return PostgameFrameClassification(vod_time_s=vod_time_s, screen_type="other")


def classify_postgame_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    text_reader: TextReader,
    *,
    vod_time_s: Optional[float] = None,
) -> PostgameFrameClassification:
    """Classify a single post-game window frame using the profile's YAML anchors (T-0300)."""
    cfg = profile.postgame_screens
    if not cfg:
        return PostgameFrameClassification(vod_time_s=vod_time_s, screen_type="other")
    style = str(cfg.get("style") or "").strip().lower()
    if style == "mpl_mirrored":
        return _classify_mpl_frame(frame_bgr, cfg, text_reader, vod_time_s)
    if style == "m6_mirrored":
        return _classify_m6_frame(frame_bgr, cfg, text_reader, vod_time_s)
    return PostgameFrameClassification(vod_time_s=vod_time_s, screen_type="other")


def compute_postgame_screen_states(
    classifications: Sequence[PostgameFrameClassification],
    *,
    sampled_to_eof: bool,
    scoreboard_read: bool,
    damage_read: bool,
    mvp_read: bool,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Compute `(pg_scoreboard_state, pg_damage_state, pg_mvp_state)` under the postgame data contract.

    - `read`: the screen was read and persisted.
    - `shown_unread`: the screen appeared on broadcast (`>= 1` frame) but was not read.
    - `not_shown`: the full end-of-game window to EOF was sampled, the upload did not cut off
      mid-postgame screen, and the screen never appeared.
    - `None` (NULL): the window was not sampled to EOF, or the upload ended while another
      postgame screen was still on screen (so we cannot tell whether an unseen screen followed).
    """
    seen_types = {c.screen_type for c in classifications}
    sb_shown = ("scoreboard" in seen_types) or ("scoreboard_p2" in seen_types)
    dmg_shown = "damage" in seen_types
    mvp_shown = "mvp" in seen_types

    # If the video ends while a scoreboard/MVP screen is still on screen at EOF,
    # the upload cut off inside the postgame sequence, so any unseen screen is NULL (unknown), not `not_shown`.
    ended_mid_postgame = bool(classifications) and classifications[-1].screen_type in (
        "scoreboard",
        "scoreboard_p2",
        "mvp",
    )
    can_claim_not_shown = bool(sampled_to_eof) and (not ended_mid_postgame)

    def _state(is_read: bool, is_shown: bool) -> Optional[str]:
        if is_read:
            return "read"
        if is_shown:
            return "shown_unread"
        return "not_shown" if can_claim_not_shown else None

    return (
        _state(scoreboard_read, sb_shown),
        _state(damage_read, dmg_shown),
        _state(mvp_read, mvp_shown),
    )


def _anchor_fingerprint(frame_bgr: np.ndarray, profile: LayoutProfile) -> Optional[np.ndarray]:
    """Compute a tiny concatenated grayscale signature over the profile's text-anchor crops."""
    cfg = profile.postgame_screens
    anchors = (cfg.get("anchors") or {}) if cfg else {}
    boxes: List[Sequence[float]] = []
    for key in (
        "stats_header",
        "damage_legend",
        "mvp_full_banner",
        "mvp_strip_banner",
        "mvp_alt_banner",
        "mvp_equip_label",
        "mvp_total_dmg_label",
    ):
        val = anchors.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 4:
            boxes.append(val)
    rmb = anchors.get("row_metric_boxes")
    if isinstance(rmb, (list, tuple)) and rmb:
        boxes.append(rmb[0])
    row_ys = anchors.get("row_ys")
    row_h = float(anchors.get("row_h", 0.12))
    if isinstance(row_ys, (list, tuple)) and row_ys:
        ry0 = float(row_ys[0])
        for gx_key in ("blue_item_grid_x", "blue_p2_col_x"):
            gx = anchors.get(gx_key)
            if isinstance(gx, (list, tuple)) and len(gx) == 2:
                boxes.append((float(gx[0]), ry0, float(gx[1]) - float(gx[0]), row_h))
    if not boxes:
        return None
    parts: List[np.ndarray] = []
    for b in boxes:
        c = _crop_norm(frame_bgr, b)
        if c.size == 0:
            continue
        g = cv2.cvtColor(cv2.resize(c, (32, 12), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        parts.append(g.reshape(-1))
    return np.concatenate(parts).astype(np.float32) if parts else None


def scan_postgame_frames(
    frames: Iterable[Frame],
    profile: LayoutProfile,
    *,
    window_start_s: float,
    text_reader: TextReader,
    sampled_to_eof: bool = True,
    scoreboard_read: bool = False,
    damage_read: bool = False,
    mvp_read: bool = False,
    max_best_per_screen: int = 3,
    diff_cache_threshold: float = 2.2,
) -> PostgameWindowScan:
    """Classify a stream of end-of-game frames and keep the 2-3 sharpest settled frames per screen."""
    classifications: List[PostgameFrameClassification] = []
    # Candidate pool per screen_type: list of (variant_priority, sharpness, vod_time_s, img_bgr)
    # Kept bounded so RAM stays tiny even on 25-minute tails.
    candidates: Dict[str, List[Tuple[int, float, float, np.ndarray]]] = {}
    prev_fp: Optional[np.ndarray] = None
    prev_cls: Optional[PostgameFrameClassification] = None
    last_ts = float(window_start_s)
    frames_scanned = 0

    for frame in frames:
        frames_scanned += 1
        last_ts = float(frame.vod_time_s)
        fp = _anchor_fingerprint(frame.image_bgr, profile)
        if (
            fp is not None
            and prev_fp is not None
            and prev_cls is not None
            and fp.shape == prev_fp.shape
            and float(np.mean(np.abs(fp - prev_fp))) < diff_cache_threshold
        ):
            sharp = _frame_sharpness(frame.image_bgr) if prev_cls.screen_type != "other" else 0.0
            cls = PostgameFrameClassification(
                vod_time_s=frame.vod_time_s,
                screen_type=prev_cls.screen_type,
                variant=prev_cls.variant,
                sharpness=sharp,
                anchor_text=prev_cls.anchor_text,
            )
        else:
            cls = classify_postgame_frame(
                frame.image_bgr,
                profile,
                text_reader,
                vod_time_s=frame.vod_time_s,
            )
            prev_fp = fp
            prev_cls = cls

        classifications.append(cls)
        if cls.screen_type != "other":
            v_prio = 2 if cls.variant == "full_card" else (1 if cls.variant == "highlight_strip" else 1)
            bucket = candidates.setdefault(cls.screen_type, [])
            # Keep up to max_best_per_screen * 3 best candidates in RAM, preserving highest priority & sharpness.
            entry = (v_prio, cls.sharpness, float(frame.vod_time_s), frame.image_bgr.copy())
            bucket.append(entry)
            cap = max(max_best_per_screen * 3, 6)
            if len(bucket) > cap:
                bucket.sort(key=lambda it: (it[0], it[1]), reverse=True)
                del bucket[cap:]

    best_frames: Dict[str, List[Tuple[float, np.ndarray]]] = {}
    for stype, bucket in candidates.items():
        if not bucket:
            continue
        # Prefer highest variant priority (e.g. full_card over highlight_strip for MVP).
        top_prio = max(it[0] for it in bucket)
        pool = [it for it in bucket if it[0] == top_prio]
        # When >= 4 frames exist for a screen, drop both the earliest and latest frame (often fade-in / wipe-out);
        # when 3 frames exist, drop the earliest fade-in frame.
        pool_by_t = sorted(pool, key=lambda it: it[2])
        if len(pool_by_t) >= 4:
            pool = pool_by_t[1:-1]
        elif len(pool_by_t) == 3:
            pool = pool_by_t[1:]
        else:
            pool = pool_by_t
        pool.sort(key=lambda it: it[1], reverse=True)
        chosen = sorted(pool[:max_best_per_screen], key=lambda it: it[2])
        best_frames[stype] = [(t, img) for _, _, t, img in chosen]

    pg_sb, pg_dmg, pg_mvp = compute_postgame_screen_states(
        classifications,
        sampled_to_eof=sampled_to_eof,
        scoreboard_read=scoreboard_read,
        damage_read=damage_read,
        mvp_read=mvp_read,
    )
    return PostgameWindowScan(
        window_start_s=float(window_start_s),
        window_end_s=last_ts,
        sampled_to_eof=sampled_to_eof,
        frames_scanned=frames_scanned,
        classifications=classifications,
        best_frames=best_frames,
        pg_scoreboard_state=pg_sb,
        pg_damage_state=pg_dmg,
        pg_mvp_state=pg_mvp,
    )


def scan_postgame_window(
    vod: str,
    profile: LayoutProfile,
    *,
    window_start_s: float,
    text_reader: TextReader,
    scan_fps: float = 1.0,
    max_end_s: Optional[float] = None,
    sampled_to_eof: bool = True,
    scoreboard_read: bool = False,
    damage_read: bool = False,
    mvp_read: bool = False,
    max_best_per_screen: int = 3,
) -> PostgameWindowScan:
    """Stream the end-of-game window of `vod` at `scan_fps` (>= 1 fps) and classify every frame (T-0300)."""
    dur = max(0.0, max_end_s - window_start_s) if max_end_s is not None else None
    frames = stream_frames(
        vod,
        fps=max(1.0, float(scan_fps)),
        start_s=max(0.0, float(window_start_s)),
        duration_s=dur,
    )
    return scan_postgame_frames(
        frames,
        profile,
        window_start_s=max(0.0, float(window_start_s)),
        text_reader=text_reader,
        sampled_to_eof=sampled_to_eof,
        scoreboard_read=scoreboard_read,
        damage_read=damage_read,
        mvp_read=mvp_read,
        max_best_per_screen=max_best_per_screen,
    )
