"""Single-pass full-match VOD analysis orchestrator (Phase 1)."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from draftvision.bridge import find_draftpicks_game_key, load_competition_teams_from_db
from draftvision.catalog.releases import heroes_not_out_yet
from draftvision.detectors.items import (
    ItemCatalogIndex,
    ItemPurchaseEvent,
    ItemTemplateMatcher,
    MatchItemToastDetector,
    save_item_purchases_to_db,
)
from draftvision.detectors.minimap import (
    MinimapHeroTracker,
    MinimapTrackPoint,
    compute_spatial_analytics,
    save_minimap_tracks_to_db,
)
from draftvision.detectors.spells import (
    MatchSpellTracker,
    SpellEvent,
    SpellTemplateMatcher,
    save_spell_events_to_db,
)
from draftvision.events import (
    VodEvent,
    extract_core_events,
    rebuild_derived_events,
    reconcile_final_kills_from_postgame,
    save_events_to_db,
)
from draftvision.hud_slots import (
    DraftPlayerRef,
    HudSlotMap,
    PanelRoster,
    draft_players_from_result,
    extract_hud_card_igns,
    load_draft_players_from_db,
    merge_hud_slot_mapping,
    resolve_played_heroes_from_hud_portraits,
)
from draftvision.ocr.draft import (
    DraftResult,
    HeroResolver,
    PortraitTemplateMatcher,
    aggregate_draft_sequence,
    drop_unconfirmed_names,
    fill_draft_portraits,
    names_enough_players,
    parse_draft_frame,
    parse_lineup_frame,
    read_top_bar_team_tags,
    reconcile_team_identity,
    team_from_top_bar_alone,
    save_draft_to_db,
    save_lineup_to_db,
)
from draftvision.ocr.engines import AppleVisionEngine, RapidOCREngine
from draftvision.ocr.hud import (
    HUDFrameReading,
    HUDReader,
    ensure_match_row,
    save_hud_frames_to_db,
)
from draftvision.ocr.postgame import (
    PostGameResult,
    count_postgame_core_values,
    parse_postgame_frame,
    reconcile_played_heroes,
    reconcile_player_igns,
    reconcile_postgame_with_hud,
    save_postgame_to_db,
)
from draftvision.ocr.postgame_damage import (
    DamagePageResult,
    read_damage_page,
    read_levels_from_frames,
)
from draftvision.ocr.postgame_items import (
    ScoreboardItemsResult,
    build_default_item_matcher,
    read_scoreboard_final_items,
)
from draftvision.ocr.postgame_mvp import (
    ScoreboardPlayerCandidate,
    read_mvp_card,
)
from draftvision.ocr.postgame_screens import (
    PostgameWindowScan,
    classify_postgame_frame,
    scan_postgame_window,
)
from draftvision.ocr.result_screen import read_winner_side, winner_after_play
from draftvision.ocr.smoother import footage_after_game_s, smooth_hud_series
from draftvision.profiles import (
    LayoutProfile,
    detect_profile_from_frame,
    load_profile,
    load_profile_registry,
    rank_profiles_on_frames,
)
from draftvision.qa import render_qa_video
from draftvision.scene import (
    SceneDecision,
    SceneStateMachine,
    detect_minimap_present,
    observe_frame,
)
from draftvision.schema import get_code_provenance, open_db
from draftvision.video import stream_frames

logger = logging.getLogger(__name__)


@dataclass
class MatchAnalysisSummary:
    match_id: Optional[str]
    profile: Optional[str]
    frames_decoded: int
    valid_gameplay_frames: int
    draft_frames_parsed: int
    postgame_frames_parsed: int
    hud_slot_map_resolved: int
    core_events: int
    spell_events: int
    item_purchases: int
    minimap_tracks: int
    minimap_visible_tracks: int
    turret_events: int
    draftpicks_game_key: Optional[str]
    qa_out: Optional[str]
    elapsed_s: float
    unresolved_cooldowns: int = 0
    unresolved_toasts: int = 0
    vision_empty_reads: int = 0
    vision_retries: int = 0
    vision_timeouts: int = 0
    incomplete: bool = False
    unknown_layout: bool = False  # live play was seen, but no profile could read its top bar (T-0179)
    minimap_analytics: Optional[Dict[str, object]] = None
    heroes_unseen: Optional[List[str]] = None
    git_commit: Optional[str] = None
    git_dirty: Optional[int] = None
    pg_scoreboard_state: Optional[str] = None
    pg_damage_state: Optional[str] = None
    pg_mvp_state: Optional[str] = None
    error: Optional[str] = None

    def as_dict(self) -> Dict:
        return asdict(self)


def _resolve_profile(
    profile_arg: str,
    profiles_dir: Path | str,
    first_frame_bgr=None,
    *,
    rapid: Optional[RapidOCREngine] = None,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
) -> Optional[LayoutProfile]:
    if profile_arg.lower() != "auto":
        return load_profile(profile_arg)
    if first_frame_bgr is None:
        return None
    registry = load_profile_registry(profiles_dir)
    matched, _ = detect_profile_from_frame(
        first_frame_bgr,
        registry,
        rapid_engine=rapid,
        competition=competition,
        region=region,
        season=season,
        title=title,
    )
    return matched


def reconcile_turret_events_in_db(
    conn: sqlite3.Connection,
    match_id: str,
    minimap_turret_events: Sequence[VodEvent],
) -> None:
    """Reconcile new and previously stored minimap turret losses against HUD-confirmed TURRET_DESTROYED rows (T-0142)."""
    has_hud_turrets = {
        "blue": conn.execute(
            "SELECT 1 FROM vod_hud_frames WHERE match_id = ? AND is_valid = 1 AND blue_turrets IS NOT NULL LIMIT 1",
            (match_id,),
        ).fetchone()
        is not None,
        "red": conn.execute(
            "SELECT 1 FROM vod_hud_frames WHERE match_id = ? AND is_valid = 1 AND red_turrets IS NOT NULL LIMIT 1",
            (match_id,),
        ).fetchone()
        is not None,
    }
    stored_mm_rows = conn.execute(
        """
        SELECT event_id, side, game_clock_s, vod_time_s, confidence, dedup_key, payload_json
        FROM vod_events
        WHERE match_id = ?
          AND event_type = 'TURRET_DESTROYED'
          AND (
              dedup_key LIKE 'turret\\_destroyed:blue\\_%' ESCAPE '\\'
              OR dedup_key LIKE 'turret\\_destroyed:red\\_%' ESCAPE '\\'
              OR dedup_key LIKE 'g%:turret\\_destroyed:blue\\_%' ESCAPE '\\'
              OR dedup_key LIKE 'g%:turret\\_destroyed:red\\_%' ESCAPE '\\'
          )
        """,
        (match_id,),
    ).fetchall()
    if not minimap_turret_events and not stored_mm_rows:
        return

    fallback_turrets: List[VodEvent] = []
    for side in ("blue", "red"):
        side_mm: List[VodEvent] = [ev for ev in minimap_turret_events if ev.side == side]
        stale_mm_ids: List[int] = []
        for srow in stored_mm_rows:
            if srow[1] == side:
                stale_mm_ids.append(int(srow[0]))
                side_mm.append(
                    VodEvent(
                        event_type="TURRET_DESTROYED",
                        game_clock_s=srow[2],
                        vod_time_s=float(srow[3]),
                        side=srow[1],
                        confidence=srow[4],
                        dedup_key=str(srow[5]),
                        payload=json.loads(srow[6]) if srow[6] else None,
                    )
                )
        if not side_mm:
            continue
        if not has_hud_turrets[side]:
            fallback_turrets.extend(ev for ev in minimap_turret_events if ev.side == side)
            continue
        hud_rows = conn.execute(
            """
            SELECT event_id, game_clock_s, payload_json
            FROM vod_events
            WHERE match_id = ?
              AND event_type = 'TURRET_DESTROYED'
              AND side = ?
              AND NOT (
                  dedup_key LIKE 'turret\\_destroyed:blue\\_%' ESCAPE '\\'
                  OR dedup_key LIKE 'turret\\_destroyed:red\\_%' ESCAPE '\\'
                  OR dedup_key LIKE 'g%:turret\\_destroyed:blue\\_%' ESCAPE '\\'
                  OR dedup_key LIKE 'g%:turret\\_destroyed:red\\_%' ESCAPE '\\'
              )
            ORDER BY game_clock_s ASC, event_id ASC
            """,
            (match_id, side),
        ).fetchall()

        # Deduplicate minimap events by turret_id (keep earliest observed clock per turret).
        by_tid: Dict[str, Tuple[float, VodEvent]] = {}
        for mev in side_mm:
            if mev.game_clock_s is None:
                continue
            mev_clk = float(mev.game_clock_s)
            tid = str((mev.payload or {}).get("turret_id") or mev.dedup_key)
            prev_m = by_tid.get(tid)
            if prev_m is None or mev_clk < prev_m[0]:
                by_tid[tid] = (mev_clk, mev)
        unique_mm: List[Tuple[float, VodEvent]] = sorted(
            by_tid.values(), key=lambda pair: (pair[0], float(pair[1].vod_time_s))
        )

        # Cluster HUD turret rows occurring close together (<= 10 s apart) so order-preserving matching
        # can verify whether lane order is uniquely determined, leaving lane NULL when ambiguous (T-0151).
        timed_hud = [r for r in hud_rows if r[1] is not None]
        clusters: List[List[Any]] = []
        for row in timed_hud:
            if not clusters or (float(row[1]) - float(clusters[-1][-1][1])) > 10.0:
                clusters.append([row])
            else:
                clusters[-1].append(row)

        used_tids: set[str] = set()
        for cluster in clusters:
            t_lo = float(cluster[0][1])
            t_hi = float(cluster[-1][1])
            cands = [
                (m_clk, mev)
                for m_clk, mev in unique_mm
                if str((mev.payload or {}).get("turret_id") or mev.dedup_key) not in used_tids
                and (t_lo - 5.0) <= m_clk <= (t_hi + 10.0)
            ]
            if not cands:
                # No minimap turret events in this part's window for this cluster: preserve prior enrichment.
                continue

            assigned_pairs: List[Tuple[int, str, Optional[VodEvent]]] = []
            if len(cluster) == 1:
                h_id, h_clk, h_pay = cluster[0]
                ranked = sorted(cands, key=lambda pair: abs(pair[0] - float(h_clk)))
                if len(ranked) == 1 or (
                    abs(ranked[1][0] - float(h_clk)) - abs(ranked[0][0] - float(h_clk)) >= 1.5
                ):
                    assigned_pairs.append((h_id, h_pay, ranked[0][1]))
                else:
                    assigned_pairs.append((h_id, h_pay, None))
            else:
                # k >= 2 turrets fell close together: only bind lanes when all k distinct turrets are observed
                # with strictly increasing timestamps matching chronological order; otherwise leave lane NULL!
                cands_sorted = sorted(cands, key=lambda pair: (pair[0], float(pair[1].vod_time_s)))
                strictly_ordered = len(cands_sorted) == len(cluster) and all(
                    cands_sorted[j][0] < cands_sorted[j + 1][0]
                    for j in range(len(cands_sorted) - 1)
                )
                within_each = strictly_ordered and all(
                    -5.0 <= (cands_sorted[j][0] - float(cluster[j][1])) <= 10.0
                    for j in range(len(cluster))
                )
                if within_each:
                    for j, (h_id, _, h_pay) in enumerate(cluster):
                        assigned_pairs.append((h_id, h_pay, cands_sorted[j][1]))
                else:
                    for h_id, _, h_pay in cluster:
                        assigned_pairs.append((h_id, h_pay, None))

            for h_id, h_pay, assigned_mev in assigned_pairs:
                merged_pay = json.loads(h_pay) if h_pay else {}
                if assigned_mev is not None and assigned_mev.payload:
                    tid = str(assigned_mev.payload.get("turret_id") or assigned_mev.dedup_key)
                    used_tids.add(tid)
                    merged_pay.update(
                        {
                            k: v
                            for k, v in assigned_mev.payload.items()
                            if k in ("turret_id", "owner_side", "lane", "tier")
                        }
                    )
                else:
                    for k in ("turret_id", "owner_side", "lane", "tier"):
                        merged_pay.pop(k, None)
                conn.execute(
                    "UPDATE vod_events SET payload_json = ? WHERE event_id = ?",
                    (json.dumps(merged_pay, sort_keys=True), h_id),
                )
        for stale_id in stale_mm_ids:
            conn.execute("DELETE FROM vod_events WHERE event_id = ?", (stale_id,))
        conn.commit()
    if fallback_turrets:
        save_events_to_db(conn, match_id, fallback_turrets)


def _select_tail_draft_indices(count: int, *, max_frames: int = 6) -> List[int]:
    """Select up to `max_frames` draft frame indices biased to the settled post-swap end of draft (T-0177)."""
    if count <= 0:
        return []
    if count <= max_frames:
        return list(range(count))
    tail_n = max(1, max_frames - 1)
    tail_start = count - tail_n
    anchor = min(tail_start - 1, max(0, int(tail_start * 0.70)))
    return [anchor, *range(tail_start, count)]


def _encode_pre_profile_frame(img_bgr) -> bytes:
    """JPEG-encode a pre-profile frame so auto mode can retain the full draft without thinning (T-0169)."""
    import cv2

    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode pre-profile buffer frame")
    return buf.tobytes()


def _decode_pre_profile_frame(payload: bytes):
    import cv2
    import numpy as np

    arr = np.frombuffer(payload, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to JPEG-decode pre-profile buffer frame")
    return img


def _hud_reading_fits_layout(h: HUDFrameReading) -> bool:
    """True when a valid gameplay HUD reading extracts plausible team gold and kills from this profile's ROIs (T-0166)."""
    bg, rg = h.blue_gold, h.red_gold
    golds_ok = (
        bg is not None
        and rg is not None
        and 500 <= bg <= 200000
        and 500 <= rg <= 200000
        and abs(bg - rg) <= 0.60 * max(bg, rg)
    )
    kills_ok = (
        h.blue_kills is not None
        and h.red_kills is not None
        and 0 <= h.blue_kills <= 40
        and 0 <= h.red_kills <= 40
    )
    return golds_ok and kills_ok


class _TrackedVisionEngine:
    """Thin proxy counting Vision reads/empties and coordinating worker restarts across real or fake engines (T-0213, T-0247)."""

    def __init__(
        self,
        inner,
        *,
        owns_inner: bool = False,
        empty_restart_threshold: int = 12,
    ) -> None:
        self._inner = inner
        self._owns_inner = owns_inner
        self._empty_restart_threshold = max(1, int(empty_restart_threshold))
        self.total_reads: int = 0
        self.empty_reads: int = 0
        self.consecutive_empty_reads: int = 0
        self.restarts: int = 0

    @property
    def timeouts(self) -> int:
        return int(getattr(self._inner, "timeouts", 0))

    def restart(self) -> None:
        if hasattr(self._inner, "restart"):
            self._inner.restart()
        self.consecutive_empty_reads = 0
        self.restarts += 1

    def close(self) -> None:
        if self._owns_inner and hasattr(self._inner, "close"):
            self._inner.close()

    def read_boxes(self, crop_bgr, *, upscale: float = 1.0):
        boxes = self._inner.read_boxes(crop_bgr, upscale=upscale)
        if crop_bgr is not None and getattr(crop_bgr, "size", 0) > 0:
            self.total_reads += 1
            if not boxes:
                self.empty_reads += 1
                self.consecutive_empty_reads += 1
                if self.consecutive_empty_reads >= self._empty_restart_threshold:
                    self.restart()
            else:
                self.consecutive_empty_reads = 0
        return boxes

    def read_boxes_uncounted(self, crop_bgr, *, upscale: float = 1.0):
        """Read a crop that often holds no text, without counting its silence as a reader fault (T-0342)."""
        return self._inner.read_boxes(crop_bgr, upscale=upscale)

    def read_crops_parallel(self, crops: Dict[str, object], *, max_workers: int = 4, upscale: float = 1.0):
        res = self._inner.read_crops_parallel(crops, max_workers=max_workers, upscale=upscale)
        for key in sorted(crops):
            crop = crops[key]
            if crop is not None and getattr(crop, "size", 0) > 0:
                self.total_reads += 1
                if not res.get(key):
                    self.empty_reads += 1
                    self.consecutive_empty_reads += 1
                else:
                    self.consecutive_empty_reads = 0
        if self.consecutive_empty_reads >= self._empty_restart_threshold:
            self.restart()
        return res


def _extract_vision_check_crops(frame_bgr: np.ndarray, profile: LayoutProfile, surface: str) -> List[np.ndarray]:
    """Return the crops Vision was asked to read on `surface` so another reader can cross-check empties."""
    h, w = frame_bgr.shape[:2]
    crops: List[np.ndarray] = []
    if surface == "draft" and "draft" in profile.groups:
        is_bottom_dock = profile.draft_layout == "bottom_dock"
        is_vertical_hero = profile.draft_card_style == "vertical_hero"
        for side in ("blue", "red"):
            key = f"{side}_picks"
            if key not in profile.groups["draft"]:
                continue
            x1, y1, x2, y2 = profile.get("draft", key).to_pixels(w, h)
            panel = frame_bgr[y1:y2, x1:x2]
            if panel.size == 0:
                continue
            ph, pw = panel.shape[:2]
            for idx in range(5):
                if is_bottom_dock:
                    cx1, cx2 = int(round(idx * pw / 5.0)), int(round((idx + 1) * pw / 5.0))
                    card = panel[:, cx1:cx2]
                else:
                    cy1, cy2 = int(round(idx * ph / 5.0)), int(round((idx + 1) * ph / 5.0))
                    card = panel[cy1:cy2, :]
                if card.size == 0:
                    continue
                if is_vertical_hero:
                    crops.append(card[int(card.shape[0] * 0.80) :, :])
                elif is_bottom_dock:
                    lo, hi = profile.draft_ign_band or (0.78, 1.0)
                    crops.append(card[int(card.shape[0] * lo) : int(round(card.shape[0] * hi)), :])
                else:
                    crops.append(card)
    elif surface == "lineup" and "lineup" in profile.groups:
        lineup = profile.groups["lineup"]
        for side in ("blue", "red"):
            key = f"{side}_cards"
            if key not in lineup:
                continue
            x1, y1, x2, y2 = lineup[key].to_pixels(w, h)
            panel = frame_bgr[y1:y2, x1:x2]
            if panel.size == 0:
                continue
            pw = panel.shape[1]
            for idx in range(5):
                cx1, cx2 = int(round(idx * pw / 5.0)), int(round((idx + 1) * pw / 5.0))
                card = panel[:, cx1:cx2]
                if card.size > 0:
                    crops.append(card[int(card.shape[0] * 0.88) :, :])
    elif surface == "hud_cards" and "hud_cards" in profile.groups:
        hc = profile.groups["hud_cards"]
        for side in ("blue", "red"):
            key = f"{side}_strip"
            if key not in hc:
                continue
            x1, y1, x2, y2 = hc[key].to_pixels(w, h)
            strip = frame_bgr[y1:y2, x1:x2]
            if strip.size == 0:
                continue
            sh = strip.shape[0]
            for idx in range(5):
                cy1, cy2 = int(round(idx * sh / 5.0)), int(round((idx + 1) * sh / 5.0))
                card = strip[cy1:cy2, :]
                if card.size > 0:
                    crops.append(card)
    elif surface == "postgame" and "postgame" in profile.groups and "stats_table" in profile.groups["postgame"]:
        x1, y1, x2, y2 = profile.get("postgame", "stats_table").to_pixels(w, h)
        tbl = frame_bgr[y1:y2, x1:x2]
        if tbl.size > 0:
            crops.append(tbl)
    return crops


def _count_other_reader_text_hits(
    crops: Sequence[Optional[np.ndarray]], rapid: RapidOCREngine, *, single_table: bool = False
) -> int:
    """Count readable alphanumeric text hits found by RapidOCR on crops where Vision returned nothing."""
    hits = 0
    for crop in crops:
        if crop is None or getattr(crop, "size", 0) == 0:
            continue
        if single_table:
            for box in rapid.detect_and_read(crop):
                if box.confidence >= 0.50 and len(re.sub(r"[^A-Za-z0-9]", "", box.text)) >= 2:
                    hits += 1
        else:
            txt, conf = rapid.read_line(crop)
            if txt and conf >= 0.50 and len(re.sub(r"[^A-Za-z0-9]", "", txt)) >= 2:
                hits += 1
            else:
                if any(
                    b.confidence >= 0.50 and len(re.sub(r"[^A-Za-z0-9]", "", b.text)) >= 2
                    for b in rapid.detect_and_read(crop)
                ):
                    hits += 1
    return hits


def _probe_profile_from_video(
    vod: str,
    registry: Dict[str, LayoutProfile],
    *,
    rapid_engine: RapidOCREngine,
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
) -> Optional[LayoutProfile]:
    """Sample several live frames across a local VOD to pick the matching layout up front (T-0212)."""
    vod_path = Path(vod)
    if not vod_path.is_file():
        return None
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(vod_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        total_dur = float(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

    eff_start = max(0.0, min(start_s, total_dur))
    eff_end = min(total_dur, eff_start + duration_s) if duration_s is not None else total_dur
    span = eff_end - eff_start
    if span <= 0.5:
        return None

    import cv2
    import numpy as np

    unique_minimap_profs: Dict[Tuple, LayoutProfile] = {}
    for prof in registry.values():
        sig = tuple(sorted((prof.groups.get("spatial") or {}).items()))
        unique_minimap_profs.setdefault(sig, prof)

    live_frames = []
    for frac in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
        ts = eff_start + span * frac
        try:
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(vod_path),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-",
                ],
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and any(
            detect_minimap_present(img, prof) for prof in unique_minimap_profs.values()
        ):
            live_frames.append(img)

    if not live_frames:
        return None
    candidates = rank_profiles_on_frames(
        live_frames,
        registry,
        rapid_engine=rapid_engine,
        competition=competition,
        region=region,
        season=season,
        title=title,
    )
    return candidates[0] if candidates else None


def analyze_match(
    vod: str,
    *,
    profile_path: str = "auto",
    profiles_dir: Path | str = "profiles",
    db_path: Optional[Path | str] = None,
    match_id: Optional[str] = None,
    fps: float = 1.0,
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
    catalog_path: Path | str = "data/catalog/catalog.json",
    heroes_dir: Path | str = "data/assets/heroes",
    spells_dir: Path | str = "data/assets/spells",
    items_dir: Path | str = "data/assets/items",
    blue_heroes: Optional[Sequence[Optional[str]]] = None,
    red_heroes: Optional[Sequence[Optional[str]]] = None,
    pyt_mode: str = "unknown",
    enable_spells: bool = True,
    enable_items: bool = True,
    enable_minimap: bool = True,
    enable_draft: bool = True,
    enable_postgame: bool = True,
    qa_out: Optional[Path | str] = None,
    qa_fps: float = 2.0,
    qa_duration_s: Optional[float] = 20.0,
    draftpicks_db: Optional[Path | str] = None,
    tournament_hint: Optional[str] = None,
    competition: Optional[str] = None,
    region: Optional[str] = None,
    season: Optional[str] = None,
    title: Optional[str] = None,
    source_url: Optional[str] = None,
    source_start_s: Optional[float] = None,
    linked_at_s: Optional[float] = None,
    published_length_s: Optional[float] = None,
    played_on: Optional[str] = None,
    auto_profiles: Sequence[Path | str] = (),
    vision_engine: Optional[AppleVisionEngine] = None,
    rapid_engine: Optional[RapidOCREngine] = None,
    _initial_profile: Optional[LayoutProfile] = None,
    _auto_registry: Optional[Dict[str, LayoutProfile]] = None,
    _tried_profiles: Optional[Sequence[str]] = None,
) -> MatchAnalysisSummary:
    """Single-pass full-match VOD analyzer decoding video ONCE across all telemetry stages.

    `source_url` is the published video when `vod` is a downloaded copy. `source_start_s` says `vod` is a slice
    cut from that second of it, so the end of `vod` is not the end of the broadcast. `linked_at_s` is the
    second of `vod` the game is published at; play that ended before it belongs to an earlier game (T-0334).
    `published_length_s` is the game's published length; it only helps to tell where the game stops and other
    footage begins (T-0335), and is never stored as a reading. `auto_profiles` are the only profiles that
    `profile_path="auto"` chooses from; by default it chooses from all of `profiles_dir` (T-0322). `played_on` is
    the day of the game; heroes that came out later are never matched (T-0338).
    """
    t0 = time.perf_counter()
    rapid = rapid_engine or RapidOCREngine()
    vision_proxy: Optional[_TrackedVisionEngine] = (
        _TrackedVisionEngine(vision_engine, owns_inner=False) if vision_engine is not None else None
    )

    def _get_vision() -> _TrackedVisionEngine:
        nonlocal vision_proxy
        if vision_proxy is None:
            vision_proxy = _TrackedVisionEngine(
                AppleVisionEngine(recognition_level="accurate", unit="line"),
                owns_inner=True,
            )
        return vision_proxy

    tried_profiles: set[str] = set(_tried_profiles or ())
    pre_selected_profile = False
    if _initial_profile is not None:
        profile: Optional[LayoutProfile] = _initial_profile
        registry: Optional[Dict[str, LayoutProfile]] = _auto_registry
        auto_mode = _auto_registry is not None
        pre_selected_profile = True
    else:
        profile = load_profile(profile_path) if profile_path.lower() != "auto" else None
        if profile is not None:
            registry = None
        elif auto_profiles:
            registry = {found.name: found for found in map(load_profile, auto_profiles)}
        else:
            registry = load_profile_registry(profiles_dir)
        auto_mode = profile is None
        if profile is None and registry is not None:
            probed = _probe_profile_from_video(
                vod,
                registry,
                rapid_engine=rapid,
                start_s=start_s,
                duration_s=duration_s,
                competition=competition,
                region=region,
                season=season,
                title=title,
            )
            if probed is not None:
                profile = probed
                pre_selected_profile = True

    resolver = HeroResolver.from_catalog(catalog_path) if Path(catalog_path).exists() else None
    portrait_matcher = (
        PortraitTemplateMatcher(heroes_dir, resolver, without=heroes_not_out_yet(played_on))
        if (resolver is not None and Path(heroes_dir).exists())
        else None
    )
    spell_matcher = SpellTemplateMatcher(spells_dir) if (enable_spells and Path(spells_dir).exists()) else None
    item_catalog = ItemCatalogIndex.from_catalog_json(catalog_path) if (enable_items and Path(catalog_path).exists()) else None
    item_matcher = (
        ItemTemplateMatcher(items_dir, item_catalog, size=32)
        if (item_catalog is not None and Path(items_dir).exists())
        else None
    )

    draft_players: List[DraftPlayerRef] = []
    prior_seed_blue_alive = False
    prior_seed_red_alive = False
    if db_path and match_id and Path(db_path).exists():
        _c = open_db(db_path)
        draft_players = load_draft_players_from_db(_c, match_id)
        prior_hud = _c.execute(
            """
            SELECT blue_turrets, red_turrets, turrets_confidence
            FROM vod_hud_frames
            WHERE match_id = ? AND is_valid = 1 AND vod_time_s <= ?
              AND (blue_turrets IS NOT NULL OR red_turrets IS NOT NULL)
            ORDER BY vod_time_s DESC
            LIMIT 1
            """,
            (match_id, start_s + 0.5),
        ).fetchone()
        if prior_hud is not None and (prior_hud[2] is None or float(prior_hud[2]) >= 0.70):
            if prior_hud[1] == 0:
                prior_seed_blue_alive = True
            if prior_hud[0] == 0:
                prior_seed_red_alive = True
        _c.close()

    initial_draft_players: List[DraftPlayerRef] = list(draft_players)
    fsm = SceneStateMachine()
    hud_reader: Optional[HUDReader] = None
    spell_tracker: Optional[MatchSpellTracker] = None
    item_detector: Optional[MatchItemToastDetector] = None
    minimap_tracker: Optional[MinimapHeroTracker] = None
    # T-0133: Always pass an explicit HudSlotMap (empty when no draft) so unmapped events store slot=NULL.
    slot_map: HudSlotMap = HudSlotMap({})

    def _init_trackers(prof: LayoutProfile) -> None:
        nonlocal hud_reader, spell_tracker, item_detector, minimap_tracker
        hud_reader = HUDReader(prof, rapid_engine=rapid)
        if enable_spells:
            spell_tracker = MatchSpellTracker(
                prof,
                matcher=spell_matcher,
                read_line_fn=rapid.read_line,
                pyt_mode=pyt_mode,
                slot_map=slot_map,
            )
        if enable_items and item_matcher is not None:
            item_detector = MatchItemToastDetector(prof, item_matcher, slot_map=slot_map)
        if enable_minimap:
            bh = list(blue_heroes) if blue_heroes is not None else [
                next((p.hero for p in draft_players if p.side == "blue" and p.slot == i), None)
                for i in range(5)
            ]
            rh = list(red_heroes) if red_heroes is not None else [
                next((p.hero for p in draft_players if p.side == "red" and p.slot == i), None)
                for i in range(5)
            ]
            minimap_tracker = MinimapHeroTracker(
                prof,
                heroes_dir,
                blue_heroes=bh,
                red_heroes=rh,
            )
            if prior_seed_blue_alive:
                minimap_tracker.turrets.seed_side_alive("blue")
            if prior_seed_red_alive:
                minimap_tracker.turrets.seed_side_alive("red")

    if profile is not None:
        _init_trackers(profile)

    raw_hud_frames: List[HUDFrameReading] = []
    all_spell_events: List[SpellEvent] = []
    all_item_events: List[ItemPurchaseEvent] = []
    all_minimap_tracks: List[MinimapTrackPoint] = []
    all_turret_events: List[VodEvent] = []
    core_events: List[VodEvent] = []
    draft_results: List[Tuple[float, DraftResult]] = []
    tail_draft_frames: List[Tuple[int, np.ndarray]] = []
    tail_draft_max_frames = 5
    lineup_result: Optional[Tuple[float, DraftResult]] = None
    postgame_result: Optional[PostGameResult] = None
    winner_reads: List[Tuple[float, str]] = []
    last_winner_try_s = -999.0
    hud_portrait_heroes: Dict[Tuple[str, int], Tuple[str, float]] = {}

    frames_decoded = 0
    valid_gameplay_frames = 0
    minimap_live_frames = 0
    unmatched_live_frames = 0
    hud_fit_frames = 0
    last_game_index = 0
    last_draft_vod_s = -999.0
    last_lineup_vod_s = -999.0
    last_postgame_try_s = -999.0
    best_postgame_filled = 0
    last_slot_map_try_s = -999.0
    slot_map_attempts = 0
    last_hud_portrait_try_s = -999.0
    hud_portrait_attempts = 0
    vision_retries = 0
    vision_failed_surfaces: List[Tuple[str, float, int]] = []
    vision_dead_surfaces: set[str] = set()
    vision_incomplete_error: Optional[str] = None
    pre_profile_buffer: List[Tuple[int, float, bytes]] = []
    saved_pre_profile_buffer: List[Tuple[int, float, bytes]] = []
    pre_profile_max_frames = 300
    pre_profile_interval_s = 2.0
    last_buf_vod_s = -999.0
    alt_candidate_frames: Dict[str, List[Tuple[int, float, object]]] = {}
    last_alt_check_vod_s = -999.0
    auto_live_sample: List[bytes] = []
    last_live_sample_vod_s = -999.0
    early_fallback_candidates: Optional[List[LayoutProfile]] = None
    early_fallback_checked = False
    top_bar_blue_tags: List[Tuple[str, float]] = []
    top_bar_red_tags: List[Tuple[str, float]] = []
    top_bar_tag_samples = 0
    last_top_bar_tag_try_s = -999.0
    game_ended_at_vod_s: Optional[float] = None
    first_postgame_vod_s: Optional[float] = None
    roster = PanelRoster()
    last_roster_try_s = -999.0

    def _collect_draft_pools() -> Tuple[List[str], List[str]]:
        b_pool: List[str] = []
        r_pool: List[str] = []
        for p in draft_players:
            h_val = p.draft_hero or p.hero
            if h_val:
                if p.side == "blue" and h_val not in b_pool:
                    b_pool.append(h_val)
                elif p.side == "red" and h_val not in r_pool:
                    r_pool.append(h_val)
        for _, dr in draft_results:
            for s in dr.blue_picks:
                if s.hero and s.hero not in b_pool:
                    b_pool.append(s.hero)
            for s in dr.red_picks:
                if s.hero and s.hero not in r_pool:
                    r_pool.append(s.hero)
        return b_pool, r_pool

    def _merge_draft_players_from_lineup(lu: DraftResult) -> None:
        nonlocal draft_players
        from draftvision.hud_slots import ign_similarity

        if not draft_players:
            draft_players = draft_players_from_result(lu, heroes_are_final=True)
            return
        updated_refs: List[DraftPlayerRef] = []
        for ref in draft_players:
            lu_side = lu.blue_picks if ref.side == "blue" else lu.red_picks
            matched_hero = ref.hero
            if ref.ign:
                best_sim = 0.0
                best_h: Optional[str] = None
                for card in lu_side:
                    if card.ign and card.hero:
                        sim = ign_similarity(ref.ign, card.ign)
                        if sim > best_sim:
                            best_sim = sim
                            best_h = card.hero
                if best_h is not None and best_sim >= 0.72:
                    matched_hero = best_h
            elif 0 <= ref.slot < len(lu_side) and lu_side[ref.slot].hero:
                matched_hero = lu_side[ref.slot].hero
            updated_refs.append(
                DraftPlayerRef(
                    side=ref.side,
                    slot=ref.slot,
                    ign=ref.ign,
                    hero=matched_hero,
                    draft_hero=ref.draft_hero,
                )
            )
        draft_players = updated_refs

    def _probe_draft_end_gap(last_d_ts: float) -> None:
        """Seek across a sparse sampling gap right after the last DRAFT frame to catch final-pick countdowns (T-0177)."""
        if (
            profile is None
            or resolver is None
            or portrait_matcher is None
            or fps >= 0.5
            or not Path(vod).is_file()
        ):
            return
        import cv2
        from draftvision.scene import detect_draft_banner_heuristic

        cap = cv2.VideoCapture(str(vod))
        if not cap.isOpened():
            return
        try:
            non_draft_streak = 0
            for step in range(1, 6):
                probe_t = last_d_ts + step * 2.5
                cap.set(cv2.CAP_PROP_POS_MSEC, probe_t * 1000.0)
                ok, p_img = cap.read()
                if not ok or p_img is None:
                    break
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC)) if hasattr(cap, "get") else 0.0
                actual_t = (pos_ms / 1000.0) if pos_ms > 0.0 else last_d_ts
                if not detect_draft_banner_heuristic(p_img, profile):
                    non_draft_streak += 1
                    if non_draft_streak >= 2:
                        break
                    continue
                non_draft_streak = 0
                d_res = _run_vision_checked(
                    "draft",
                    p_img,
                    actual_t,
                    lambda ve, _im=p_img: parse_draft_frame(
                        _im,
                        profile,
                        resolver,
                        vision_engine=ve,
                        matcher=portrait_matcher,
                    ),
                )
                if d_res is None:
                    continue
                draft_results.append((actual_t, d_res))
                n_cur = sum(
                    1
                    for s in (*d_res.blue_picks, *d_res.red_picks)
                    if s.hero is not None
                )
                if n_cur >= 10:
                    break
        finally:
            cap.release()

    def _flush_pending_draft_frames() -> None:
        nonlocal draft_players
        if not tail_draft_frames or profile is None or resolver is None or portrait_matcher is None:
            tail_draft_frames.clear()
            return
        buffered = list(tail_draft_frames)
        tail_draft_frames.clear()
        updated = False
        for res_idx, d_img in buffered:
            if 0 <= res_idx < len(draft_results):
                d_vod_s, d_res = draft_results[res_idx]
                filled = fill_draft_portraits(d_img, profile, resolver, d_res, portrait_matcher)
                draft_results[res_idx] = (d_vod_s, filled)
                updated = True
        if updated and draft_results:
            agg_cur = aggregate_draft_sequence(draft_results, resolver=resolver)
            n_picked = sum(1 for s in (*agg_cur.blue_picks, *agg_cur.red_picks) if s.hero is not None)
            if n_picked < 10:
                _probe_draft_end_gap(draft_results[-1][0])
                if vision_incomplete_error is not None:
                    return
                agg_cur = aggregate_draft_sequence(draft_results, resolver=resolver)
            draft_players = draft_players_from_result(agg_cur, heroes_are_final=False)

    def _run_vision_checked(surface: str, img_bgr, v_time_s: float, fn):
        """Run a Vision-backed parser; if every Vision crop returns empty while RapidOCR sees text,
        restart the Vision worker and retry twice; if still empty, return None so that screen is
        stored NULL and the rest of the game is kept (T-0213, T-0247, ADR-0007)."""
        nonlocal vision_retries
        assert profile is not None
        v = _get_vision()
        t_before, e_before = v.total_reads, v.empty_reads
        res = fn(v)
        d_total = v.total_reads - t_before
        d_empty = v.empty_reads - e_before
        if d_total > 0 and d_empty == d_total:
            if surface in vision_dead_surfaces:
                return None
            crops = _extract_vision_check_crops(img_bgr, profile, surface)
            rapid_hits = _count_other_reader_text_hits(crops, rapid, single_table=(surface == "postgame"))
            if rapid_hits >= 2:
                recovered = False
                for attempt in range(1, 3):
                    v.restart()
                    vision_retries += 1
                    logger.warning(
                        "Apple Vision returned 0/%d text reads on %s at t=%.1fs (RapidOCR saw %d); "
                        "restarted worker, retry %d/2",
                        d_total,
                        surface,
                        v_time_s,
                        rapid_hits,
                        attempt,
                    )
                    rt0, re0 = v.total_reads, v.empty_reads
                    res = fn(v)
                    rd_total = v.total_reads - rt0
                    rd_empty = v.empty_reads - re0
                    if rd_total > 0 and rd_empty < rd_total:
                        recovered = True
                        break
                if not recovered:
                    msg = (
                        f"Apple Vision returned no text on {surface} frame at t={v_time_s:.1f}s "
                        f"where RapidOCR read {rapid_hits} text regions (after worker restart and 2 retries)"
                    )
                    logger.error(msg)
                    vision_failed_surfaces.append((surface, v_time_s, rapid_hits))
                    vision_dead_surfaces.add(surface)
                    return None
        if surface == "draft" and profile.draft_marks:
            if not names_enough_players(res):
                return None
            crops = _extract_vision_check_crops(img_bgr, profile, "draft")
            if len(crops) == 10:
                return drop_unconfirmed_names(res, crops, rapid.read_line)
        return res

    def _process_draft_or_lineup_frame(
        img_bgr,
        f_idx: int,
        v_time_s: float,
        *,
        draft_min_interval_s: float = 4.5,
    ) -> None:
        nonlocal last_draft_vod_s, last_lineup_vod_s, draft_players, lineup_result
        assert profile is not None and hud_reader is not None
        obs_pre = observe_frame(
            img_bgr,
            profile,
            hud_reader.read_clock,
            frame_idx=f_idx,
            vod_time_s=v_time_s,
            text_reader=rapid.read_line,
        )
        if obs_pre.has_draft_ui and enable_draft and resolver is not None:
            if (v_time_s - last_draft_vod_s) >= draft_min_interval_s:
                last_draft_vod_s = v_time_s
                d_res = _run_vision_checked(
                    "draft",
                    img_bgr,
                    v_time_s,
                    lambda ve: parse_draft_frame(
                        img_bgr,
                        profile,
                        resolver,
                        vision_engine=ve,
                        matcher=portrait_matcher,
                    ),
                )
                if d_res is not None:
                    draft_results.append((v_time_s, d_res))
                    agg_cur = aggregate_draft_sequence(draft_results, resolver=resolver)
                    draft_players = draft_players_from_result(agg_cur, heroes_are_final=False)
        elif (
            obs_pre.has_lineup_ui
            and enable_draft
            and resolver is not None
            and (v_time_s - last_lineup_vod_s) >= 2.0
        ):
            cur_lu_count = (
                sum(1 for s in (*lineup_result[1].blue_picks, *lineup_result[1].red_picks) if s.hero is not None)
                if lineup_result is not None
                else 0
            )
            if cur_lu_count < 10:
                last_lineup_vod_s = v_time_s
                b_pool, r_pool = _collect_draft_pools()
                lu_res = _run_vision_checked(
                    "lineup",
                    img_bgr,
                    v_time_s,
                    lambda ve: parse_lineup_frame(
                        img_bgr,
                        profile,
                        resolver,
                        matcher=portrait_matcher,
                        vision_engine=ve,
                        blue_draft_pool=b_pool,
                        red_draft_pool=r_pool,
                    ),
                )
                if lu_res is not None:
                    lu_matched = sum(1 for s in (*lu_res.blue_picks, *lu_res.red_picks) if s.hero is not None)
                    if lu_matched >= 5 and lu_matched > cur_lu_count:
                        lineup_result = (v_time_s, lu_res)
                        _merge_draft_players_from_lineup(lu_res)

    def _replay_pre_profile_buffer(buf: Sequence[Tuple[int, float, bytes]]) -> None:
        if not buf:
            return
        span_s = buf[-1][1] - buf[0][1]
        draft_step = 4.5 if span_s >= 10.0 else 2.5
        for b_idx, b_vod_s, b_jpg in buf:
            _process_draft_or_lineup_frame(
                _decode_pre_profile_frame(b_jpg),
                b_idx,
                b_vod_s,
                draft_min_interval_s=draft_step,
            )
            if vision_incomplete_error is not None:
                return

    def _forget_game() -> None:
        """Drop everything read so far, as if the next frame were the first one of the game."""
        nonlocal lineup_result, postgame_result, best_postgame_filled, draft_players, slot_map
        nonlocal valid_gameplay_frames, minimap_live_frames, hud_fit_frames, last_game_index, last_draft_vod_s
        nonlocal last_lineup_vod_s, last_postgame_try_s, last_slot_map_try_s, slot_map_attempts, last_hud_portrait_try_s
        nonlocal roster, last_roster_try_s, last_winner_try_s
        nonlocal hud_portrait_attempts, top_bar_tag_samples, last_top_bar_tag_try_s, game_ended_at_vod_s, first_postgame_vod_s
        raw_hud_frames.clear()
        all_spell_events.clear()
        all_item_events.clear()
        all_minimap_tracks.clear()
        all_turret_events.clear()
        draft_results.clear()
        tail_draft_frames.clear()
        hud_portrait_heroes.clear()
        winner_reads.clear()
        last_winner_try_s = -999.0
        lineup_result = None
        postgame_result = None
        best_postgame_filled = 0
        draft_players = list(initial_draft_players)
        slot_map = HudSlotMap({})
        valid_gameplay_frames = 0
        minimap_live_frames = 0
        hud_fit_frames = 0
        last_game_index = 0
        last_draft_vod_s = -999.0
        last_lineup_vod_s = -999.0
        last_postgame_try_s = -999.0
        last_slot_map_try_s = -999.0
        slot_map_attempts = 0
        last_hud_portrait_try_s = -999.0
        hud_portrait_attempts = 0
        top_bar_blue_tags.clear()
        top_bar_red_tags.clear()
        top_bar_tag_samples = 0
        last_top_bar_tag_try_s = -999.0
        game_ended_at_vod_s = None
        first_postgame_vod_s = None
        roster = PanelRoster()
        last_roster_try_s = -999.0

    def _process_active_frame(img_bgr, f_idx: int, v_time_s: float):
        nonlocal valid_gameplay_frames, minimap_live_frames, hud_fit_frames
        nonlocal last_game_index, last_draft_vod_s, last_lineup_vod_s
        nonlocal last_postgame_try_s, best_postgame_filled, postgame_result
        nonlocal last_slot_map_try_s, slot_map_attempts, last_hud_portrait_try_s, hud_portrait_attempts
        nonlocal draft_players, lineup_result, slot_map
        nonlocal top_bar_tag_samples, last_top_bar_tag_try_s
        nonlocal game_ended_at_vod_s, first_postgame_vod_s, last_roster_try_s, last_winner_try_s

        assert profile is not None and hud_reader is not None
        obs = observe_frame(
            img_bgr,
            profile,
            hud_reader.read_clock,
            frame_idx=f_idx,
            vod_time_s=v_time_s,
            text_reader=rapid.read_line,
        )
        dec = fsm.step(obs)
        if dec.game_index != last_game_index and (linked_at_s is not None or published_length_s is not None):
            live_s = [f.vod_time_s for f in raw_hud_frames if f.is_valid]
            if live_s and ((linked_at_s is not None and max(live_s) < linked_at_s) or len(live_s) <= 6):
                # T-0334: play that ended before the game's published start is the previous game's. So are a few
                # frames of play right before a game starts (T-0322).
                _forget_game()
                _init_trackers(profile)
                fsm.game_index = 0
                dec = replace(dec, game_index=0)
        if dec.game_index != last_game_index:
            if spell_tracker is not None:
                spell_tracker.reset_game(game_index=dec.game_index)
            last_game_index = dec.game_index

        # T-0342: result screens print VICTORY and DEFEAT over the teams on nearly every broadcast.
        if (
            enable_postgame
            and valid_gameplay_frames > 0
            and not obs.has_minimap
            and not obs.has_draft_ui
            and v_time_s - last_winner_try_s >= 2.0
        ):
            last_winner_try_s = v_time_s
            won = read_winner_side(img_bgr, _get_vision().read_boxes_uncounted)
            if won is not None:
                winner_reads.append((v_time_s, won))

        # T-0300 Replay Guard: once the game reaches its end boundary (POST_GAME or an end-of-game
        # screen after live play), no frame at or after that boundary may add rows to vod_hud_frames,
        # vod_events, vod_spell_events, vod_item_purchases, or vod_minimap_tracks.
        if valid_gameplay_frames > 0:
            if dec.scene == "POST_GAME":
                if first_postgame_vod_s is None:
                    first_postgame_vod_s = v_time_s
                if game_ended_at_vod_s is None:
                    game_ended_at_vod_s = v_time_s
            elif game_ended_at_vod_s is None and not dec.is_valid and profile.postgame_screens:
                pg_probe = classify_postgame_frame(img_bgr, profile, rapid.read_line, vod_time_s=v_time_s)
                if pg_probe.screen_type != "other":
                    game_ended_at_vod_s = v_time_s

        if game_ended_at_vod_s is not None and v_time_s >= game_ended_at_vod_s:
            if tail_draft_frames:
                _flush_pending_draft_frames()
            if (
                dec.scene == "POST_GAME"
                and enable_postgame
                and best_postgame_filled < 40
                and (v_time_s - last_postgame_try_s) >= 3.0
            ):
                if "postgame" in profile.groups and "stats_table" in profile.groups["postgame"]:
                    last_postgame_try_s = v_time_s
                    b_pool_pg, r_pool_pg = _collect_draft_pools()
                    cand_pg = _run_vision_checked(
                        "postgame",
                        img_bgr,
                        v_time_s,
                        lambda ve: parse_postgame_frame(
                            img_bgr,
                            profile,
                            vision_engine=ve,
                            rapid_engine=rapid,
                            resolver=resolver,
                            portrait_matcher=portrait_matcher,
                            blue_draft_pool=b_pool_pg or None,
                            red_draft_pool=r_pool_pg or None,
                        ),
                    )
                    if cand_pg is not None:
                        cand_filled = count_postgame_core_values(cand_pg)
                        if cand_filled >= 4 and cand_filled > best_postgame_filled:
                            postgame_result = cand_pg
                            best_postgame_filled = cand_filled
            return obs, dec, False

        hud_reading = hud_reader.read_frame(img_bgr, dec)
        raw_hud_frames.append(hud_reading)

        is_live_minimap = bool(
            obs.has_minimap
            and not (
                obs.has_draft_ui
                or obs.has_lineup_ui
                or obs.has_postgame_ui
                or obs.has_replay_badge
                or obs.has_pause_ui
            )
        )
        if is_live_minimap:
            minimap_live_frames += 1

        if dec.scene == "DRAFT" and enable_draft and resolver is not None and valid_gameplay_frames < 3:
            # Run fast OCR-only draft parsing live at >= 4.5s intervals and keep the last 5 lossless
            # frames in RAM so heavy portrait/ban template matching only runs on the settled end of draft (T-0177).
            # Gate on `valid_gameplay_frames < 3` so post-gameplay/pause false DRAFT detections never
            # overwrite the real pre-game draft.
            if (v_time_s - last_draft_vod_s) >= 4.5:
                last_draft_vod_s = v_time_s
                d_res = _run_vision_checked(
                    "draft",
                    img_bgr,
                    v_time_s,
                    lambda ve: parse_draft_frame(
                        img_bgr,
                        profile,
                        resolver,
                        vision_engine=ve,
                        matcher=None,
                    ),
                )
                if d_res is not None:
                    res_idx = len(draft_results)
                    draft_results.append((v_time_s, d_res))
                    if portrait_matcher is not None:
                        n_igns = sum(1 for s in (*d_res.blue_picks, *d_res.red_picks) if s.ign)
                        if not tail_draft_frames or n_igns >= 3 or d_res.blue_team or d_res.red_team:
                            if len(tail_draft_frames) >= tail_draft_max_frames:
                                tail_draft_frames.pop(0)
                            tail_draft_frames.append((res_idx, img_bgr.copy()))
                    agg_cur = aggregate_draft_sequence(draft_results, resolver=resolver)
                    draft_players = draft_players_from_result(agg_cur, heroes_are_final=False)
        elif tail_draft_frames and dec.scene in ("LOADING", "IN_GAME", "SCOREBOARD", "POST_GAME"):
            _flush_pending_draft_frames()

        if (
            dec.scene == "LOADING"
            and dec.reason == "lineup_ui"
            and enable_draft
            and resolver is not None
            and (v_time_s - last_lineup_vod_s) >= 2.0
        ):
            cur_lu_count = (
                sum(1 for s in (*lineup_result[1].blue_picks, *lineup_result[1].red_picks) if s.hero is not None)
                if lineup_result is not None
                else 0
            )
            if cur_lu_count < 10:
                last_lineup_vod_s = v_time_s
                b_pool, r_pool = _collect_draft_pools()
                lu_res = _run_vision_checked(
                    "lineup",
                    img_bgr,
                    v_time_s,
                    lambda ve: parse_lineup_frame(
                        img_bgr,
                        profile,
                        resolver,
                        matcher=portrait_matcher,
                        vision_engine=ve,
                        blue_draft_pool=b_pool,
                        red_draft_pool=r_pool,
                    ),
                )
                if lu_res is not None:
                    lu_matched = sum(1 for s in (*lu_res.blue_picks, *lu_res.red_picks) if s.hero is not None)
                    # Require >= 5 matched heroes so a false LOADING frame (e.g. desk/intro at t=0) never locks lineup (T-0164).
                    if lu_matched >= 5 and lu_matched > cur_lu_count:
                        lineup_result = (v_time_s, lu_res)
                        _merge_draft_players_from_lineup(lu_res)

        if (
            dec.scene == "POST_GAME"
            and enable_postgame
            and best_postgame_filled < 40
            and (v_time_s - last_postgame_try_s) >= 3.0
        ):
            if "postgame" in profile.groups and "stats_table" in profile.groups["postgame"]:
                last_postgame_try_s = v_time_s
                b_pool_pg, r_pool_pg = _collect_draft_pools()
                cand_pg = _run_vision_checked(
                    "postgame",
                    img_bgr,
                    v_time_s,
                    lambda ve: parse_postgame_frame(
                        img_bgr,
                        profile,
                        vision_engine=ve,
                        rapid_engine=rapid,
                        resolver=resolver,
                        portrait_matcher=portrait_matcher,
                        blue_draft_pool=b_pool_pg or None,
                        red_draft_pool=r_pool_pg or None,
                    ),
                )
                if cand_pg is not None:
                    cand_filled = count_postgame_core_values(cand_pg)
                    # Reject empty/MVP transition frames (< 4 stats) and upgrade to the most complete results frame (T-0165).
                    if cand_filled >= 4 and cand_filled > best_postgame_filled:
                        postgame_result = cand_pg
                        best_postgame_filled = cand_filled

        if dec.is_valid and dec.scene in ("IN_GAME", "SCOREBOARD"):
            if valid_gameplay_frames == 0:
                # T-0334: a results screen shown before play belongs to the previous game of the broadcast.
                postgame_result = None
                best_postgame_filled = 0
            valid_gameplay_frames += 1
            if _hud_reading_fits_layout(hud_reading):
                hud_fit_frames += 1
            # T-0248: Sample in-game top-bar team tags for cross-screen team confirmation.
            tb_group = profile.groups.get("top_bar") or {}
            if (
                (enable_draft or enable_postgame)
                and "blue_team_tag" in tb_group
                and "red_team_tag" in tb_group
                and top_bar_tag_samples < 5
                and (top_bar_tag_samples == 0 or (v_time_s - last_top_bar_tag_try_s) >= 20.0)
            ):
                last_top_bar_tag_try_s = v_time_s
                top_bar_tag_samples += 1
                tb_b, tb_r = read_top_bar_team_tags(img_bgr, profile, vision_engine=_get_vision())
                if tb_b is not None:
                    top_bar_blue_tags.append(tb_b)
                if tb_r is not None:
                    top_bar_red_tags.append(tb_r)
            # T-0331: a video that opens on live play shows its players only on the side panels.
            if (
                enable_draft
                and not draft_players
                and roster.wants_more()
                and (v_time_s - last_roster_try_s) >= 20.0
            ):
                last_roster_try_s = v_time_s
                panel_names = _run_vision_checked(
                    "hud_cards",
                    img_bgr,
                    v_time_s,
                    lambda ve: extract_hud_card_igns(img_bgr, profile, vision_engine=ve),
                )
                roster.observe(img_bgr, profile, names=panel_names or {}, portrait_matcher=portrait_matcher)
                slot_map = roster.slot_map()
                if spell_tracker is not None:
                    spell_tracker.apply_slot_map(slot_map)
                if item_detector is not None:
                    item_detector.apply_slot_map(slot_map)

            # T-0133 / T-0247: Retry unresolved HUD cards with backoff so long 1 fps runs never spam
            # hundreds of redundant Vision calls when a slot stays unreadable.
            hud_card_interval = 2.0 if slot_map_attempts < 8 else 15.0
            if (
                draft_players
                and slot_map.resolved_count() < 10
                and slot_map_attempts < 20
                and (v_time_s - last_slot_map_try_s) >= hud_card_interval
            ):
                last_slot_map_try_s = v_time_s
                slot_map_attempts += 1
                updated_slot_map = _run_vision_checked(
                    "hud_cards",
                    img_bgr,
                    v_time_s,
                    lambda ve: merge_hud_slot_mapping(
                        slot_map,
                        img_bgr,
                        profile,
                        draft_players,
                        vision_engine=ve,
                    ),
                )
                if updated_slot_map is not None:
                    slot_map = updated_slot_map
                    if spell_tracker is not None:
                        spell_tracker.apply_slot_map(slot_map)
                    if item_detector is not None:
                        item_detector.apply_slot_map(slot_map)

            mapped_missing_hero = sum(
                1 for b in slot_map.bindings.values() if b.canonical_slot is not None and b.hero is None
            )
            if (
                draft_players
                and portrait_matcher is not None
                and slot_map.resolved_count() > 0
                and mapped_missing_hero > 0
                and hud_portrait_attempts < 6
                and (
                    hud_portrait_attempts == 0
                    or (v_time_s - last_hud_portrait_try_s) >= 15.0
                )
            ):
                b_pool, r_pool = _collect_draft_pools()
                hud_portrait_attempts += 1
                last_hud_portrait_try_s = v_time_s
                newly_resolved = resolve_played_heroes_from_hud_portraits(
                    img_bgr,
                    profile,
                    slot_map,
                    portrait_matcher=portrait_matcher,
                    blue_draft_pool=b_pool,
                    red_draft_pool=r_pool,
                )
                if newly_resolved:
                    hud_portrait_heroes.update(newly_resolved)
                    # Propagate newly resolved played heroes into draft_players so later slot_map retries keep them.
                    by_canon = {
                        (side, slot_map.canonical_slot(side, h_slot)): h_name
                        for (side, h_slot), (h_name, _) in hud_portrait_heroes.items()
                        if slot_map.canonical_slot(side, h_slot) is not None
                    }
                    if by_canon and draft_players:
                        draft_players = [
                            DraftPlayerRef(
                                side=p.side,
                                slot=p.slot,
                                ign=p.ign,
                                hero=p.hero or by_canon.get((p.side, p.slot)),
                                draft_hero=p.draft_hero,
                            )
                            for p in draft_players
                        ]
                    if spell_tracker is not None:
                        spell_tracker.apply_slot_map(slot_map)
                    if item_detector is not None:
                        item_detector.apply_slot_map(slot_map)

        if spell_tracker is not None:
            _, sp_evs = spell_tracker.process_frame(
                img_bgr,
                scene=dec.scene,
                vod_time_s=v_time_s,
                game_clock_s=dec.game_clock_s,
            )
            all_spell_events.extend(sp_evs)

        if item_detector is not None:
            it_evs = item_detector.scan_frame(
                img_bgr,
                scene=dec.scene,
                is_valid=dec.is_valid,
                vod_time_s=v_time_s,
                game_clock_s=dec.game_clock_s,
            )
            all_item_events.extend(it_evs)

        if minimap_tracker is not None:
            if dec.is_valid and raw_hud_frames:
                last_hud = raw_hud_frames[-1]
                if last_hud.turrets_confidence is None or float(last_hud.turrets_confidence) >= 0.70:
                    if last_hud.red_turrets == 0:
                        minimap_tracker.turrets.seed_side_alive("blue")
                    if last_hud.blue_turrets == 0:
                        minimap_tracker.turrets.seed_side_alive("red")
            pts, t_evs = minimap_tracker.process_frame(
                img_bgr,
                scene=dec.scene,
                is_valid=dec.is_valid,
                vod_time_s=v_time_s,
                game_clock_s=dec.game_clock_s,
                slot_map=slot_map,
            )
            all_minimap_tracks.extend(pts)
            all_turret_events.extend(t_evs)

        return obs, dec, is_live_minimap

    for frame in stream_frames(vod, fps=fps, start_s=start_s, duration_s=duration_s):
        frames_decoded += 1
        if profile is None and registry is not None:
            matched, tried = detect_profile_from_frame(
                frame.image_bgr,
                registry,
                rapid_engine=rapid,
                competition=competition,
                region=region,
                season=season,
                title=title,
            )
            if matched is None:
                unmatched_live_frames += any(t.has_minimap for t in tried)
                if (frame.vod_time_s - last_buf_vod_s) >= pre_profile_interval_s:
                    if len(pre_profile_buffer) >= pre_profile_max_frames:
                        pre_profile_buffer.pop(0)
                    last_buf_vod_s = frame.vod_time_s
                    pre_profile_buffer.append(
                        (frame.index, frame.vod_time_s, _encode_pre_profile_frame(frame.image_bgr))
                    )
                continue
            profile = matched
            _init_trackers(profile)
            saved_pre_profile_buffer = list(pre_profile_buffer)
            _replay_pre_profile_buffer(pre_profile_buffer)
            pre_profile_buffer.clear()
            if vision_incomplete_error is not None:
                break

        obs, dec, is_live_minimap = _process_active_frame(
            frame.image_bgr, frame.index, frame.vod_time_s
        )
        if vision_incomplete_error is not None:
            break

        if auto_mode:
            if is_live_minimap:
                if len(auto_live_sample) < 5 or (frame.vod_time_s - last_live_sample_vod_s) >= 20.0:
                    last_live_sample_vod_s = frame.vod_time_s
                    auto_live_sample.append(_encode_pre_profile_frame(frame.image_bgr))
                    # Keep a bounded representative sample spread across the full game, not just early frames (T-0253).
                    if len(auto_live_sample) > 16:
                        del auto_live_sample[1::2]

            if (
                not early_fallback_checked
                and registry is not None
                and profile is not None
                and minimap_live_frames >= 30
                and hud_fit_frames == 0
                and len(auto_live_sample) >= 5
            ):
                early_fallback_checked = True
                probe_imgs = [_decode_pre_profile_frame(b) for b in auto_live_sample]
                probe_cands = rank_profiles_on_frames(
                    probe_imgs,
                    registry,
                    rapid_engine=rapid,
                    competition=competition,
                    region=region,
                    season=season,
                    title=title,
                    exclude_names=sorted(tried_profiles | {profile.name}),
                )
                if probe_cands:
                    early_fallback_candidates = probe_cands
                    break

        # In --profile auto mode, recover when a brief pre-overlay raw spectator segment
        # locked the wrong layout from 1 frame and the real broadcast overlay dominates live play (T-0166).
        # Skip when profile was already multi-frame pre-selected: wiping mid-stream loses parsed draft
        # frames (saved_pre_profile_buffer is empty), and T-0212 full-pass retry handles real mismatches cleanly.
        if (
            auto_mode
            and not pre_selected_profile
            and registry is not None
            and profile is not None
            and is_live_minimap
            and not dec.is_valid
            and valid_gameplay_frames <= int(max(15.0 * fps, 15))
            and (frame.vod_time_s - last_alt_check_vod_s) >= min(1.0, 1.0 / max(fps, 0.25))
        ):
            last_alt_check_vod_s = frame.vod_time_s
            alt_matched, _ = detect_profile_from_frame(
                frame.image_bgr,
                registry,
                rapid_engine=rapid,
                competition=competition,
                region=region,
                season=season,
                title=title,
            )
            if (
                alt_matched is not None
                and alt_matched.name != profile.name
                and alt_matched.name not in tried_profiles
            ):
                cand_list = alt_candidate_frames.setdefault(alt_matched.name, [])
                if len(cand_list) < 32:
                    cand_list.append((frame.index, frame.vod_time_s, frame.image_bgr.copy()))
                if len(cand_list) >= max(2, valid_gameplay_frames + 1):
                    replay_frames = list(cand_list)
                    alt_candidate_frames.clear()
                    profile = alt_matched
                    fsm = SceneStateMachine()
                    _forget_game()
                    _init_trackers(profile)
                    _replay_pre_profile_buffer(saved_pre_profile_buffer)
                    for c_idx, c_vod_s, c_img in replay_frames:
                        _process_active_frame(c_img, c_idx, c_vod_s)

    if tail_draft_frames and vision_incomplete_error is None:
        _flush_pending_draft_frames()

    def _drop_footage_after_game() -> None:
        """Forget everything read from the first second that no longer shows this game (T-0335)."""
        cut_s = footage_after_game_s(raw_hud_frames, published_length_s=published_length_s)
        if cut_s is None:
            return
        raw_hud_frames[:] = [f for f in raw_hud_frames if f.vod_time_s < cut_s]
        all_spell_events[:] = [e for e in all_spell_events if e.vod_time_s < cut_s]
        all_item_events[:] = [e for e in all_item_events if e.vod_time_s < cut_s]
        all_minimap_tracks[:] = [t for t in all_minimap_tracks if t.vod_time_s < cut_s]
        all_turret_events[:] = [e for e in all_turret_events if e.vod_time_s < cut_s]

    _drop_footage_after_game()
    winner_side = winner_after_play(
        winner_reads, max((f.vod_time_s for f in raw_hud_frames if f.is_valid), default=None)
    )

    # T-0252: On sparse runs (< 0.5 fps) over a local video file, probe the final seconds after the
    # last valid live gameplay frame at 0.5 s spacing so late base-push kills and turrets that fall
    # between 10 s frames are captured with real decoded timestamps and confirmed by smoothing.
    if (
        fps < 0.5
        and vision_incomplete_error is None
        and profile is not None
        and hud_reader is not None
        and valid_gameplay_frames > 0
        and Path(vod).is_file()
    ):
        last_live_candidates = [f for f in raw_hud_frames if f.is_valid]
        if last_live_candidates:
            last_live_f = max(last_live_candidates, key=lambda f: f.vod_time_s)
            later_pg_s = [
                f.vod_time_s
                for f in raw_hud_frames
                if f.scene == "POST_GAME" and f.vod_time_s > last_live_f.vod_time_s
            ]
            if first_postgame_vod_s is not None and first_postgame_vod_s > last_live_f.vod_time_s:
                later_pg_s.append(first_postgame_vod_s)
            max_span_s = min(20.0, max(12.0, (1.5 / max(fps, 0.05))))
            probe_end_s = min(min(later_pg_s), last_live_f.vod_time_s + max_span_s) if later_pg_s else (last_live_f.vod_time_s + max_span_s)
            if duration_s is not None:
                probe_end_s = min(probe_end_s, start_s + duration_s)

            import cv2 as _cv2

            cap_tail = _cv2.VideoCapture(str(vod))
            tail_readings: List[HUDFrameReading] = []
            try:
                if cap_tail.isOpened():
                    non_live_streak = 0
                    step_s = 0.5
                    t_seek = last_live_f.vod_time_s + step_s
                    last_probed_ts = last_live_f.vod_time_s
                    last_tail_clock_s = last_live_f.game_clock_s
                    while t_seek <= probe_end_s + 0.01:
                        cap_tail.set(_cv2.CAP_PROP_POS_MSEC, t_seek * 1000.0)
                        ok_t, img_t = cap_tail.read()
                        if not ok_t or img_t is None:
                            break
                        get_prop = getattr(cap_tail, "get", None)
                        pos_ms = get_prop(_cv2.CAP_PROP_POS_MSEC) if callable(get_prop) else 0.0
                        actual_ts = round(pos_ms / 1000.0, 3) if pos_ms and pos_ms > 0.0 else round(t_seek, 3)
                        t_seek += step_s
                        if actual_ts <= last_probed_ts + 0.2:
                            continue
                        last_probed_ts = actual_ts
                        obs_t = observe_frame(
                            img_t,
                            profile,
                            hud_reader.read_clock,
                            frame_idx=-1,
                            vod_time_s=actual_ts,
                            text_reader=rapid.read_line,
                        )
                        if obs_t.has_postgame_ui or obs_t.has_draft_ui:
                            break
                        is_live_tail = (
                            obs_t.has_minimap
                            and obs_t.clock_s is not None
                            and obs_t.clock_s >= (last_tail_clock_s or 0.0)  # not a misread or a replay (T-0322)
                            and not obs_t.has_pause_ui
                            and not obs_t.has_replay_badge
                        )
                        if not is_live_tail:
                            non_live_streak += 1
                            if non_live_streak >= 3:
                                break
                            continue
                        non_live_streak = 0
                        last_tail_clock_s = obs_t.clock_s
                        dec_t = SceneDecision(
                            frame_idx=-1,
                            vod_time_s=actual_ts,
                            scene="SCOREBOARD" if obs_t.has_scoreboard else "IN_GAME",
                            is_valid=True,
                            game_index=last_live_f.game_index,
                            game_clock_s=obs_t.clock_s,
                            clock_confidence=obs_t.clock_confidence,
                            high_water_clock_s=obs_t.clock_s,
                            reason="tail_probe",
                        )
                        tail_readings.append(hud_reader.read_frame(img_t, dec_t))
            finally:
                cap_tail.release()

            if tail_readings:
                existing_ts = {round(f.vod_time_s, 2) for f in raw_hud_frames}
                new_tail = [f for f in tail_readings if round(f.vod_time_s, 2) not in existing_ts]
                if new_tail:
                    raw_hud_frames.extend(new_tail)
                    raw_hud_frames.sort(key=lambda f: f.vod_time_s)
                    valid_gameplay_frames += len(new_tail)

    # T-0300: Sample the end-of-game window at >= 1 fps for cheap layout classification only
    # (never touches vod_hud_frames, vod_events, vod_spell_events, vod_item_purchases, or vod_minimap_tracks).
    postgame_scan: Optional[PostgameWindowScan] = None
    if (
        enable_postgame
        and vision_incomplete_error is None
        and profile is not None
        and profile.postgame_screens
        and (valid_gameplay_frames > 0 or postgame_result is not None)
        and Path(vod).is_file()
        and Path(vod).stat().st_size > 0
    ):
        live_ts = [f.vod_time_s for f in raw_hud_frames if f.is_valid]
        pg_win_start = max(live_ts) if live_ts else float(start_s)
        pg_win_end = (start_s + duration_s) if duration_s is not None else None
        postgame_scan = scan_postgame_window(
            vod,
            profile,
            window_start_s=pg_win_start,
            text_reader=rapid.read_line,
            scan_fps=1.0,
            max_end_s=pg_win_end,
            sampled_to_eof=(duration_s is None and source_start_s is None),
            scoreboard_read=(postgame_result is not None),
            damage_read=False,
            mvp_read=False,
        )

    postgame_items_res: Optional[ScoreboardItemsResult] = None
    if (
        postgame_scan is not None
        and postgame_result is not None
        and profile is not None
        and profile.postgame_items
    ):
        sb_item_frames = postgame_scan.best_frames.get("scoreboard") or []
        if len(sb_item_frames) >= 2:
            pg_item_matcher = build_default_item_matcher(
                profile,
                catalog_path=catalog_path,
                catalog_icons_dir=items_dir,
            )
            if pg_item_matcher is not None:
                gold_by_row = {(r.side, r.slot): r.gold for r in postgame_result.rows}
                postgame_items_res = read_scoreboard_final_items(
                    sb_item_frames,
                    profile,
                    pg_item_matcher,
                    player_gold_by_row=gold_by_row,
                )
                for qa_msg in postgame_items_res.qa_warnings:
                    logger.info("QA [%s]: %s", match_id, qa_msg)

    vision_empty_reads = vision_proxy.empty_reads if vision_proxy is not None else 0
    vision_timeouts = vision_proxy.timeouts if vision_proxy is not None else 0
    if vision_proxy is not None:
        vision_proxy.close()

    has_any_kept_game_data = (
        valid_gameplay_frames > 0
        or bool(draft_results)
        or lineup_result is not None
        or postgame_result is not None
    )
    if vision_failed_surfaces and not has_any_kept_game_data:
        f_surf, f_ts, f_hits = vision_failed_surfaces[0]
        vision_incomplete_error = (
            f"Apple Vision returned no text on {f_surf} frame at t={f_ts:.1f}s "
            f"where RapidOCR read {f_hits} text regions (after worker restart and 2 retries)"
        )

    layout_error: Optional[str] = None
    if vision_incomplete_error is not None:
        return MatchAnalysisSummary(
            match_id=match_id,
            profile=profile.name if profile else None,
            frames_decoded=frames_decoded,
            valid_gameplay_frames=valid_gameplay_frames,
            draft_frames_parsed=len(draft_results) + (1 if lineup_result is not None else 0),
            postgame_frames_parsed=1 if postgame_result is not None else 0,
            hud_slot_map_resolved=slot_map.resolved_count(),
            core_events=0,
            spell_events=0,
            item_purchases=0,
            minimap_tracks=0,
            minimap_visible_tracks=0,
            turret_events=0,
            draftpicks_game_key=None,
            qa_out=None,
            elapsed_s=round(time.perf_counter() - t0, 2),
            vision_empty_reads=vision_empty_reads,
            vision_retries=vision_retries,
            vision_timeouts=vision_timeouts,
            incomplete=True,
            error=vision_incomplete_error,
        )
    if profile is None or (
        valid_gameplay_frames == 0 and not draft_results and lineup_result is None and postgame_result is None
    ):
        layout_error = "No valid gameplay, draft, or post-game frames detected (check layout profile or VOD range)"
    elif minimap_live_frames >= 5 and (
        (valid_gameplay_frames > 0 and (hud_fit_frames == 0 or (hud_fit_frames / valid_gameplay_frames) < 0.25))
        or (hud_fit_frames / minimap_live_frames) < 0.15
    ):
        layout_error = (
            f"Layout profile {profile.name!r} does not fit live gameplay frames "
            f"({hud_fit_frames}/{minimap_live_frames} live frames matched top-bar HUD; "
            f"use --profile auto or verify layout)"
        )

    if layout_error is not None and auto_mode and registry is not None:
        next_tried = set(tried_profiles)
        if profile is not None:
            next_tried.add(profile.name)
        if early_fallback_candidates is not None:
            candidates = [p for p in early_fallback_candidates if p.name not in next_tried]
        else:
            # T-0253: Score fallback candidates on live gameplay frames ONLY (never interview/draft/desk frames).
            sample_imgs = [_decode_pre_profile_frame(b) for b in auto_live_sample]
            candidates = rank_profiles_on_frames(
                sample_imgs,
                registry,
                rapid_engine=rapid,
                competition=competition,
                region=region,
                season=season,
                title=title,
                exclude_names=sorted(next_tried),
            )
        if candidates:
            next_prof = candidates[0]
            next_tried.add(next_prof.name)
            logger.info(
                "Auto-profile fallback: %s failed live fit (%s); retrying with %s",
                profile.name if profile else "none",
                layout_error,
                next_prof.name,
            )
            return analyze_match(
                vod,
                profile_path="auto",
                profiles_dir=profiles_dir,
                db_path=db_path,
                match_id=match_id,
                fps=fps,
                start_s=start_s,
                duration_s=duration_s,
                catalog_path=catalog_path,
                heroes_dir=heroes_dir,
                spells_dir=spells_dir,
                items_dir=items_dir,
                blue_heroes=blue_heroes,
                red_heroes=red_heroes,
                pyt_mode=pyt_mode,
                enable_spells=enable_spells,
                enable_items=enable_items,
                enable_minimap=enable_minimap,
                enable_draft=enable_draft,
                enable_postgame=enable_postgame,
                qa_out=qa_out,
                qa_fps=qa_fps,
                qa_duration_s=qa_duration_s,
                draftpicks_db=draftpicks_db,
                tournament_hint=tournament_hint,
                competition=competition,
                region=region,
                season=season,
                title=title,
                source_url=source_url,
                source_start_s=source_start_s,
                linked_at_s=linked_at_s,
                published_length_s=published_length_s,
                played_on=played_on,
                vision_engine=vision_engine,
                rapid_engine=rapid,
                _initial_profile=next_prof,
                _auto_registry=registry,
                _tried_profiles=sorted(next_tried),
            )

    if layout_error is not None or profile is None:
        return MatchAnalysisSummary(
            match_id=match_id,
            profile=profile.name if profile else None,
            frames_decoded=frames_decoded,
            valid_gameplay_frames=valid_gameplay_frames,
            draft_frames_parsed=len(draft_results) + (1 if lineup_result is not None else 0),
            postgame_frames_parsed=1 if postgame_result is not None else 0,
            hud_slot_map_resolved=slot_map.resolved_count(),
            core_events=0,
            spell_events=0,
            item_purchases=0,
            minimap_tracks=0,
            minimap_visible_tracks=0,
            turret_events=0,
            draftpicks_game_key=None,
            qa_out=None,
            elapsed_s=round(time.perf_counter() - t0, 2),
            vision_empty_reads=vision_empty_reads,
            vision_retries=vision_retries,
            vision_timeouts=vision_timeouts,
            incomplete=False,
            unknown_layout=max(minimap_live_frames, unmatched_live_frames) >= 5,
            error=layout_error or "No layout profile resolved",
        )

    smoothed = smooth_hud_series(raw_hud_frames)
    core_events = extract_core_events(smoothed)

    # Reconcile post-game stats against final valid HUD reading if both were observed.
    if postgame_result is not None:
        valid_huds = [f for f in smoothed if f.is_valid]
        if valid_huds:
            last_h = valid_huds[-1]
            postgame_result = reconcile_postgame_with_hud(
                postgame_result,
                hud_blue_kills=last_h.blue_kills,
                hud_red_kills=last_h.red_kills,
                hud_blue_gold=last_h.blue_gold,
                hud_red_gold=last_h.red_gold,
            )

    dp_game_key: Optional[str] = None
    qa_written: Optional[str] = None
    git_commit, git_dirty = get_code_provenance()

    if db_path and match_id:
        conn = open_db(db_path)
        try:
            ensure_match_row(conn, match_id, source_url=source_url or vod, profile_name=profile.name)
            conn.execute(
                """
                UPDATE vod_matches
                SET profile_name = ?, source_start_s = ?, git_commit = ?, git_dirty = ?,
                    pg_scoreboard_state = ?, pg_damage_state = ?, pg_mvp_state = ?,
                    winner_side = COALESCE(?, winner_side)
                WHERE match_id = ?
                """,
                (
                    profile.name,
                    source_start_s,
                    git_commit,
                    git_dirty,
                    postgame_scan.pg_scoreboard_state if postgame_scan is not None else None,
                    postgame_scan.pg_damage_state if postgame_scan is not None else None,
                    postgame_scan.pg_mvp_state if postgame_scan is not None else None,
                    winner_side,
                    match_id,
                ),
            )
            conn.commit()
            agg_draft = None
            lu_res = None
            if draft_results:
                agg_draft = aggregate_draft_sequence(draft_results, resolver=resolver)
                save_draft_to_db(
                    conn,
                    match_id,
                    agg_draft,
                    vod_time_s=draft_results[-1][0],
                    profile_name=profile.name,
                    source_url=source_url or vod,
                    heroes_are_final=False,
                )
            if lineup_result is not None:
                lu_t, lu_res = lineup_result
                save_lineup_to_db(
                    conn,
                    match_id,
                    lu_res,
                    vod_time_s=lu_t,
                    profile_name=profile.name,
                    source_url=source_url or vod,
                )
            if hud_portrait_heroes:
                used_heroes = {
                    r[0]
                    for r in conn.execute(
                        "SELECT hero FROM vod_players WHERE match_id = ? AND hero IS NOT NULL",
                        (match_id,),
                    ).fetchall()
                }
                for (side, hud_slot), (hero_name, hero_conf) in hud_portrait_heroes.items():
                    c_slot = slot_map.canonical_slot(side, hud_slot)
                    if c_slot is None or hero_name in used_heroes:
                        continue
                    cur = conn.execute(
                        """
                        UPDATE vod_players
                        SET hero = COALESCE(hero, ?),
                            hero_confidence = COALESCE(hero_confidence, ?)
                        WHERE match_id = ? AND side = ? AND slot = ? AND hero IS NULL
                        """,
                        (hero_name, hero_conf, match_id, side, c_slot),
                    )
                    if cur.rowcount > 0:
                        used_heroes.add(hero_name)
                conn.commit()
            with conn:
                save_hud_frames_to_db(conn, match_id, raw_hud_frames, commit=False)
            core_events = rebuild_derived_events(conn, match_id)
            if not draft_players:
                roster.save_to_db(conn, match_id)
            if slot_map.resolved_count() > 0:
                slot_map.save_to_db(conn, match_id)
            if enable_spells and spell_tracker is not None:
                span_hi = start_s + duration_s if duration_s is not None else float("inf")
                save_spell_events_to_db(
                    conn,
                    match_id,
                    all_spell_events,
                    vod_span=(start_s, span_hi),
                )
            if enable_items and item_detector is not None:
                span_hi = start_s + duration_s if duration_s is not None else float("inf")
                save_item_purchases_to_db(conn, match_id, all_item_events, vod_span=(start_s, span_hi))
            if all_minimap_tracks:
                save_minimap_tracks_to_db(conn, match_id, all_minimap_tracks)
            reconcile_turret_events_in_db(conn, match_id, all_turret_events)
            pg_slots = None
            if postgame_result is not None:
                pg_slots = save_postgame_to_db(conn, match_id, postgame_result)
                if postgame_items_res is not None and postgame_items_res.slots_by_row and pg_slots:
                    for (item_side, visual_row), item_slots in postgame_items_res.slots_by_row.items():
                        mapped = pg_slots.get((item_side, visual_row))
                        target_slot = mapped[0] if mapped is not None else None
                        if target_slot is not None:
                            conn.execute(
                                """
                                UPDATE vod_player_postgame
                                SET final_items_json = ?
                                WHERE match_id = ? AND side = ? AND slot = ?
                                """,
                                (json.dumps(item_slots), match_id, item_side, target_slot),
                            )
                added_tail_kills = reconcile_final_kills_from_postgame(conn, match_id)
                if added_tail_kills:
                    core_events = [*core_events, *added_tail_kills]
            reconcile_played_heroes(conn, match_id)
            reconcile_player_igns(
                conn,
                match_id,
                draft=agg_draft,
                lineup=lu_res,
                postgame=postgame_result,
                postgame_slots=pg_slots,
                hud_slot_map=slot_map,
            )

            # T-0302: Read damage page using reconciled player identities (after reconcile_played_heroes/igns).
            if (
                postgame_scan is not None
                and postgame_result is not None
                and pg_slots
                and profile is not None
                and profile.postgame_damage
            ):
                dmg_frames = postgame_scan.best_frames.get("damage") or []
                sb_ref_frames = (
                    postgame_scan.best_frames.get("scoreboard")
                    or postgame_scan.best_frames.get("scoreboard_p2")
                    or []
                )
                reconciled_players = {
                    (str(pr[0]), int(pr[1])): (pr[2], pr[3])
                    for pr in conn.execute(
                        "SELECT side, slot, hero, ign FROM vod_players WHERE match_id = ?",
                        (match_id,),
                    ).fetchall()
                }
                sb_identities: Dict[Tuple[str, int], Tuple[Optional[str], Optional[str]]] = {}
                for (r_side, r_slot), (target_slot, _) in pg_slots.items():
                    if target_slot is not None and (r_side, target_slot) in reconciled_players:
                        sb_identities[(r_side, r_slot)] = reconciled_players[(r_side, target_slot)]
                for r in postgame_result.rows:
                    sb_identities.setdefault((r.side, r.slot), (r.hero, r.ign))

                valid_huds = [f for f in raw_hud_frames if f.is_valid]
                hud_final_counts: Optional[Dict[str, Optional[int]]] = None
                if valid_huds:
                    lh = valid_huds[-1]
                    hud_final_counts = {
                        "blue_turrets": lh.blue_turrets,
                        "red_turrets": lh.red_turrets,
                        "blue_turtles": lh.blue_turtles,
                        "red_turtles": lh.red_turtles,
                        "blue_lords": lh.blue_lords,
                        "red_lords": lh.red_lords,
                    }

                postgame_damage_res: Optional[DamagePageResult] = None
                if dmg_frames:
                    postgame_damage_res = read_damage_page(
                        dmg_frames,
                        profile,
                        rapid.read_line,
                        scoreboard_frames=sb_ref_frames or None,
                        scoreboard_identities=sb_identities,
                        hud_final_counts=hud_final_counts,
                    )
                    if postgame_damage_res.has_player_damage():
                        postgame_scan.pg_damage_state = "read"
                        conn.execute(
                            "UPDATE vod_matches SET pg_damage_state = 'read' WHERE match_id = ?",
                            (match_id,),
                        )
                    for qa_msg in postgame_damage_res.qa_warnings:
                        logger.info("QA [%s]: %s", match_id, qa_msg)
                    for (dmg_side, sb_row), d_row in postgame_damage_res.players_by_sb_row.items():
                        mapped = pg_slots.get((dmg_side, sb_row))
                        target_slot = mapped[0] if mapped is not None else None
                        if target_slot is not None:
                            conn.execute(
                                """
                                UPDATE vod_player_postgame
                                SET hero_damage = ?, damage_taken = ?, level = ?
                                WHERE match_id = ? AND side = ? AND slot = ?
                                """,
                                (
                                    d_row.hero_damage,
                                    d_row.damage_taken,
                                    d_row.level,
                                    match_id,
                                    dmg_side,
                                    target_slot,
                                ),
                            )
                    ts_map = postgame_damage_res.team_stats
                    if ts_map:
                        conn.execute(
                            """
                            UPDATE vod_matches
                            SET pg_blue_towers = ?, pg_red_towers = ?,
                                pg_blue_turtles = ?, pg_red_turtles = ?,
                                pg_blue_lords = ?, pg_red_lords = ?,
                                pg_blue_orange_buffs = ?, pg_red_orange_buffs = ?,
                                pg_blue_purple_buffs = ?, pg_red_purple_buffs = ?
                            WHERE match_id = ?
                            """,
                            (
                                ts_map.get("pg_blue_towers"),
                                ts_map.get("pg_red_towers"),
                                ts_map.get("pg_blue_turtles"),
                                ts_map.get("pg_red_turtles"),
                                ts_map.get("pg_blue_lords"),
                                ts_map.get("pg_red_lords"),
                                ts_map.get("pg_blue_orange_buffs"),
                                ts_map.get("pg_red_orange_buffs"),
                                ts_map.get("pg_blue_purple_buffs"),
                                ts_map.get("pg_red_purple_buffs"),
                                match_id,
                            ),
                        )
                elif sb_ref_frames:
                    sb_only_levels = read_levels_from_frames(sb_ref_frames, profile, rapid.read_line)
                    for (lv_side, sb_row), lv_val in sb_only_levels.items():
                        if lv_val is None:
                            continue
                        mapped = pg_slots.get((lv_side, sb_row))
                        target_slot = mapped[0] if mapped is not None else None
                        if target_slot is not None:
                            conn.execute(
                                """
                                UPDATE vod_player_postgame
                                SET level = ?
                                WHERE match_id = ? AND side = ? AND slot = ?
                                """,
                                (lv_val, match_id, lv_side, target_slot),
                            )

            # T-0303: Read MVP card, confirm unique scoreboard row match, and persist is_mvp/gpm/TP%.
            if (
                postgame_scan is not None
                and postgame_result is not None
                and profile is not None
                and profile.postgame_mvp
            ):
                mvp_frames = postgame_scan.best_frames.get("mvp") or []
                if mvp_frames:
                    mvp_cands = [
                        ScoreboardPlayerCandidate(
                            side=str(cr[0]),
                            slot=int(cr[1]),
                            ign=cr[2],
                            hero=cr[3],
                            kills=cr[4],
                            deaths=cr[5],
                            assists=cr[6],
                            gold=cr[7],
                            hero_damage=cr[8],
                        )
                        for cr in conn.execute(
                            """
                            SELECT pg.side, pg.slot, pl.ign, COALESCE(pg.hero, pl.hero),
                                   pg.kills, pg.deaths, pg.assists, pg.gold, pg.hero_damage
                            FROM vod_player_postgame pg
                            LEFT JOIN vod_players pl
                              ON pl.match_id = pg.match_id AND pl.side = pg.side AND pl.slot = pg.slot
                            WHERE pg.match_id = ?
                            """,
                            (match_id,),
                        ).fetchall()
                    ]
                    valid_clks = [f.game_clock_s for f in raw_hud_frames if f.is_valid and f.game_clock_s is not None]
                    game_dur_s = float(max(valid_clks)) if valid_clks else None
                    # Optional Vision box detector for M6 large stylized KDA slashes (closed cleanly after).
                    mvp_vision_engine: Optional[AppleVisionEngine] = None
                    mvp_vision_fn = None
                    if str(profile.postgame_mvp.get("style") or "").lower() == "m6_card":
                        try:
                            mvp_vision_engine = AppleVisionEngine()
                            mvp_vision_fn = mvp_vision_engine.read_boxes
                        except Exception:
                            mvp_vision_engine = None
                            mvp_vision_fn = None
                    try:
                        mvp_res = read_mvp_card(
                            mvp_frames,
                            profile,
                            rapid.detect_and_read,
                            mvp_cands,
                            game_duration_s=game_dur_s,
                            read_line=rapid.read_line,
                            vision_detect=mvp_vision_fn,
                        )
                    finally:
                        if mvp_vision_engine is not None:
                            mvp_vision_engine.close()
                    for qa_msg in mvp_res.qa_warnings:
                        logger.info("QA [%s]: %s", match_id, qa_msg)
                    if mvp_res.is_matched:
                        conn.execute(
                            "UPDATE vod_player_postgame SET is_mvp = 0 WHERE match_id = ?",
                            (match_id,),
                        )
                        conn.execute(
                            """
                            UPDATE vod_player_postgame
                            SET is_mvp = 1, gpm = ?, teamfight_participation = ?
                            WHERE match_id = ? AND side = ? AND slot = ?
                            """,
                            (
                                mvp_res.gpm,
                                mvp_res.teamfight_participation,
                                match_id,
                                mvp_res.matched_side,
                                mvp_res.matched_slot,
                            ),
                        )
                        postgame_scan.pg_mvp_state = "read"
                        conn.execute(
                            "UPDATE vod_matches SET pg_mvp_state = 'read' WHERE match_id = ?",
                            (match_id,),
                        )

            # T-0248: Confirm team tags across screens (draft, top_bar, lineup, postgame) or a
            # per-competition team list built read-only from DraftPicks DB; unconfirmed tags store NULL.
            known_comp_teams: Optional[set[str]] = None
            if draftpicks_db and Path(draftpicks_db).exists():
                ro_teams = sqlite3.connect(f"file:{Path(draftpicks_db).resolve()}?mode=ro", uri=True)
                try:
                    known_comp_teams = load_competition_teams_from_db(
                        ro_teams, tournament_hint=tournament_hint
                    )
                finally:
                    ro_teams.close()

            other_blue: List[Tuple[str, str, Optional[float]]] = [
                ("top_bar", t, c) for t, c in top_bar_blue_tags
            ]
            other_red: List[Tuple[str, str, Optional[float]]] = [
                ("top_bar", t, c) for t, c in top_bar_red_tags
            ]
            if lu_res is not None:
                if lu_res.blue_team:
                    other_blue.append(("lineup", lu_res.blue_team, lu_res.blue_team_confidence))
                if lu_res.red_team:
                    other_red.append(("lineup", lu_res.red_team, lu_res.red_team_confidence))
            if postgame_result is not None:
                if postgame_result.blue_team:
                    other_blue.append(("postgame", postgame_result.blue_team, postgame_result.blue_team_confidence))
                if postgame_result.red_team:
                    other_red.append(("postgame", postgame_result.red_team, postgame_result.red_team_confidence))

            rec_blue, rec_blue_name, rec_blue_c = reconcile_team_identity(
                agg_draft.blue_team if agg_draft is not None else None,
                agg_draft.blue_team_confidence if agg_draft is not None else None,
                other_blue,
                known_teams=known_comp_teams,
            )
            rec_red, rec_red_name, rec_red_c = reconcile_team_identity(
                agg_draft.red_team if agg_draft is not None else None,
                agg_draft.red_team_confidence if agg_draft is not None else None,
                other_red,
                known_teams=known_comp_teams,
            )
            if agg_draft is None and lu_res is None and postgame_result is None:
                # T-0331: no other screen can confirm the top bar, so its own frames have to agree.
                rec_blue, rec_blue_name, rec_blue_c = team_from_top_bar_alone(top_bar_blue_tags)
                rec_red, rec_red_name, rec_red_c = team_from_top_bar_alone(top_bar_red_tags)
            conn.execute(
                """
                UPDATE vod_matches
                SET blue_team = ?, blue_team_name = ?, blue_team_confidence = ?,
                    red_team = ?, red_team_name = ?, red_team_confidence = ?
                WHERE match_id = ?
                """,
                (rec_blue, rec_blue_name, rec_blue_c, rec_red, rec_red_name, rec_red_c, match_id),
            )
            conn.commit()

            # Backfill confirmed played heroes from vod_players onto spell/item/minimap rows that still have hero IS NULL.
            for tbl in ("vod_spell_events", "vod_item_purchases", "vod_minimap_tracks"):
                conn.execute(
                    f"""
                    UPDATE {tbl}
                    SET hero = (
                        SELECT p.hero FROM vod_players p
                        WHERE p.match_id = {tbl}.match_id
                          AND p.side = {tbl}.side
                          AND p.slot = {tbl}.slot
                    )
                    WHERE match_id = ? AND hero IS NULL AND slot IS NOT NULL
                    """,
                    (match_id,),
                )
            conn.commit()

            # Optional strictly read-only DraftPicks mlbb.db lookup when explicitly passed.
            # Always recompute and update (including clearing stale keys to NULL when draft no longer matches, T-0144).
            if draftpicks_db and Path(draftpicks_db).exists():
                m_row = conn.execute(
                    "SELECT fp_picks, fp_full, fp_unordered, blue_team, red_team, blue_team_name, red_team_name "
                    "FROM vod_matches WHERE match_id = ?",
                    (match_id,),
                ).fetchone()
                if m_row and any((m_row[0], m_row[1], m_row[2])):
                    ro = sqlite3.connect(f"file:{Path(draftpicks_db).resolve()}?mode=ro", uri=True)
                    try:
                        bm = find_draftpicks_game_key(
                            ro,
                            fp_picks=m_row[0],
                            fp_full=m_row[1],
                            fp_unordered=m_row[2],
                            tournament_hint=tournament_hint,
                            team_hints=(m_row[3] or m_row[5], m_row[4] or m_row[6]),
                        )
                        dp_game_key = bm.game_key
                    finally:
                        ro.close()
                else:
                    dp_game_key = None
                conn.execute(
                    "UPDATE vod_matches SET draftpicks_game_key = ? WHERE match_id = ?",
                    (dp_game_key, match_id),
                )
                conn.commit()

            if qa_out is not None:
                qa_info = render_qa_video(
                    vod,
                    profile,
                    qa_out,
                    conn=conn,
                    match_id=match_id,
                    fps=qa_fps,
                    start_s=start_s,
                    duration_s=qa_duration_s if qa_duration_s is not None else duration_s,
                )
                qa_written = str(qa_info["out_path"])
        finally:
            conn.close()
    elif qa_out is not None:
        qa_info = render_qa_video(
            vod,
            profile,
            qa_out,
            fps=qa_fps,
            start_s=start_s,
            duration_s=qa_duration_s if qa_duration_s is not None else duration_s,
        )
        qa_written = str(qa_info["out_path"])

    minimap_analytics: Optional[Dict[str, object]] = None
    heroes_unseen: Optional[List[str]] = None
    if minimap_tracker is not None:
        heroes_unseen = minimap_tracker.unseen_heroes()
        objective_events = [e for e in core_events if e.event_type in ("TURTLE_TAKEN", "LORD_TAKEN")]
        minimap_analytics = compute_spatial_analytics(
            all_minimap_tracks,
            objective_events=objective_events,
            pit_observations=minimap_tracker.objective_pit_history(),
        )

    return MatchAnalysisSummary(
        match_id=match_id,
        profile=profile.name,
        frames_decoded=frames_decoded,
        valid_gameplay_frames=valid_gameplay_frames,
        draft_frames_parsed=len(draft_results) + (1 if lineup_result is not None else 0),
        postgame_frames_parsed=1 if postgame_result is not None else 0,
        hud_slot_map_resolved=slot_map.resolved_count(),
        core_events=len(core_events),
        spell_events=len(all_spell_events),
        item_purchases=len(all_item_events),
        minimap_tracks=len(all_minimap_tracks),
        minimap_visible_tracks=sum(1 for t in all_minimap_tracks if t.visibility == "visible"),
        turret_events=len(all_turret_events),
        draftpicks_game_key=dp_game_key,
        qa_out=qa_written,
        elapsed_s=round(time.perf_counter() - t0, 2),
        unresolved_cooldowns=spell_tracker.count_unresolved_cooldowns() if spell_tracker is not None else 0,
        unresolved_toasts=item_detector.unresolved_toast_count if item_detector is not None else 0,
        vision_empty_reads=vision_empty_reads,
        vision_retries=vision_retries,
        vision_timeouts=vision_timeouts,
        incomplete=False,
        minimap_analytics=minimap_analytics,
        heroes_unseen=heroes_unseen,
        git_commit=git_commit,
        git_dirty=git_dirty,
        pg_scoreboard_state=postgame_scan.pg_scoreboard_state if postgame_scan is not None else None,
        pg_damage_state=postgame_scan.pg_damage_state if postgame_scan is not None else None,
        pg_mvp_state=postgame_scan.pg_mvp_state if postgame_scan is not None else None,
        error=None,
    )
