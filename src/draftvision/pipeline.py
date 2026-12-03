"""Single-pass full-match VOD analysis orchestrator (Phase 1)."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from draftvision.bridge import find_draftpicks_game_key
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
    save_events_to_db,
)
from draftvision.hud_slots import (
    DraftPlayerRef,
    HudSlotMap,
    draft_players_from_result,
    load_draft_players_from_db,
    resolve_hud_slot_mapping,
)
from draftvision.ocr.draft import (
    DraftResult,
    HeroResolver,
    PortraitTemplateMatcher,
    aggregate_draft_sequence,
    parse_draft_frame,
    save_draft_to_db,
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
    parse_postgame_frame,
    reconcile_postgame_with_hud,
    save_postgame_to_db,
)
from draftvision.ocr.smoother import smooth_hud_series
from draftvision.profiles import (
    LayoutProfile,
    detect_profile_from_frame,
    load_profile,
    load_profile_registry,
)
from draftvision.qa import render_qa_video
from draftvision.scene import SceneStateMachine, observe_frame
from draftvision.schema import open_db
from draftvision.video import stream_frames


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
) -> MatchAnalysisSummary:
    """Single-pass full-match VOD analyzer decoding video ONCE across all telemetry stages."""
    t0 = time.perf_counter()
    rapid = RapidOCREngine()
    vision: Optional[AppleVisionEngine] = None

    def _get_vision() -> AppleVisionEngine:
        nonlocal vision
        if vision is None:
            vision = AppleVisionEngine(recognition_level="accurate", unit="line")
        return vision

    profile: Optional[LayoutProfile] = (
        load_profile(profile_path) if profile_path.lower() != "auto" else None
    )
    registry = load_profile_registry(profiles_dir) if profile is None else None

    resolver = HeroResolver.from_catalog(catalog_path) if Path(catalog_path).exists() else None
    portrait_matcher = (
        PortraitTemplateMatcher(heroes_dir, resolver)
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
    if db_path and match_id and Path(db_path).exists():
        _c = open_db(db_path)
        draft_players = load_draft_players_from_db(_c, match_id)
        _c.close()

    fsm = SceneStateMachine()
    hud_reader: Optional[HUDReader] = None
    spell_tracker: Optional[MatchSpellTracker] = None
    item_detector: Optional[MatchItemToastDetector] = None
    minimap_tracker: Optional[MinimapHeroTracker] = None
    slot_map: Optional[HudSlotMap] = None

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

    if profile is not None:
        _init_trackers(profile)

    raw_hud_frames: List[HUDFrameReading] = []
    all_spell_events: List[SpellEvent] = []
    all_item_events: List[ItemPurchaseEvent] = []
    all_minimap_tracks: List[MinimapTrackPoint] = []
    all_turret_events: List[VodEvent] = []
    draft_results: List[Tuple[float, DraftResult]] = []
    postgame_result: Optional[PostGameResult] = None

    frames_decoded = 0
    valid_gameplay_frames = 0
    last_game_index = 0
    last_draft_vod_s = -999.0

    for frame in stream_frames(vod, fps=fps, start_s=start_s, duration_s=duration_s):
        frames_decoded += 1
        if profile is None and registry is not None:
            matched, _ = detect_profile_from_frame(
                frame.image_bgr,
                registry,
                rapid_engine=rapid,
                competition=competition,
                region=region,
                season=season,
                title=title,
            )
            if matched is None:
                continue
            profile = matched
            _init_trackers(profile)

        assert profile is not None and hud_reader is not None
        obs = observe_frame(
            frame.image_bgr,
            profile,
            hud_reader.read_clock,
            frame_idx=frame.index,
            vod_time_s=frame.vod_time_s,
            text_reader=rapid.read_line,
        )
        dec = fsm.step(obs)
        if dec.game_index != last_game_index:
            if spell_tracker is not None:
                spell_tracker.reset_game()
            last_game_index = dec.game_index

        raw_hud_frames.append(hud_reader.read_frame(frame.image_bgr, dec))

        if dec.scene == "DRAFT" and enable_draft and resolver is not None:
            # Sample draft OCR at most every 3s so long drafts stay fast while capturing post-swap countdown.
            if (frame.vod_time_s - last_draft_vod_s) >= 3.0:
                last_draft_vod_s = frame.vod_time_s
                d_res = parse_draft_frame(
                    frame.image_bgr,
                    profile,
                    resolver,
                    vision_engine=_get_vision(),
                    matcher=portrait_matcher,
                )
                draft_results.append((frame.vod_time_s, d_res))
                draft_players = draft_players_from_result(d_res)

        if dec.scene == "POST_GAME" and enable_postgame and postgame_result is None:
            if "postgame" in profile.groups and "stats_table" in profile.groups["postgame"]:
                postgame_result = parse_postgame_frame(
                    frame.image_bgr,
                    profile,
                    vision_engine=_get_vision(),
                    resolver=resolver,
                )

        if dec.is_valid and dec.scene in ("IN_GAME", "SCOREBOARD"):
            valid_gameplay_frames += 1
            if slot_map is None and draft_players:
                slot_map = resolve_hud_slot_mapping(
                    frame.image_bgr,
                    profile,
                    draft_players,
                    vision_engine=_get_vision(),
                )
                if spell_tracker is not None:
                    spell_tracker.apply_slot_map(slot_map)
                if item_detector is not None:
                    item_detector.apply_slot_map(slot_map)

        if spell_tracker is not None:
            _, sp_evs = spell_tracker.process_frame(
                frame.image_bgr,
                scene=dec.scene,
                vod_time_s=frame.vod_time_s,
                game_clock_s=dec.game_clock_s,
            )
            all_spell_events.extend(sp_evs)

        if item_detector is not None:
            it_evs = item_detector.scan_frame(
                frame.image_bgr,
                scene=dec.scene,
                is_valid=dec.is_valid,
                vod_time_s=frame.vod_time_s,
                game_clock_s=dec.game_clock_s,
            )
            all_item_events.extend(it_evs)

        if minimap_tracker is not None:
            pts, t_evs = minimap_tracker.process_frame(
                frame.image_bgr,
                scene=dec.scene,
                is_valid=dec.is_valid,
                vod_time_s=frame.vod_time_s,
                game_clock_s=dec.game_clock_s,
                slot_map=slot_map,
            )
            all_minimap_tracks.extend(pts)
            all_turret_events.extend(t_evs)

    if profile is None or (valid_gameplay_frames == 0 and not draft_results and postgame_result is None):
        return MatchAnalysisSummary(
            match_id=match_id,
            profile=profile.name if profile else None,
            frames_decoded=frames_decoded,
            valid_gameplay_frames=valid_gameplay_frames,
            draft_frames_parsed=len(draft_results),
            postgame_frames_parsed=1 if postgame_result is not None else 0,
            hud_slot_map_resolved=slot_map.resolved_count() if slot_map else 0,
            core_events=0,
            spell_events=0,
            item_purchases=0,
            minimap_tracks=0,
            minimap_visible_tracks=0,
            turret_events=0,
            draftpicks_game_key=None,
            qa_out=None,
            elapsed_s=round(time.perf_counter() - t0, 2),
            error="No valid gameplay, draft, or post-game frames detected (check layout profile or VOD range)",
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

    if db_path and match_id:
        conn = open_db(db_path)
        try:
            ensure_match_row(conn, match_id, source_url=vod, profile_name=profile.name)
            if draft_results:
                agg_draft = aggregate_draft_sequence(draft_results, resolver=resolver)
                save_draft_to_db(
                    conn,
                    match_id,
                    agg_draft,
                    vod_time_s=draft_results[-1][0],
                    profile_name=profile.name,
                    source_url=vod,
                )
            with conn:
                save_hud_frames_to_db(conn, match_id, raw_hud_frames, commit=False)
            core_events = rebuild_derived_events(conn, match_id)
            if slot_map is not None:
                slot_map.save_to_db(conn, match_id)
            if all_spell_events:
                save_spell_events_to_db(conn, match_id, all_spell_events)
            if all_item_events:
                save_item_purchases_to_db(conn, match_id, all_item_events)
            if all_minimap_tracks:
                save_minimap_tracks_to_db(conn, match_id, all_minimap_tracks)
            if all_turret_events:
                save_events_to_db(conn, match_id, all_turret_events)
            if postgame_result is not None:
                save_postgame_to_db(conn, match_id, postgame_result)

            # Optional strictly read-only DraftPicks mlbb.db lookup when explicitly passed.
            if draftpicks_db and Path(draftpicks_db).exists():
                m_row = conn.execute(
                    "SELECT fp_picks, fp_full, fp_unordered, blue_team, red_team FROM vod_matches WHERE match_id = ?",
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
                            team_hints=(m_row[3], m_row[4]),
                        )
                        if bm.game_key is not None:
                            dp_game_key = bm.game_key
                            conn.execute(
                                "UPDATE vod_matches SET draftpicks_game_key = ? WHERE match_id = ?",
                                (dp_game_key, match_id),
                            )
                            conn.commit()
                    finally:
                        ro.close()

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

    return MatchAnalysisSummary(
        match_id=match_id,
        profile=profile.name,
        frames_decoded=frames_decoded,
        valid_gameplay_frames=valid_gameplay_frames,
        draft_frames_parsed=len(draft_results),
        postgame_frames_parsed=1 if postgame_result is not None else 0,
        hud_slot_map_resolved=slot_map.resolved_count() if slot_map else 0,
        core_events=len(core_events),
        spell_events=len(all_spell_events),
        item_purchases=len(all_item_events),
        minimap_tracks=len(all_minimap_tracks),
        minimap_visible_tracks=sum(1 for t in all_minimap_tracks if t.visibility == "visible"),
        turret_events=len(all_turret_events),
        draftpicks_game_key=dp_game_key,
        qa_out=qa_written,
        elapsed_s=round(time.perf_counter() - t0, 2),
        error=None,
    )
