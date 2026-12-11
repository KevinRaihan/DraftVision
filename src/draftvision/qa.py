"""QA overlay video renderer drawing live HUD, minimap, spell, and event telemetry onto MP4s (T-0093)."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from draftvision.detectors.minimap import TURRET_ANCHORS, MinimapTrackPoint
from draftvision.detectors.spells import SpellSlotReading, get_player_strip_boxes
from draftvision.ocr.hud import HUDFrameReading
from draftvision.profiles import LayoutProfile
from draftvision.video import stream_frames

_SCENE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "IN_GAME": (60, 210, 70),
    "SCOREBOARD": (220, 200, 50),
    "REPLAY": (50, 60, 235),
    "PAUSE": (40, 200, 240),
    "DRAFT": (210, 140, 60),
    "POST_GAME": (200, 120, 210),
    "INTERMISSION": (140, 140, 140),
    "UNKNOWN": (120, 120, 120),
}


def render_qa_frame(
    frame_bgr: np.ndarray,
    profile: LayoutProfile,
    *,
    hud: Optional[HUDFrameReading] = None,
    minimap_tracks: Sequence[MinimapTrackPoint] = (),
    turret_alive: Optional[Dict[str, bool]] = None,
    spell_readings: Sequence[SpellSlotReading] = (),
    recent_events: Sequence[str] = (),
) -> np.ndarray:
    """Render a non-destructive diagnostic overlay onto a copy of `frame_bgr`."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Top diagnostic banner
    scene = hud.scene if hud is not None else "UNKNOWN"
    color = _SCENE_COLORS.get(scene, (160, 160, 160))
    cv2.rectangle(canvas, (350, 52), (1570, 92), (18, 18, 24), -1)
    cv2.rectangle(canvas, (350, 52), (1570, 92), color, 2)

    if hud is not None:
        clk = f"{int(hud.game_clock_s // 60):02d}:{int(hud.game_clock_s % 60):02d}" if hud.game_clock_s is not None else "--:--"
        bk = "-" if hud.blue_kills is None else str(hud.blue_kills)
        rk = "-" if hud.red_kills is None else str(hud.red_kills)
        bg = "-" if hud.blue_gold is None else f"{hud.blue_gold / 1000:.1f}k"
        rg = "-" if hud.red_gold is None else f"{hud.red_gold / 1000:.1f}k"
        bt = "-" if hud.blue_turrets is None else str(hud.blue_turrets)
        rt = "-" if hud.red_turrets is None else str(hud.red_turrets)
        summary = (
            f"[{scene} {'VALID' if hud.is_valid else 'HOLD'}] "
            f"VOD {hud.vod_time_s:6.1f}s | CLK {clk} | "
            f"K {bk}-{rk} | G {bg}/{rg} | TUR {bt}-{rt}"
        )
    else:
        summary = f"[{scene}] No HUD telemetry"

    cv2.putText(canvas, summary, (365, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 245), 2, cv2.LINE_AA)

    # 2. Minimap overlay (18 turrets + 10 hero tracks)
    if "minimap" in (profile.groups.get("spatial") or {}):
        mx1, my1, mx2, my2 = profile.get("spatial", "minimap").to_pixels(w, h)
        mw, mh = max(1, mx2 - mx1), max(1, my2 - my1)
        cv2.rectangle(canvas, (mx1, my1), (mx2, my2), (90, 220, 220), 1)

        if turret_alive is not None:
            for a in TURRET_ANCHORS:
                tx = mx1 + int(round(a.x * mw))
                ty = my1 + int(round(a.y * mh))
                if turret_alive.get(a.turret_id, True):
                    tc = (240, 200, 40) if a.owner_side == "blue" else (70, 70, 240)
                    cv2.circle(canvas, (tx, ty), 4, tc, -1)
                else:
                    cv2.line(canvas, (tx - 4, ty - 4), (tx + 4, ty + 4), (110, 110, 110), 2)
                    cv2.line(canvas, (tx - 4, ty + 4), (tx + 4, ty - 4), (110, 110, 110), 2)

        for pt in minimap_tracks:
            if pt.x is None or pt.y is None:
                continue
            hx = mx1 + int(round(pt.x * mw))
            hy = my1 + int(round(pt.y * mh))
            hc = (255, 190, 50) if pt.side == "blue" else (80, 80, 255)
            thickness = 2 if pt.visibility == "visible" else 1
            cv2.circle(canvas, (hx, hy), 13, hc, thickness)
            label = (pt.hero or f"{pt.side[0].upper()}{pt.slot}")[:6]
            if pt.visibility == "fog_last_seen":
                label += "?"
            cv2.putText(canvas, label, (hx - 14, hy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Spell & Ult overlay annotations
    if spell_readings:
        strip_boxes = get_player_strip_boxes(profile, w, h)
        for r in spell_readings:
            px1, py1, px2, py2 = strip_boxes[f"{r.side}_ult_pips"][r.slot]
            uc = (50, 240, 70) if r.ult_ready else (70, 70, 70)
            cv2.rectangle(canvas, (px1 - 1, py1 - 1), (px2 + 1, py2 + 1), uc, 1)

            sx1, sy1, sx2, sy2 = strip_boxes[f"{r.side}_spell_icons"][r.slot]
            sc = (50, 90, 240) if r.is_on_cooldown else (70, 220, 90)
            cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), sc, 1)
            tag = f"{r.remaining_cd_s}s" if (r.is_on_cooldown and r.remaining_cd_s is not None) else ("CD" if r.is_on_cooldown else "OK")
            tx = sx2 + 4 if r.side == "blue" else max(0, sx1 - 32)
            cv2.putText(canvas, tag, (tx, sy2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, sc, 1, cv2.LINE_AA)

    # 4. Recent event ticker at bottom center
    if recent_events:
        lines = list(recent_events)[-3:]
        box_h = 24 * len(lines) + 14
        y0 = h - box_h - 14
        cv2.rectangle(canvas, (460, y0), (1460, h - 14), (16, 16, 22), -1)
        cv2.rectangle(canvas, (460, y0), (1460, h - 14), (110, 170, 240), 1)
        for idx, line in enumerate(lines):
            cv2.putText(
                canvas,
                line[:96],
                (476, y0 + 22 + idx * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )

    return canvas


def _load_db_qa_context(
    conn: sqlite3.Connection,
    match_id: str,
) -> Tuple[Dict[int, HUDFrameReading], Dict[int, List[MinimapTrackPoint]], List[Tuple[float, str]]]:
    """Load persisted HUD frames, minimap tracks, and event ticker labels from SQLite."""
    hud_by_ms: Dict[int, HUDFrameReading] = {}
    for r in conn.execute(
        "SELECT * FROM vod_hud_frames WHERE match_id = ? ORDER BY frame_idx",
        (match_id,),
    ):
        hud_by_ms[int(r["frame_idx"])] = HUDFrameReading(
            frame_idx=int(r["frame_idx"]),
            vod_time_s=float(r["vod_time_s"]),
            scene=str(r["scene"]),
            is_valid=bool(r["is_valid"]),
            game_clock_s=r["game_clock_s"],
            clock_confidence=r["clock_confidence"],
            blue_kills=r["blue_kills"],
            red_kills=r["red_kills"],
            kills_confidence=r["kills_confidence"],
            blue_gold=r["blue_gold"],
            red_gold=r["red_gold"],
            gold_confidence=r["gold_confidence"],
            blue_turrets=r["blue_turrets"],
            red_turrets=r["red_turrets"],
            turrets_confidence=r["turrets_confidence"],
            blue_turtles=r["blue_turtles"],
            red_turtles=r["red_turtles"],
            turtles_confidence=r["turtles_confidence"],
            blue_lords=r["blue_lords"],
            red_lords=r["red_lords"],
            lords_confidence=r["lords_confidence"],
        )

    mm_by_ms: Dict[int, List[MinimapTrackPoint]] = {}
    for r in conn.execute(
        "SELECT * FROM vod_minimap_tracks WHERE match_id = ? ORDER BY frame_idx, side, slot",
        (match_id,),
    ):
        fid = int(r["frame_idx"])
        mm_by_ms.setdefault(fid, []).append(
            MinimapTrackPoint(
                frame_idx=fid,
                vod_time_s=fid / 1000.0,
                game_clock_s=r["game_clock_s"],
                side=str(r["side"]),
                slot=int(r["slot"]),
                hero=r["hero"],
                x=r["x"],
                y=r["y"],
                visibility=str(r["visibility"]),
                last_seen_clock_s=r["last_seen_clock_s"],
                confidence=r["confidence"],
            )
        )

    ticker: List[Tuple[float, str]] = []
    for r in conn.execute(
        "SELECT vod_time_s, game_clock_s, event_type, side, actor_hero FROM vod_events WHERE match_id = ? ORDER BY vod_time_s",
        (match_id,),
    ):
        clk = f"{int(r['game_clock_s'] // 60):02d}:{int(r['game_clock_s'] % 60):02d}" if r["game_clock_s"] is not None else "--:--"
        who = r["actor_hero"] or r["side"] or ""
        ticker.append((float(r["vod_time_s"]), f"[{clk}] {r['event_type']} {who}".strip()))
    for r in conn.execute(
        "SELECT vod_time_s, game_clock_s, event_type, side, slot, spell_name FROM vod_spell_events WHERE match_id = ? ORDER BY vod_time_s",
        (match_id,),
    ):
        clk = f"{int(r['game_clock_s'] // 60):02d}:{int(r['game_clock_s'] % 60):02d}" if r["game_clock_s"] is not None else "--:--"
        sp = r["spell_name"] or "ULT"
        ticker.append((float(r["vod_time_s"]), f"[{clk}] {r['event_type']} {r['side']}[{r['slot']}] {sp}"))
    ticker.sort(key=lambda x: x[0])
    return (hud_by_ms, mm_by_ms, ticker)


def render_qa_video(
    vod_source: str,
    profile: LayoutProfile,
    out_path: Path | str,
    *,
    conn: Optional[sqlite3.Connection] = None,
    match_id: Optional[str] = None,
    fps: float = 2.0,
    start_s: float = 0.0,
    duration_s: Optional[float] = 10.0,
    width: int = 1920,
    height: int = 1080,
) -> Dict[str, object]:
    """Stream frames from `vod_source`, draw QA telemetry overlay, and pipe directly to H.264 MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("ffmpeg binary not found in PATH")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    hud_by_ms: Dict[int, HUDFrameReading] = {}
    mm_by_ms: Dict[int, List[MinimapTrackPoint]] = {}
    ticker: List[Tuple[float, str]] = []
    if conn is not None and match_id is not None:
        hud_by_ms, mm_by_ms, ticker = _load_db_qa_context(conn, match_id)

    sorted_hud_keys = sorted(hud_by_ms.keys())
    sorted_mm_keys = sorted(mm_by_ms.keys())

    def _nearest(keys: List[int], target_ms: int, tol_ms: int = 600) -> Optional[int]:
        if not keys:
            return None
        best = min(keys, key=lambda k: abs(k - target_ms))
        return best if abs(best - target_ms) <= tol_ms else None

    enc_cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        str(dest),
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames_written = 0
    try:
        assert proc.stdin is not None
        for frame in stream_frames(vod_source, fps=fps, start_s=start_s, duration_s=duration_s, width=width, height=height):
            t_ms = int(round(frame.vod_time_s * 1000.0))
            hk = _nearest(sorted_hud_keys, t_ms)
            mk = _nearest(sorted_mm_keys, t_ms)
            recent = [msg for t_ev, msg in ticker if t_ev <= frame.vod_time_s][-3:]
            annotated = render_qa_frame(
                frame.image_bgr,
                profile,
                hud=hud_by_ms[hk] if hk is not None else None,
                minimap_tracks=mm_by_ms[mk] if mk is not None else (),
                recent_events=recent,
            )
            proc.stdin.write(annotated.tobytes())
            frames_written += 1
    finally:
        if proc.stdin:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg QA encode failed (rc={rc}): {stderr_out.strip()}")

    return {
        "out_path": str(dest.resolve()),
        "frames_written": frames_written,
        "fps": fps,
        "size_bytes": dest.stat().st_size if dest.exists() else 0,
    }
