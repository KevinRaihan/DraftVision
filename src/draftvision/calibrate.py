"""ROI calibration CLI helper: extract 1080p keyframes and render numbered ROI verification sheets."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

from draftvision.profiles import LayoutProfile, load_profile

GROUP_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "top_bar": (0, 220, 255),     # yellow
    "spatial": (80, 255, 80),     # green
    "hud_cards": (255, 180, 60),  # cyan-blue
    "draft": (255, 100, 220),     # magenta
    "postgame": (80, 120, 255),   # orange-red
}


def is_remote_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https")


def resolve_stream_url(vod_url: str, yt_format: str = "bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]/best") -> str:
    """Resolve a direct 1080p video stream URL via yt-dlp without downloading the VOD."""
    proc = subprocess.run(
        ["yt-dlp", "-f", yt_format, "--no-playlist", "-g", vod_url],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"yt-dlp returned no stream URL for {vod_url}")
    return lines[0]


def extract_frame_at(source: str, timestamp_s: float, out_png: Path) -> Path:
    """Extract one frame at `timestamp_s` using ffmpeg fast input seek."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-ss", f"{timestamp_s:.3f}",
        "-i", source,
        "-frames:v", "1",
        "-update", "1",
        str(out_png),
    ]
    subprocess.run(cmd, check=True)
    if not out_png.exists() or out_png.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg did not write a frame at {timestamp_s}s from {source}")
    return out_png


def render_roi_overlay(frame_bgr: np.ndarray, profile: LayoutProfile) -> np.ndarray:
    """Draw numbered, group-colored ROI boxes on a copy of `frame_bgr`."""
    h, w = frame_bgr.shape[:2]
    canvas = frame_bgr.copy()
    index = 1
    for group_name, roi_name, roi in profile.iter_rois():
        x1, y1, x2, y2 = roi.to_pixels(w, h)
        color = GROUP_COLORS_BGR.get(group_name, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{index}:{roi_name}"
        text_y = y1 - 6 if y1 >= 22 else min(h - 6, y2 + 16)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        index += 1
    return canvas


def render_topbar_strip(frame_bgr: np.ndarray, profile: LayoutProfile, scale: int = 3) -> np.ndarray:
    """Build a zoomed labeled horizontal contact sheet of all `top_bar` ROI crops."""
    h, w = frame_bgr.shape[:2]
    top_bar = profile.groups.get("top_bar") or {}
    if not top_bar:
        return np.zeros((64, 256, 3), dtype=np.uint8)

    tiles: List[np.ndarray] = []
    pad = 12
    label_h = 26
    max_crop_h = 0
    raw_crops: List[Tuple[str, np.ndarray]] = []
    for name, roi in top_bar.items():
        x1, y1, x2, y2 = roi.to_pixels(w, h)
        crop = frame_bgr[y1:y2, x1:x2]
        zoomed = cv2.resize(
            crop,
            (max(1, crop.shape[1] * scale), max(1, crop.shape[0] * scale)),
            interpolation=cv2.INTER_NEAREST,
        )
        max_crop_h = max(max_crop_h, zoomed.shape[0])
        raw_crops.append((name, zoomed))

    for name, zoomed in raw_crops:
        tile_w = max(zoomed.shape[1] + 2 * pad, len(name) * 9 + 16)
        tile_h = max_crop_h + label_h + 2 * pad
        tile = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
        tile[label_h + pad : label_h + pad + zoomed.shape[0], pad : pad + zoomed.shape[1]] = zoomed
        cv2.rectangle(
            tile,
            (pad - 1, label_h + pad - 1),
            (pad + zoomed.shape[1], label_h + pad + zoomed.shape[0]),
            (0, 220, 255),
            1,
        )
        cv2.putText(
            tile,
            name,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    return np.hstack(tiles)


def calibrate_vod(
    vod: str,
    profile_path: Path | str,
    out_dir: Path | str,
    timestamps: Sequence[float] = (300.0,),
) -> Dict:
    """Extract frames at `timestamps` and render numbered ROI overlays + top-bar crop strips."""
    profile = load_profile(profile_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    stream_source = resolve_stream_url(vod) if is_remote_url(vod) else str(Path(vod).resolve())
    frames_report: List[Dict] = []

    for ts in timestamps:
        tag = f"{int(round(ts))}s"
        raw_png = out / f"frame_{tag}.png"
        extract_frame_at(stream_source, ts, raw_png)
        frame = cv2.imread(str(raw_png), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to decode extracted frame {raw_png}")

        h, w = frame.shape[:2]
        overlay = render_roi_overlay(frame, profile)
        overlay_png = out / f"roi_overlay_{tag}.png"
        cv2.imwrite(str(overlay_png), overlay)

        strip = render_topbar_strip(frame, profile)
        strip_png = out / f"topbar_crops_{tag}.png"
        cv2.imwrite(str(strip_png), strip)

        frames_report.append(
            {
                "timestamp_s": ts,
                "width": w,
                "height": h,
                "raw_frame": str(raw_png),
                "roi_overlay": str(overlay_png),
                "topbar_crops": str(strip_png),
            }
        )

    summary = {
        "vod": vod,
        "profile": profile.name,
        "profile_path": str(Path(profile_path).resolve()),
        "frames": frames_report,
    }
    summary_path = out / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
