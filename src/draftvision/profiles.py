"""Typed broadcast layout profiles and normalized ROI validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Tuple

import yaml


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

    def iter_rois(self) -> Iterator[Tuple[str, str, ROI]]:
        for group_name, entries in self.groups.items():
            for roi_name, roi in entries.items():
                yield group_name, roi_name, roi

    def get(self, group: str, name: str) -> ROI:
        return self.groups[group][name]


def load_profile(path: Path | str) -> LayoutProfile:
    """Parse and validate a broadcast YAML profile at the config boundary."""
    profile_path = Path(path)
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Profile {profile_path} must be a YAML mapping")

    name = str(raw.get("name") or profile_path.stem)
    description = str(raw.get("description") or "")
    res = raw.get("reference_resolution", [1920, 1080])
    if not (isinstance(res, list) and len(res) == 2 and all(isinstance(v, int) and v > 0 for v in res)):
        raise ValueError(f"Invalid reference_resolution in {profile_path}: {res!r}")

    raw_rois = raw.get("rois")
    if not isinstance(raw_rois, dict) or not raw_rois:
        raise ValueError(f"Profile {profile_path} defines no rois")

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

    return LayoutProfile(
        name=name,
        description=description,
        reference_resolution=(res[0], res[1]),
        groups=groups,
    )
