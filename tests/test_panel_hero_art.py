"""T-0341: faces cut from the player panels are matched too, and can be cut again."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.detectors.minimap import get_hud_portrait_boxes
from draftvision.hud_slots import rebuild_panel_faces
from draftvision.ocr.draft import HeroResolver, PortraitTemplateMatcher
from draftvision.profiles import load_profile

BROADCASTS = Path(__file__).resolve().parents[1] / "profiles" / "broadcasts"


def _picture(seed: int, size: int = 96) -> np.ndarray:
    return cv2.resize(np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)


def test_a_skin_is_known_once_its_panel_face_is_cut(tmp_path: Path):
    (tmp_path / "heroes").mkdir()
    for seed, name in enumerate(("morva", "sel")):
        cv2.imwrite(str(tmp_path / "heroes" / f"{name}.png"), _picture(seed))
    resolver = HeroResolver(["Morva", "Sel"])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x1, y1, x2, y2 = get_hud_portrait_boxes(load_profile(BROADCASTS / "_live.yaml"), 1920, 1080)["red_portraits"][3]
    frame[y1:y2, x1:x2] = skin = cv2.resize(_picture(7), (x2 - x1, y2 - y1))
    cv2.imwrite(str(tmp_path / "f.png"), frame)
    recipe = tmp_path / "recipe.csv"
    recipe.write_text("hero,template,frame,side,slot\nSel,_live,f.png,red,3\n", encoding="utf-8")
    assert PortraitTemplateMatcher(tmp_path / "heroes", resolver).score_hud_portrait(skin).get("Sel", 0) < 0.8
    assert rebuild_panel_faces(recipe, tmp_path, BROADCASTS, tmp_path / "heroes_panel") == 1
    scores = PortraitTemplateMatcher(tmp_path / "heroes", resolver).score_hud_portrait(skin)
    assert scores["Sel"] > 0.9 and scores.get("Morva", 0) < 0.8
    without = PortraitTemplateMatcher(tmp_path / "heroes", resolver, without={"Sel"})
    assert "Sel" not in without.score_hud_portrait(skin)
    with pytest.raises(FileExistsError):
        rebuild_panel_faces(recipe, tmp_path, BROADCASTS, tmp_path / "heroes_panel")
    recipe.write_text("hero,template,frame,side,slot\nSel,_live,gone.png,red,3\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        rebuild_panel_faces(recipe, tmp_path, BROADCASTS, tmp_path / "new")
