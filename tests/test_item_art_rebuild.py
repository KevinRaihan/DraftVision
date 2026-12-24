"""T-0340: the end-screen item pictures can be cut out of saved frames again."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from draftvision.ocr.postgame_items import rebuild_item_refs

PROFILE = """
rois: {top_bar: {clock: [0.4, 0.0, 0.1, 0.1]}}
postgame_items:
  icon_w: 0.1
  icon_h: 0.1
  subrow_dy: 0.1
  row_ys: [0.0, 0.2, 0.4, 0.6, 0.8]
  blue_cols_x: [0.0, 0.1, 0.2]
  red_cols_x: [0.7, 0.8, 0.9]
"""


def test_an_item_picture_is_the_average_of_its_slots(tmp_path: Path):
    (tmp_path / "cup.yaml").write_text(PROFILE, encoding="utf-8")
    (tmp_path / "game").mkdir()
    frame = np.zeros((400, 400, 3), np.uint8)
    frame[120:160, 40:80] = 200  # blue, second player, slot 4
    frame[0:40, 280:320] = 100  # red, first player, slot 0
    cv2.imwrite(str(tmp_path / "game" / "t_0070s.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
    recipe = tmp_path / "recipe.csv"
    head = "layout,equip_id,video,second,side,row,slot\n"
    recipe.write_text(head + "cup,7,game,70,blue,1,4\ncup,7,game,70,red,0,0\ncup,8,game,70,red,0,0\n", encoding="utf-8")
    assert rebuild_item_refs(recipe, tmp_path, tmp_path, tmp_path / "out") == 2
    means = [cv2.imread(str(tmp_path / "out" / "cup" / f"{i}.png")).mean() for i in (7, 8)]
    assert means == pytest.approx([150, 100], abs=2)
    with pytest.raises(FileExistsError):
        rebuild_item_refs(recipe, tmp_path, tmp_path, tmp_path / "out")
    recipe.write_text(head + "cup,7,game,70,red,0,0\ncup,9,game,71,red,0,0\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        rebuild_item_refs(recipe, tmp_path, tmp_path, tmp_path / "new")
    assert not (tmp_path / "new").exists()
