"""T-0173: OCR text with non-ASCII digits (③, ١٢, １２) must read as NULL, never crash or convert.

`str.isdigit()` is True for circled digits that `int()` rejects (the B1 crash), and `int()`
silently converts Arabic-Indic/full-width digits. Broadcast HUDs print ASCII 0-9 only, so any
other digit-like character makes the whole reading unreadable (ADR-0007).
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
import pytest

from draftvision.detectors.spells import parse_countdown_text, read_countdown_candidates
from draftvision.ocr.engines import (
    FixedFontDigitMatcher,
    OCRBox,
    has_non_ascii_digit,
    is_ascii_digits,
    parse_game_clock,
    parse_gold_value,
)
from draftvision.ocr.hud import HUDReader, parse_counter_int
from draftvision.ocr.postgame import _parse_kda_box_geometrically, _parse_single_player_tokens
from draftvision.profiles import ROI, LayoutProfile, _parse_int_digits

BAD_TEXTS = ["③", "١٢", "１２", "⑫", "²³", "٣"]


class TestHelpers:
    def test_has_non_ascii_digit(self):
        for t in BAD_TEXTS:
            assert has_non_ascii_digit(t), t
        assert has_non_ascii_digit("1③")
        assert not has_non_ascii_digit("123")
        assert not has_non_ascii_digit("16.3K")
        assert not has_non_ascii_digit("")

    def test_is_ascii_digits(self):
        assert is_ascii_digits("0")
        assert is_ascii_digits("123")
        for t in BAD_TEXTS:
            assert not is_ascii_digits(t), t
        assert not is_ascii_digits("1③")
        assert not is_ascii_digits("")


class TestClockAndGoldParsers:
    @pytest.mark.parametrize("text", BAD_TEXTS)
    def test_clock_rejects(self, text):
        assert parse_game_clock(text) is None

    @pytest.mark.parametrize("text", ["1٢:34", "12:٣٤", "１２:34", "12:３４", "③:30"])
    def test_clock_mixed_rejects(self, text):
        assert parse_game_clock(text) is None

    @pytest.mark.parametrize("text", ["③1:20", "12:30 ③", "1:20 ③", "③ 12:30", "12:30 ٣"])
    def test_clock_separate_non_ascii_digit_rejects(self, text):
        # The circled/Arabic digit is apart from the clock, so _CLOCK_RE still matches the ASCII
        # part; only the whole-reading non-ASCII guard stops it reading 80 s / 750 s (T-0173).
        assert parse_game_clock(text) is None

    @pytest.mark.parametrize("text", BAD_TEXTS + ["1③", "١٢K", "１２K", "١٢,٣٤٥", "12,٣٤٥", "12,345③"])
    def test_gold_rejects(self, text):
        assert parse_gold_value(text) is None

    def test_ascii_still_parses(self):
        assert parse_game_clock("12:34") == 754.0
        assert parse_game_clock("06 : 12") == 372.0
        assert parse_gold_value("16.3K") == 16300
        assert parse_gold_value("44K") == 44000
        assert parse_gold_value("12,450") == 12450


class TestCounterParser:
    @pytest.mark.parametrize("text", BAD_TEXTS + ["1③", "٣", "１２"])
    def test_counter_rejects(self, text):
        assert parse_counter_int(text) is None

    def test_ascii_still_parses(self):
        assert parse_counter_int("12") == 12
        assert parse_counter_int("O") == 0
        assert parse_counter_int("100", max_val=99) is None


class TestCountdownParsers:
    @pytest.mark.parametrize("text", BAD_TEXTS + ["1③", "١٢", "１２"])
    def test_countdown_text_rejects(self, text):
        assert parse_countdown_text(text) is None

    @pytest.mark.parametrize("text", BAD_TEXTS + ["1③", "١٢"])
    def test_countdown_candidates_reject(self, text):
        crop = np.zeros((64, 64, 3), np.uint8)
        out = read_countdown_candidates(crop, lambda _img: (text, 0.9))
        assert out == []

    def test_ascii_still_parses(self):
        assert parse_countdown_text("45") == 45
        crop = np.zeros((64, 64, 3), np.uint8)
        out = read_countdown_candidates(crop, lambda _img: ("45", 0.9))
        assert out == [(45, 0.9, True)]


class TestProfileDigitParser:
    @pytest.mark.parametrize("text", BAD_TEXTS + ["1③", "٣"])
    def test_profile_int_rejects(self, text):
        assert _parse_int_digits(text) is None

    def test_ascii_still_parses(self):
        assert _parse_int_digits("123") == 123


def _box(text: str, cx: float) -> OCRBox:
    return OCRBox(text=text, confidence=0.9, bbox=(cx - 5.0, 0.0, 10.0, 10.0))


class TestPostgameRowParser:
    def _row(self, text, band, cx):
        return _parse_single_player_tokens(
            "blue", 0, [_box(text, cx)], half_origin=0.0, half_width=100.0, bands={band: (0.0, 1.0)}
        )

    @pytest.mark.parametrize("text", BAD_TEXTS + ["1/2/3③", "١/٢/٣"])
    def test_kda_rejects(self, text):
        row = self._row(text, "kda", 40.0)
        assert (row.kills, row.deaths, row.assists) == (None, None, None)

    @pytest.mark.parametrize("text", ["١٢,٣٤٥", "12,345③", "１２３４５", "١٢K"])
    def test_gold_rejects(self, text):
        row = self._row(text, "gold", 55.0)
        assert row.gold is None

    @pytest.mark.parametrize("text", ["٥٠%", "５０%", "50%③"])
    def test_kp_rejects(self, text):
        row = self._row(text, "kp", 75.0)
        assert row.teamfight_participation is None

    @pytest.mark.parametrize("text", ["١٢.٥", "１２.５", "12.5③"])
    def test_mvp_score_rejects(self, text):
        row = self._row(text, "mvp", 85.0)
        assert row.mvp_score is None

    @pytest.mark.parametrize("text", ["١٢٣٤٥", "１２３４５", "12345③"])
    def test_damage_rejects(self, text):
        row = self._row(text, "hero_damage", 74.0)
        assert row.hero_damage is None

    @pytest.mark.parametrize("text", ["12,345 ③", "③ 12,345", "12345 ٣"])
    def test_gold_separate_non_ascii_digit_rejects(self, text):
        # Digit apart from the number: the gold regex still extracts 12345, so only the
        # whole-reading non-ASCII guard keeps it NULL (T-0173 post-game gold guard).
        row = self._row(text, "gold", 55.0)
        assert row.gold is None

    @pytest.mark.parametrize("text", ["12.5 ③", "③ 12.5"])
    def test_mvp_score_separate_non_ascii_digit_rejects(self, text):
        row = self._row(text, "mvp", 85.0)
        assert row.mvp_score is None

    @pytest.mark.parametrize("text", ["MVP ③", "MVP ٣"])
    def test_mvp_flag_separate_non_ascii_digit_rejects(self, text):
        # 'MVP ③' must not set the MVP flag: the token regex sees 'MVP', the guard sees ③ (T-0173).
        row = self._row(text, "mvp", 85.0)
        assert row.is_mvp is None

    @pytest.mark.parametrize("text", ["12345 ③", "③ 12345"])
    def test_damage_separate_non_ascii_digit_rejects(self, text):
        row = self._row(text, "hero_damage", 74.0)
        assert row.hero_damage is None

    @pytest.mark.parametrize("text", BAD_TEXTS + ["٣٠٠", "３００"])
    def test_gpm_rejects(self, text):
        row = self._row(text, "gpm", 50.0)
        assert row.gpm is None

    def test_ascii_still_parses(self):
        row = self._row("1/2/3", "kda", 40.0)
        assert (row.kills, row.deaths, row.assists) == (1, 2, 3)
        row = self._row("12,345", "gold", 55.0)
        assert row.gold == 12345
        row = self._row("50%", "kp", 75.0)
        assert row.teamfight_participation == 0.5
        row = self._row("12.5", "mvp", 85.0)
        assert row.mvp_score == 12.5
        row = self._row("12345", "hero_damage", 74.0)
        assert row.hero_damage == 12345
        row = self._row("300", "gpm", 50.0)
        assert row.gpm == 300.0


class _StubRapid:
    def __init__(self, text: Optional[str], conf: float = 0.9):
        self.text = text
        self.conf = conf

    def read_line(self, _img):
        return (self.text, self.conf)


class _StubVision:
    def read_boxes(self, _img, **_kw):
        return []


def _kda_crop() -> np.ndarray:
    """Three vertical digit blobs separated by two forward-slanted '/' strokes."""
    img = np.zeros((20, 60, 3), np.uint8)
    for x in (2, 20, 38):
        cv2.rectangle(img, (x, 2), (x + 4, 18), (255, 255, 255), -1)
    cv2.line(img, (12, 18), (15, 2), (255, 255, 255), 1)
    cv2.line(img, (30, 18), (33, 2), (255, 255, 255), 1)
    return img


class TestPostgameGeometricKda:
    @pytest.mark.parametrize("text", BAD_TEXTS + ["١٢", "１２"])
    def test_segment_reads_reject(self, text):
        out = _parse_kda_box_geometrically(
            _kda_crop(), vision=_StubVision(), rapid=_StubRapid(text)
        )
        assert out is None

    def test_ascii_still_parses(self):
        out = _parse_kda_box_geometrically(
            _kda_crop(), vision=_StubVision(), rapid=_StubRapid("2")
        )
        assert out == (2, 2, 2, 0.9)


class _SpyMatcher(FixedFontDigitMatcher):
    def __init__(self):
        super().__init__()
        self.learned: List[str] = []

    def learn(self, roi_key, crop_bgr, text, **kw):
        self.learned.append(text)
        return super().learn(roi_key, crop_bgr, text, **kw)


def _hud_reader(text: str, conf: float):
    profile = LayoutProfile(
        name="t",
        description="",
        reference_resolution=(200, 100),
        groups={"top_bar": {"blue_kills": ROI(0.1, 0.0, 0.1, 0.5)}},
    )
    spy = _SpyMatcher()
    reader = HUDReader(profile, rapid_engine=_StubRapid(text, conf), digit_matcher=spy)
    return reader, spy


class TestHudLearnGate:
    @pytest.mark.parametrize("text", ["③", "٣", "１２"])
    def test_non_ascii_never_learned(self, text):
        reader, spy = _hud_reader(text, 0.95)
        frame = np.zeros((100, 200, 3), np.uint8)
        reader._read_text(frame, "blue_kills")
        assert spy.learned == []

    def test_ascii_still_learned(self):
        reader, spy = _hud_reader("7", 0.95)
        frame = np.zeros((100, 200, 3), np.uint8)
        reader._read_text(frame, "blue_kills")
        assert spy.learned == ["7"]


def _digit_crop(ch: str) -> np.ndarray:
    img = np.zeros((32, 32, 3), np.uint8)
    cv2.putText(img, ch, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img


class TestFixedFontGates:
    def _bank(self) -> FixedFontDigitMatcher:
        m = FixedFontDigitMatcher(min_agree_reads=3)
        crop = _digit_crop("3")
        for i, fk in enumerate(("a", "b", "c")):
            m.learn("roi", crop, "3", confidence=0.9, field_key=fk, vod_time_s=float(i))
        assert m.has_template("roi", "3")
        return m

    @pytest.mark.parametrize("text", ["③", "٣", "３"])
    def test_verify_rejects_non_ascii(self, text):
        m = self._bank()
        assert m.verify("roi", _digit_crop("3"), text) is False

    @pytest.mark.parametrize("text", ["③", "٣", "３"])
    def test_learn_rejects_non_ascii(self, text):
        m = self._bank()
        assert m.learn("roi", _digit_crop("8"), text, confidence=0.9) is False
        assert text not in m._pending.get("roi", {})
        assert not m.has_template("roi", text)

    def test_ascii_verify_still_passes(self):
        m = self._bank()
        assert m.verify("roi", _digit_crop("3"), "3") is True

    def test_t0177_verify_ignores_border_sliver_and_rejects_wrong_interior_digit(self):
        m = self._bank()
        crop_with_edge = _digit_crop("3")
        # Add a bright icon sliver touching the right edge (x = 27..32).
        crop_with_edge[6:26, 27:32] = (255, 255, 255)
        assert m.verify("roi", crop_with_edge, "3") is True
        # T-0254: sliver touching the LEFT edge (x = 0..4) puts the sliver at glyph_boxes[0];
        # taking glyph_boxes[:1] instead of filtering interior boxes fails here.
        crop_with_left_edge = _digit_crop("3")
        crop_with_left_edge[6:26, 0:4] = (255, 255, 255)
        assert m.verify("roi", crop_with_left_edge, "3") is True
        # A different interior digit with the same edge sliver must still be rejected.
        wrong_with_edge = _digit_crop("1")
        wrong_with_edge[6:26, 27:32] = (255, 255, 255)
        assert m.verify("roi", wrong_with_edge, "3") is False


def test_t0177_light_counter_falls_back_to_raw_on_non_digit_cleaned_read():
    class _AlternatingRapid:
        def __init__(self):
            self.calls = 0

        def read_line(self, img):
            self.calls += 1
            # First call is the padded 3x upscale of the HSV-cleaned crop -> distorted 'B'.
            if self.calls == 1:
                return ("B", 0.46)
            # Fallback call is the original uncleaned crop -> crisp '8'.
            return ("8", 0.98)

    profile = LayoutProfile(
        name="t_light",
        description="",
        reference_resolution=(200, 100),
        groups={"top_bar": {"red_turret": ROI(0.1, 0.1, 0.15, 0.35)}},
    )
    frame = np.full((100, 200, 3), 240, dtype=np.uint8)
    reader = HUDReader(profile, rapid_engine=_AlternatingRapid())
    txt, conf = reader._read_text(frame, "red_turret")
    assert txt == "8"
    assert conf == pytest.approx(0.98)


def test_t0254_light_counter_fallback_rejects_multidigit_and_low_conf_raw_reads():
    """T-0254 / T-0177 guard: raw light-counter fallback accepts ONLY single-digit >= 0.85 reads."""

    class _SeqRapid:
        def __init__(self, second_ret):
            self.calls = 0
            self.second_ret = second_ret

        def read_line(self, img):
            self.calls += 1
            if self.calls == 1:
                return ("B", 0.40)
            return self.second_ret

    profile = LayoutProfile(
        name="t_light_guard",
        description="",
        reference_resolution=(200, 100),
        groups={"top_bar": {"red_turret": ROI(0.1, 0.1, 0.15, 0.35)}},
    )
    frame = np.full((100, 200, 3), 240, dtype=np.uint8)

    # Multi-digit '12' from raw fallback must NOT override the failed cleaned read.
    txt_multi, _ = HUDReader(profile, rapid_engine=_SeqRapid(("12", 0.99)))._read_text(frame, "red_turret")
    assert txt_multi != "12"

    # Low-confidence single-digit '5' (0.70 < 0.85) must NOT override the failed cleaned read.
    txt_low, _ = HUDReader(profile, rapid_engine=_SeqRapid(("5", 0.70)))._read_text(frame, "red_turret")
    assert txt_low != "5"
