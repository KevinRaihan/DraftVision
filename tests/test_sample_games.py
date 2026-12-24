"""T-0320: drawing the games a season is tuned and judged on."""

from __future__ import annotations

import csv

import pytest

from draftvision.batch import load_match_list
from draftvision.cli import main
from draftvision.game_list import GameLink, sample_games, write_game_list


def _game(stage, n, status="single_video"):
    return GameLink(
        match_id=f"{stage}_{n:03d}", source=f"https://example.invalid/{stage}{n}", title="t", status=status,
        game_key=f"{stage}#{n}", tournament=stage, tier=1, date=f"2031-{1 + n // 28:02d}-{1 + n % 28:02d}",
        start_s=None, next_start_s=None, duration_s=900,
    )


@pytest.fixture
def listed(tmp_path):
    games = [_game("Long", n) for n in range(200)] + [_game("Short", n) for n in range(8)] + [_game("Tiny", 0)]
    return write_game_list(games + [_game("Long", 900, "no_link"), _game("Unseen", 0, "no_link")], tmp_path / "all.csv")


def _drawn(path):
    with open(path, encoding="utf-8") as handle:
        return [r["match_id"] for r in csv.DictReader(handle)]


def test_every_stage_gets_its_share_but_never_fewer_than_the_minimum(listed, tmp_path):
    out = tmp_path / "dev.csv"
    assert sample_games(listed, out, share=0.05, at_least=3, seed="a") == {"Long": 10, "Short": 3, "Tiny": 1}
    drawn = _drawn(out)
    assert len(drawn) == len(set(drawn)) == 14 and "Long_900" not in drawn
    assert [e.match_id for e in load_match_list(out)] == drawn


def test_a_sample_spans_the_whole_stage(listed, tmp_path):
    out = tmp_path / "dev.csv"
    for seed in "abcdefgh":
        sample_games(listed, out, share=0.05, at_least=3, seed=seed)
        assert [int(m[-3:]) // 20 for m in _drawn(out) if m.startswith("Long")] == list(range(10))


def test_the_seed_decides_the_sample(listed, tmp_path):
    outs = [tmp_path / f"{i}.csv" for i in range(3)]
    for out, seed in zip(outs, "aab", strict=True):
        sample_games(listed, out, share=0.05, at_least=3, seed=seed)
    assert _drawn(outs[0]) == _drawn(outs[1]) != _drawn(outs[2])


def test_excluded_games_are_never_drawn(listed, tmp_path, capsys):
    dev, held = tmp_path / "dev.csv", tmp_path / "held.csv"
    sample_games(listed, dev, share=0.5, at_least=5, seed="a")
    args = ["sample-games", "--list", str(listed), "--out", str(held), "--share", "0.4", "--seed", "a"]
    assert main([*args, "--exclude", str(dev)]) == 0
    assert '"games": 83' in capsys.readouterr().out  # 80 of 200, 3 of 8, and the only Tiny game is taken
    assert not set(_drawn(dev)) & set(_drawn(held))
