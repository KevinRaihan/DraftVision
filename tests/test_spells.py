import math
import pytest

from draftvision.catalog.spells import (
    BATTLE_SPELLS,
    SPELLS_BY_NAME,
    back_project_cast_window,
    effective_cooldown_s,
    pyt_cdr,
)


def test_all_twelve_canonical_spells_registered():
    assert len(BATTLE_SPELLS) == 12
    assert SPELLS_BY_NAME["Retribution"].base_cd_s == 35.0
    assert SPELLS_BY_NAME["Flicker"].base_cd_s == 120.0
    assert SPELLS_BY_NAME["Purify"].base_cd_s == 90.0
    assert SPELLS_BY_NAME["Execute"].base_cd_s == 90.0
    assert SPELLS_BY_NAME["Arrival"].base_cd_s == 75.0


def test_emblem_and_spell_special_cooldown_rules():
    assert pyt_cdr(0) == 0.12
    assert pyt_cdr(5) == 0.17
    assert pyt_cdr(12) == 0.20
    assert pyt_cdr(0, pyt_mode="flat_15") == 0.15

    with pytest.raises(ValueError):
        pyt_cdr(0, pyt_mode="invalid")

    assert effective_cooldown_s("Flicker", has_pyt=False) == 120.0
    assert effective_cooldown_s("Flicker", has_pyt=True, kills_and_assists=0) == 105.6
    assert effective_cooldown_s("Flicker", has_pyt=True, kills_and_assists=8) == 96.0
    assert effective_cooldown_s("Flicker", has_pyt=True, pyt_mode="flat_15") == 102.0

    assert effective_cooldown_s("Execute", killed_target=True) == 54.0
    assert effective_cooldown_s("Arrival", channel_canceled=True) == 45.0


def test_back_project_widens_for_resolution_and_never_fabricates_exact_t_cast():
    edge = back_project_cast_window("Flicker", t_obs_s=310.0, remaining_s=105.0, observed_edge=True, resolution_s=1.0)
    assert edge.t_cast_s == 310.0
    assert edge.t_cast_min_s == 309.0 and edge.t_cast_max_s == 311.0
    assert edge.estimated_ready_s == 415.0
    assert edge.cooldown_source == "observed_edge"
    assert edge.impossible_cast is False

    # Unknown emblem + resolution_s=1.0 widens [340, 364] -> [339, 365]
    unk = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=None, resolution_s=1.0)
    assert unk.t_cast_s is None
    assert unk.t_cast_min_s == 339.0
    assert unk.t_cast_max_s == 365.0
    assert unk.cooldown_source == "back_projected_pyt_range"

    # Default pyt_mode="unknown" with known PYT + K/A=0 covers BOTH scaling (12%) and flat_15 (15%).
    pyt_unk_mode = back_project_cast_window(
        "Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=True, kills_and_assists=0, resolution_s=1.0
    )
    assert pyt_unk_mode.t_cast_s is None
    assert pyt_unk_mode.t_cast_min_s == 353.4  # 460 - 105.6 - 1.0
    assert pyt_unk_mode.t_cast_max_s == 359.0  # 460 - 102.0 + 1.0

    # Known non-PYT mid-countdown keeps t_cast_s=None and non-zero bracket width from resolution_s=1.0
    base = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=False, resolution_s=1.0)
    assert base.t_cast_s is None
    assert base.t_cast_min_s == 339.0 and base.t_cast_max_s == 341.0
    assert base.cooldown_source == "back_projected_base"

    # t_cast_max_s never exceeds t_obs_s even when remaining_s == base_cd_s
    just_cast = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=120.0, has_pyt=None, resolution_s=1.0)
    assert just_cast.impossible_cast is False
    assert just_cast.t_cast_max_s <= 400.0


def test_execute_arrival_brackets_and_both_impossible_cast_directions():
    exec_no_pyt = back_project_cast_window(
        "Execute", t_obs_s=330.0, remaining_s=24.0, has_pyt=False, killed_target=None, resolution_s=1.0
    )
    assert exec_no_pyt.t_cast_s is None
    assert exec_no_pyt.t_cast_min_s == 263.0  # 354 - 90 - 1
    assert exec_no_pyt.t_cast_max_s == 301.0  # 354 - 54 + 1

    arr_unk = back_project_cast_window(
        "Arrival", t_obs_s=200.0, remaining_s=20.0, has_pyt=None, channel_canceled=None, resolution_s=1.0
    )
    assert arr_unk.t_cast_s is None
    assert arr_unk.t_cast_min_s == 144.0  # 220 - 75 - 1
    assert arr_unk.t_cast_max_s == 191.0  # 220 - 30 + 1

    # Impossible before t=0
    imp_past = back_project_cast_window("Flicker", t_obs_s=10.0, remaining_s=50.0, has_pyt=None)
    assert imp_past.impossible_cast is True
    assert imp_past.t_cast_min_s is None and imp_past.t_cast_max_s is None
    assert imp_past.cooldown_source == "impossible_countdown"

    # Impossible future cast (e.g. Flicker at t=400s with 150s remaining -> raw_min = 429 > 400)
    imp_future = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=150.0, has_pyt=None)
    assert imp_future.impossible_cast is True
    assert imp_future.t_cast_s is None and imp_future.t_cast_min_s is None and imp_future.t_cast_max_s is None
    assert imp_future.cooldown_source == "impossible_countdown"


def test_whole_second_quantization_sweep_has_zero_misses():
    # Sweep all 12 spells x fractional cast offsets x PYT rules x floor/ceil/round countdown display.
    misses = 0
    checked = 0
    for spec in BATTLE_SPELLS:
        for has_pyt, ka, true_mode in (
            (False, 0, "scaling"),
            (True, 0, "scaling"),
            (True, 5, "scaling"),
            (True, 10, "scaling"),
            (True, 0, "flat_15"),
        ):
            for killed in ((False, True) if spec.kill_cd_reduction > 0 else (False,)):
                for canceled in ((False, True) if spec.cancel_refund_s > 0 else (False,)):
                    true_cd = effective_cooldown_s(
                        spec.name,
                        has_pyt=has_pyt,
                        kills_and_assists=ka,
                        pyt_mode=true_mode,
                        killed_target=killed,
                        channel_canceled=canceled,
                    )
                    for t_cast_true in (150.0, 150.25, 150.5, 150.75):
                        for elapsed in (1.2, 7.6, true_cd * 0.5, max(1.0, true_cd - 2.3)):
                            t_obs = round(t_cast_true + elapsed, 2)
                            r_true = true_cd - elapsed
                            if r_true <= 1.0:
                                continue
                            for quant in (math.floor, math.ceil, round):
                                r_disp = float(quant(r_true))
                                cw = back_project_cast_window(
                                    spec.name,
                                    t_obs,
                                    r_disp,
                                    observed_edge=False,
                                    has_pyt=has_pyt,
                                    kills_and_assists=ka,
                                    pyt_mode="unknown",
                                    killed_target=None if spec.kill_cd_reduction > 0 else False,
                                    channel_canceled=None if spec.cancel_refund_s > 0 else False,
                                    resolution_s=1.0,
                                )
                                checked += 1
                                if cw.impossible_cast or not (cw.t_cast_min_s <= t_cast_true <= cw.t_cast_max_s):
                                    misses += 1
    assert checked > 2000
    assert misses == 0
