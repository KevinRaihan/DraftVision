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


def test_back_project_never_fabricates_exact_t_cast_without_observed_edge():
    edge = back_project_cast_window("Flicker", t_obs_s=310.0, remaining_s=105.0, observed_edge=True)
    assert edge.t_cast_s == 310.0
    assert edge.t_cast_min_s == 310.0 and edge.t_cast_max_s == 310.0
    assert edge.estimated_ready_s == 415.0
    assert edge.cooldown_source == "observed_edge"
    assert edge.impossible_cast is False

    # Unknown emblem brackets [0%, 20%] PYT CDR
    unk = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=None)
    assert unk.t_cast_s is None
    assert unk.t_cast_min_s == 340.0
    assert unk.t_cast_max_s == 364.0
    assert unk.cooldown_source == "back_projected_pyt_range"

    # Known PYT with unknown kills_and_assists brackets [12%, 20%] instead of assuming 0 K/A
    pyt_unk_ka = back_project_cast_window(
        "Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=True, kills_and_assists=None
    )
    assert pyt_unk_ka.t_cast_s is None
    assert pyt_unk_ka.t_cast_min_s == 354.4  # 460 - 105.6
    assert pyt_unk_ka.t_cast_max_s == 364.0  # 460 - 96.0

    # Known non-PYT mid-countdown still keeps t_cast_s=None without observed edge
    base = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=False)
    assert base.t_cast_s is None
    assert base.t_cast_min_s == 340.0 and base.t_cast_max_s == 340.0
    assert base.cooldown_source == "back_projected_base"


def test_execute_and_arrival_brackets_and_impossible_cast_flag():
    # Execute cast at 300s with kill reset (54s CD) -> observed at 330s with 24s left (ready=354s)
    exec_no_pyt = back_project_cast_window(
        "Execute", t_obs_s=330.0, remaining_s=24.0, has_pyt=False, killed_target=None
    )
    assert exec_no_pyt.t_cast_s is None
    assert exec_no_pyt.t_cast_min_s == 264.0  # 354 - 90
    assert exec_no_pyt.t_cast_max_s == 300.0  # 354 - 54 (contains true cast 300s!)

    exec_unk = back_project_cast_window(
        "Execute", t_obs_s=330.0, remaining_s=24.0, has_pyt=None, killed_target=None
    )
    assert exec_unk.t_cast_s is None
    assert exec_unk.t_cast_min_s == 264.0
    assert exec_unk.t_cast_max_s == 310.8  # 354 - (90 * 0.8 * 0.6 = 43.2)

    # Arrival with unknown cancel and unknown PYT: lower CD = max(0, 75*0.8 - 30) = 30s
    arr_unk = back_project_cast_window(
        "Arrival", t_obs_s=200.0, remaining_s=20.0, has_pyt=None, channel_canceled=None
    )
    assert arr_unk.t_cast_s is None
    assert arr_unk.t_cast_min_s == 145.0  # 220 - 75
    assert arr_unk.t_cast_max_s == 190.0  # 220 - 30

    # Impossible negative cast (e.g., OCR misread 10s clock with 50s remaining -> ready=60s < min Flicker CD 96s)
    imp = back_project_cast_window("Flicker", t_obs_s=10.0, remaining_s=50.0, has_pyt=None)
    assert imp.impossible_cast is True
    assert imp.t_cast_s is None and imp.t_cast_min_s is None and imp.t_cast_max_s is None
    assert imp.cooldown_source == "impossible_countdown"
