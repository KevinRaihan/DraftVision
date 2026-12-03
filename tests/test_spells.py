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

    assert effective_cooldown_s("Flicker", has_pyt=False) == 120.0
    assert effective_cooldown_s("Flicker", has_pyt=True, kills_and_assists=0) == 105.6
    assert effective_cooldown_s("Flicker", has_pyt=True, kills_and_assists=8) == 96.0

    # Execute 40% reduction on kill -> 54s base
    assert effective_cooldown_s("Execute", killed_target=True) == 54.0
    # Arrival 30s refund on canceled 3s channel -> 45s base
    assert effective_cooldown_s("Arrival", channel_canceled=True) == 45.0


def test_back_project_cast_window_respects_adr0007_uncertainty():
    # Live observed edge gives exact t_cast
    edge = back_project_cast_window("Flicker", t_obs_s=310.0, remaining_s=105.0, observed_edge=True)
    assert edge.t_cast_s == 310.0
    assert edge.estimated_ready_s == 415.0
    assert edge.cooldown_source == "observed_edge"

    # Mid-countdown after replay with unknown PYT emblem keeps t_cast_s=None and brackets [min, max]
    unk = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=None)
    assert unk.t_cast_s is None
    assert unk.estimated_ready_s == 460.0
    assert unk.t_cast_min_s == 340.0  # 460 - 120 (0% CDR)
    assert unk.t_cast_max_s == 364.0  # 460 - 96 (20% PYT CDR)
    assert unk.cooldown_source == "back_projected_pyt_range"

    # Known non-PYT back-projection
    base = back_project_cast_window("Flicker", t_obs_s=400.0, remaining_s=60.0, has_pyt=False)
    assert base.t_cast_s == 340.0
    assert base.cooldown_source == "back_projected_base"
