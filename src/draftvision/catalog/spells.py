"""Canonical MLBB Battle Spell cooldown rules and ADR-0007 cast-time back-projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

PULL_YOURSELF_TOGETHER_SKILL_ID = 61110
PYT_BASE_CDR = 0.12
PYT_PER_KA_CDR = 0.01
PYT_MAX_CDR = 0.20


@dataclass(frozen=True)
class BattleSpellSpec:
    skill_id: int
    name: str
    base_cd_s: float
    variants: Tuple[str, ...] = ()
    kill_cd_reduction: float = 0.0
    cancel_refund_s: float = 0.0


BATTLE_SPELLS: Tuple[BattleSpellSpec, ...] = (
    BattleSpellSpec(20020, "Retribution", 35.0, variants=("Ice", "Flame", "Bloody")),
    BattleSpellSpec(20140, "Flameshot", 50.0),
    BattleSpellSpec(20030, "Inspire", 75.0),
    BattleSpellSpec(20050, "Revitalize", 75.0),
    BattleSpellSpec(20060, "Aegis", 75.0),
    BattleSpellSpec(20070, "Petrify", 75.0),
    BattleSpellSpec(20160, "Arrival", 75.0, cancel_refund_s=30.0),
    BattleSpellSpec(20190, "Vengeance", 75.0),
    BattleSpellSpec(20150, "Execute", 90.0, kill_cd_reduction=0.40),
    BattleSpellSpec(20080, "Purify", 90.0),
    BattleSpellSpec(20040, "Sprint", 100.0),
    BattleSpellSpec(20100, "Flicker", 120.0),
)

SPELLS_BY_NAME: Dict[str, BattleSpellSpec] = {s.name: s for s in BATTLE_SPELLS}
SPELLS_BY_ID: Dict[int, BattleSpellSpec] = {s.skill_id: s for s in BATTLE_SPELLS}


@dataclass(frozen=True)
class CastWindow:
    """Reconstructed cast timing with explicit ADR-0007 uncertainty metadata."""

    spell_name: str
    t_cast_s: Optional[float]
    t_cast_min_s: float
    t_cast_max_s: float
    estimated_ready_s: float
    cooldown_source: str


def pyt_cdr(kills_and_assists: int = 0) -> float:
    """Pull Yourself Together spell CDR: 12% base + 1%/KA capped at 20%."""
    ka = max(0, int(kills_and_assists))
    return round(min(PYT_MAX_CDR, PYT_BASE_CDR + PYT_PER_KA_CDR * ka), 4)


def effective_cooldown_s(
    spell_name: str,
    *,
    has_pyt: bool = False,
    kills_and_assists: int = 0,
    killed_target: bool = False,
    channel_canceled: bool = False,
) -> float:
    """Compute exact spell cooldown in seconds under emblem and spell-specific rules."""
    spec = SPELLS_BY_NAME[spell_name]
    cd = spec.base_cd_s
    if has_pyt:
        cd *= 1.0 - pyt_cdr(kills_and_assists)
    if killed_target and spec.kill_cd_reduction > 0.0:
        cd *= 1.0 - spec.kill_cd_reduction
    if channel_canceled and spec.cancel_refund_s > 0.0:
        cd = max(0.0, cd - spec.cancel_refund_s)
    return round(cd, 2)


def back_project_cast_window(
    spell_name: str,
    t_obs_s: float,
    remaining_s: float,
    *,
    observed_edge: bool = False,
    has_pyt: Optional[bool] = None,
    kills_and_assists: int = 0,
) -> CastWindow:
    """
    Reconstruct cast timestamp and ready timestamp from an observed countdown.

    When `observed_edge` is True (live READY -> ON_COOLDOWN transition), `t_cast_s`
    equals `t_obs_s`. When mid-countdown is observed after replay/occlusion and
    emblem status `has_pyt` is unknown (`None`), `t_cast_s` stays `None` and the
    valid `[min, max]` cast interval is returned instead of fabricating a second.
    """
    spec = SPELLS_BY_NAME[spell_name]
    ready_s = round(t_obs_s + remaining_s, 2)

    if observed_edge:
        return CastWindow(
            spell_name=spell_name,
            t_cast_s=round(t_obs_s, 2),
            t_cast_min_s=round(t_obs_s, 2),
            t_cast_max_s=round(t_obs_s, 2),
            estimated_ready_s=ready_s,
            cooldown_source="observed_edge",
        )

    if has_pyt is False:
        cd = spec.base_cd_s
        t_cast = max(0.0, round(ready_s - cd, 2))
        return CastWindow(
            spell_name=spell_name,
            t_cast_s=t_cast,
            t_cast_min_s=t_cast,
            t_cast_max_s=t_cast,
            estimated_ready_s=ready_s,
            cooldown_source="back_projected_base",
        )

    if has_pyt is True:
        cd = effective_cooldown_s(
            spell_name, has_pyt=True, kills_and_assists=kills_and_assists
        )
        t_cast = max(0.0, round(ready_s - cd, 2))
        return CastWindow(
            spell_name=spell_name,
            t_cast_s=t_cast,
            t_cast_min_s=t_cast,
            t_cast_max_s=t_cast,
            estimated_ready_s=ready_s,
            cooldown_source="back_projected_pyt_range",
        )

    # Emblem unknown: bracket between base CD (earliest cast) and max-stack PYT (latest cast).
    cd_max = spec.base_cd_s
    cd_min = round(spec.base_cd_s * (1.0 - PYT_MAX_CDR), 2)
    return CastWindow(
        spell_name=spell_name,
        t_cast_s=None,
        t_cast_min_s=max(0.0, round(ready_s - cd_max, 2)),
        t_cast_max_s=max(0.0, round(ready_s - cd_min, 2)),
        estimated_ready_s=ready_s,
        cooldown_source="back_projected_pyt_range",
    )
