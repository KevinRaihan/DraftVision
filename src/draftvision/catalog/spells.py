"""Canonical MLBB Battle Spell cooldown rules and ADR-0007 cast-time back-projection.

Pull Yourself Together (emblem skillid 61110) patch history:
- Pre-1.9.32 (including M6 Patch 1.9.29, and the current Rone Arena academy text:
  "Cooldowns of Battle Spells and equipment's active skills are reduced by 15%"):
  flat 15% cooldown reduction (`pyt_mode="flat_15"`).
- Post-1.9.32 (MPL S15/S16+): 12% base + 1% per Kill/Assist, capped at 20%
  (`pyt_mode="scaling"`, default).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

PULL_YOURSELF_TOGETHER_SKILL_ID = 61110
PYT_FLAT_CDR = 0.15
PYT_BASE_CDR = 0.12
PYT_PER_KA_CDR = 0.01
PYT_MAX_CDR = 0.20

VALID_PYT_MODES = ("scaling", "flat_15", "unknown")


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
CANONICAL_SPELL_NAMES: Tuple[str, ...] = tuple(s.name for s in BATTLE_SPELLS)


@dataclass(frozen=True)
class CastWindow:
    """Reconstructed cast timing with explicit ADR-0007 uncertainty metadata."""

    spell_name: str
    t_cast_s: Optional[float]
    t_cast_min_s: Optional[float]
    t_cast_max_s: Optional[float]
    estimated_ready_s: float
    cooldown_source: str
    impossible_cast: bool = False


def pyt_cdr(kills_and_assists: int = 0, *, pyt_mode: str = "scaling") -> float:
    """Pull Yourself Together spell CDR under either post-1.9.32 scaling or pre-1.9.32 flat 15%.

    `kills_and_assists` is the player's K+A count at cast time.
    """
    if pyt_mode not in ("scaling", "flat_15"):
        raise ValueError(f"Invalid pyt_mode {pyt_mode!r}; expected 'scaling' or 'flat_15'")
    if pyt_mode == "flat_15":
        return PYT_FLAT_CDR
    ka = max(0, int(kills_and_assists))
    return round(min(PYT_MAX_CDR, PYT_BASE_CDR + PYT_PER_KA_CDR * ka), 4)


def _pyt_cdr_bounds(
    has_pyt: Optional[bool],
    kills_and_assists: Optional[int],
    pyt_mode: str,
) -> Tuple[float, float]:
    """Return `(cdr_min, cdr_max)` covering emblem and patch-rule uncertainty.

    `kills_and_assists` is defined at cast time (MLBB snapshots PYT CDR on cast).
    """
    if pyt_mode not in VALID_PYT_MODES:
        raise ValueError(f"Invalid pyt_mode {pyt_mode!r}; expected one of {VALID_PYT_MODES}")
    if has_pyt is False:
        return (0.0, 0.0)
    if has_pyt is True:
        if pyt_mode == "flat_15":
            return (PYT_FLAT_CDR, PYT_FLAT_CDR)
        if pyt_mode == "scaling":
            if kills_and_assists is None:
                return (PYT_BASE_CDR, PYT_MAX_CDR)
            exact = pyt_cdr(kills_and_assists, pyt_mode="scaling")
            return (exact, exact)
        # pyt_mode == "unknown": cover both pre-1.9.32 flat 15% and post-1.9.32 scaling.
        if kills_and_assists is None:
            return (min(PYT_BASE_CDR, PYT_FLAT_CDR), max(PYT_MAX_CDR, PYT_FLAT_CDR))
        sc = pyt_cdr(kills_and_assists, pyt_mode="scaling")
        return (min(sc, PYT_FLAT_CDR), max(sc, PYT_FLAT_CDR))
    # Emblem unobserved: bracket from 0% CDR up to the maximum possible PYT CDR.
    max_cdr = PYT_FLAT_CDR if pyt_mode == "flat_15" else PYT_MAX_CDR
    return (0.0, max_cdr)


def effective_cooldown_s(
    spell_name: str,
    *,
    has_pyt: bool = False,
    kills_and_assists: int = 0,
    pyt_mode: str = "scaling",
    killed_target: bool = False,
    channel_canceled: bool = False,
) -> float:
    """Compute exact spell cooldown in seconds under emblem and spell-specific rules."""
    spec = SPELLS_BY_NAME[spell_name]
    cd = spec.base_cd_s
    if has_pyt:
        cd *= 1.0 - pyt_cdr(kills_and_assists, pyt_mode=pyt_mode)
    if killed_target and spec.kill_cd_reduction > 0.0:
        cd *= 1.0 - spec.kill_cd_reduction
    if channel_canceled and spec.cancel_refund_s > 0.0:
        cd = max(0.0, cd - spec.cancel_refund_s)
    return round(cd, 2)


def _cooldown_bounds_s(
    spec: BattleSpellSpec,
    *,
    has_pyt: Optional[bool],
    kills_and_assists: Optional[int],
    pyt_mode: str,
    killed_target: Optional[bool],
    channel_canceled: Optional[bool],
) -> Tuple[float, float]:
    """Return `(cd_min_s, cd_max_s)` across all unknown emblem and spell-reset modifiers."""
    cdr_min, cdr_max = _pyt_cdr_bounds(has_pyt, kills_and_assists, pyt_mode)
    # Longest cooldown uses smallest CDR; shortest cooldown uses largest CDR.
    cd_max = spec.base_cd_s * (1.0 - cdr_min)
    cd_min = spec.base_cd_s * (1.0 - cdr_max)

    if spec.kill_cd_reduction > 0.0:
        if killed_target is True:
            cd_max *= 1.0 - spec.kill_cd_reduction
            cd_min *= 1.0 - spec.kill_cd_reduction
        elif killed_target is None:
            cd_min *= 1.0 - spec.kill_cd_reduction

    if spec.cancel_refund_s > 0.0:
        if channel_canceled is True:
            cd_max = max(0.0, cd_max - spec.cancel_refund_s)
            cd_min = max(0.0, cd_min - spec.cancel_refund_s)
        elif channel_canceled is None:
            cd_min = max(0.0, cd_min - spec.cancel_refund_s)

    return (round(cd_min, 2), round(cd_max, 2))


def back_project_cast_window(
    spell_name: str,
    t_obs_s: float,
    remaining_s: float,
    *,
    observed_edge: bool = False,
    has_pyt: Optional[bool] = None,
    kills_and_assists: Optional[int] = None,
    pyt_mode: str = "unknown",
    killed_target: Optional[bool] = None,
    channel_canceled: Optional[bool] = None,
    resolution_s: float = 1.0,
) -> CastWindow:
    """
    Reconstruct cast timing and ready timestamp from an observed countdown (ADR-0007).

    Only a live `observed_edge=True` (READY -> ON_COOLDOWN) produces an exact `t_cast_s`.
    Mid-countdown observations keep `t_cast_s=None` and widen `[t_cast_min_s, t_cast_max_s]`
    by `resolution_s` on both ends to account for whole-second HUD quantization, clamping
    to `[0.0, t_obs_s]`. `kills_and_assists` is the player's K+A count at cast time.
    Default `pyt_mode="unknown"` brackets both pre-1.9.32 flat 15% and post-1.9.32 scaling.
    If the implied cast lies strictly before `0.0` or strictly after `t_obs_s` (or
    `remaining_s < 0`), returns `None` bounds with `impossible_cast=True`.
    """
    if resolution_s < 0.0:
        raise ValueError(f"resolution_s must be >= 0, got {resolution_s}")
    spec = SPELLS_BY_NAME[spell_name]
    ready_s = round(t_obs_s + remaining_s, 2)

    if remaining_s < 0.0:
        return CastWindow(
            spell_name=spell_name,
            t_cast_s=None,
            t_cast_min_s=None,
            t_cast_max_s=None,
            estimated_ready_s=max(0.0, ready_s),
            cooldown_source="impossible_countdown",
            impossible_cast=True,
        )

    if observed_edge:
        t_exact = round(t_obs_s, 2)
        t_min = round(max(0.0, t_obs_s - resolution_s), 2)
        # Floored integer HUD clocks can display t_obs_s = floor(t_true) up to +1.0s behind true time.
        t_max = round(t_obs_s + resolution_s, 2)
        return CastWindow(
            spell_name=spell_name,
            t_cast_s=t_exact,
            t_cast_min_s=t_min,
            t_cast_max_s=t_max,
            estimated_ready_s=ready_s,
            cooldown_source="observed_edge",
            impossible_cast=False,
        )

    cd_min, cd_max = _cooldown_bounds_s(
        spec,
        has_pyt=has_pyt,
        kills_and_assists=kills_and_assists,
        pyt_mode=pyt_mode,
        killed_target=killed_target,
        channel_canceled=channel_canceled,
    )

    raw_min = round(ready_s - cd_max - resolution_s, 2)
    raw_max = round(ready_s - cd_min + resolution_s, 2)

    if raw_max < 0.0 or raw_min > t_obs_s:
        return CastWindow(
            spell_name=spell_name,
            t_cast_s=None,
            t_cast_min_s=None,
            t_cast_max_s=None,
            estimated_ready_s=ready_s,
            cooldown_source="impossible_countdown",
            impossible_cast=True,
        )

    clamped_min = round(max(0.0, raw_min), 2)
    clamped_max = round(min(t_obs_s, raw_max), 2)
    source = (
        "back_projected_base"
        if has_pyt is False and cd_min == cd_max
        else "back_projected_pyt_range"
    )
    return CastWindow(
        spell_name=spell_name,
        t_cast_s=None,
        t_cast_min_s=clamped_min,
        t_cast_max_s=clamped_max,
        estimated_ready_s=ready_s,
        cooldown_source=source,
        impossible_cast=False,
    )
