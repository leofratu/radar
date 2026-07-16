"""
Engagement layer for SAM battery sandbox feel:
  - ThreatDirector: pressure, breach tracking, soft auto-reinforcements
  - MagazineState: ready-round magazines (no arcade score)
  - mission_brief: scenario text + soft win/lose conditions

Pure Python, deterministic when seed is set. Simulation owns call sites.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

NM_M = 1852.0
BREACH_RANGE_NM = 15.0
WARNING_RANGE_NM = 25.0
CLOSE_CONTACT_NM = 40.0
PRESSURE_BAND_NM = 60.0
EMPTY_SKY_REINFORCE_S = 60.0
REINFORCE_COOLDOWN_S = 180.0
CONTACT_STALE_S = 30.0

# Canonical ready-round keys (fire path may pass hawk-pip3 or hawk_pip3)
_DEFAULT_MAG = {
    "hawk": 12,
    "hawk_pip3": 6,
    "erint": 8,
}

_VARIANT_ALIASES = {
    "hawk": "hawk",
    "hawk-pip3": "hawk_pip3",
    "hawk_pip3": "hawk_pip3",
    "hawkpip3": "hawk_pip3",
    "erint": "erint",
}


def _norm_variant(variant: str) -> str:
    key = (variant or "").strip().lower().replace(" ", "")
    return _VARIANT_ALIASES.get(key, key.replace("-", "_"))


# ──────────────────────────────────────────────────────────────
#  Magazine
# ──────────────────────────────────────────────────────────────
class MagazineState:
    """
    Simple ready-round magazine.

    Defaults: hawk=12, hawk_pip3=6, erint=8.
    reload() starts a timer; tick_reload(dt) completes it.
    """

    DEFAULT_RELOAD_S = 45.0

    def __init__(
        self,
        hawk: int = 12,
        hawk_pip3: int = 6,
        erint: int = 8,
        reload_time_s: float = DEFAULT_RELOAD_S,
    ):
        self.rounds: Dict[str, int] = {
            "hawk": max(0, int(hawk)),
            "hawk_pip3": max(0, int(hawk_pip3)),
            "erint": max(0, int(erint)),
        }
        self.reload_time_s = float(reload_time_s)
        # variant -> seconds remaining; 0 / missing means idle
        self._reload_timers: Dict[str, float] = {}
        # pending add amounts while reloading (default full rack if not specified)
        self._reload_amounts: Dict[str, int] = {}

    def can_fire(self, variant: str) -> bool:
        key = _norm_variant(variant)
        return self.rounds.get(key, 0) > 0

    def consume(self, variant: str, n: int = 1) -> bool:
        """Consume n ready rounds. Returns False if insufficient."""
        key = _norm_variant(variant)
        n = max(1, int(n))
        if self.rounds.get(key, 0) < n:
            return False
        self.rounds[key] = self.rounds.get(key, 0) - n
        return True

    def start_reload(self, variant: str, amount: Optional[int] = None) -> bool:
        """
        Begin reload for variant. amount is rounds to add on completion
        (default: bring back to initial default for that cell).
        Returns False if already reloading that cell or unknown variant.
        """
        key = _norm_variant(variant)
        if key not in self.rounds:
            return False
        if self._reload_timers.get(key, 0.0) > 0.0:
            return False
        if amount is None:
            cap = _DEFAULT_MAG.get(key, 8)
            amount = max(0, cap - self.rounds.get(key, 0))
        amount = max(0, int(amount))
        if amount <= 0:
            return False
        self._reload_timers[key] = self.reload_time_s
        self._reload_amounts[key] = amount
        return True

    def tick_reload(self, dt: float) -> List[str]:
        """Advance reload timers. Returns list of variants that finished."""
        done: List[str] = []
        if dt <= 0:
            return done
        for key in list(self._reload_timers.keys()):
            t = self._reload_timers.get(key, 0.0)
            if t <= 0:
                continue
            t -= dt
            if t <= 0:
                add = self._reload_amounts.pop(key, 0)
                self.rounds[key] = self.rounds.get(key, 0) + add
                self._reload_timers[key] = 0.0
                done.append(key)
            else:
                self._reload_timers[key] = t
        return done

    def status_dict(self) -> Dict[str, Any]:
        reloading = {
            k: max(0.0, v)
            for k, v in self._reload_timers.items()
            if v > 0.0
        }
        return {
            "hawk": self.rounds.get("hawk", 0),
            "hawk_pip3": self.rounds.get("hawk_pip3", 0),
            "erint": self.rounds.get("erint", 0),
            "total": sum(self.rounds.values()),
            "reloading": reloading,
            "reload_time_s": self.reload_time_s,
        }


# ──────────────────────────────────────────────────────────────
#  Mission brief
# ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MissionBrief:
    name: str
    title: str
    text: str
    win: Tuple[str, ...]
    lose: Tuple[str, ...]

    def as_text(self) -> str:
        win_s = " / ".join(self.win)
        lose_s = " / ".join(self.lose)
        return (
            f"{self.title}\n"
            f"{self.text}\n"
            f"WIN: {win_s}\n"
            f"LOSE: {lose_s}"
        )


_MISSIONS: Dict[str, MissionBrief] = {
    "sead": MissionBrief(
        name="sead",
        title="SEAD ATTACK",
        text=(
            "Wild Weasels inbound. ARM-capable strikers at low altitude with "
            "fighter escort. Protect the search radar and break up the package "
            "before they reach launch parameters."
        ),
        win=(
            "Survive 10 min",
            "Kill 50% of package",
            "Don't lose radar twice",
        ),
        lose=(
            "Radar hit 3+ times",
            "Battery magazine empty with hostiles inside 30 NM",
        ),
    ),
    "wild-weasel": MissionBrief(
        name="wild-weasel",
        title="WILD WEASEL",
        text=(
            "Split-sector SEAD flight (F-4 / A-6). Expect ARMs from multiple "
            "bearings and low-level ingress. Emission control may save the battery."
        ),
        win=(
            "Survive 12 min",
            "Kill or drive off all ARM carriers",
            "Don't lose radar twice",
        ),
        lose=(
            "Radar offline more than 90 s cumulative under fire",
            "Breach of 15 NM by ARM-capable aircraft",
        ),
    ),
    "stealth-raid": MissionBrief(
        name="stealth-raid",
        title="STEALTH RAID",
        text=(
            "Low-observable infiltrators threading weather. Expect weak paints, "
            "short track windows, and little time to fire."
        ),
        win=(
            "Detect and engage at least one stealth contact",
            "Survive 15 min",
            "No radar loss",
        ),
        lose=(
            "Any stealth aircraft reaches 15 NM unengaged",
            "All rounds expended with contacts remaining",
        ),
    ),
    "package": MissionBrief(
        name="package",
        title="STRIKE PACKAGE",
        text=(
            "Full Cold-War package: bombers, EW, escort, and SEAD cover. "
            "Prioritize Weasels, then bombers. Manage magazine carefully."
        ),
        win=(
            "Survive 15 min",
            "Kill 50% of package",
            "Don't lose radar twice",
        ),
        lose=(
            "Radar destroyed three times",
            "Bomber breach inside 15 NM",
        ),
    ),
    "soviet-raid": MissionBrief(
        name="soviet-raid",
        title="SOVIET RAID",
        text=(
            "Large mixed strike package on a common axis. Mass and altitude "
            "pressure the FCR; conserve long-range shots."
        ),
        win=(
            "Survive 12 min",
            "Kill 50% of package",
            "Keep radar online for 70% of engagement",
        ),
        lose=(
            "More than two radar hits",
            "Mass breach (3+ hostiles inside 15 NM)",
        ),
    ),
    "sandbox": MissionBrief(
        name="sandbox",
        title="SANDBOX",
        text=(
            "Free-play battery drill. No hard win screen — manage threats, "
            "ammo, and emissions. Reinforcements may appear if the sky goes quiet."
        ),
        win=(
            "Stay in the fight",
            "Practice lock/fire/repair loops",
        ),
        lose=(
            "Soft fail only: magazine empty and radar offline with hostiles close",
        ),
    ),
    "demo": MissionBrief(
        name="demo",
        title="DEMO PATROL",
        text=(
            "Startup air picture: mixed bomber/fighter/stealth contacts for "
            "systems checkout. Soft conditions only."
        ),
        win=("Establish FCR track and fire a clean engagement",),
        lose=("Radar hit before first successful intercept",),
    ),
    "mass-raid": MissionBrief(
        name="mass-raid",
        title="MASS RAID",
        text=(
            "Wall of steel: 30+ mixed bombers, escorts, and SEAD. "
            "Expect saturation, magazine pressure, and multiple axes. "
            "Prioritize ARM carriers, then bombers."
        ),
        win=(
            "Survive 15 min",
            "Kill 40% of package",
            "Don't lose radar three times",
        ),
        lose=(
            "Magazine empty with 5+ hostiles inside 40 NM",
            "Mass breach (5+ inside 15 NM)",
        ),
    ),
    "night-bomber": MissionBrief(
        name="night-bomber",
        title="NIGHT BOMBER STREAM",
        text=(
            "Bomber stream (Tu-95 / Tu-22) on a long axis. High RCS but "
            "heavy numbers. Steady FCR work and salvo discipline."
        ),
        win=(
            "Kill 50% of stream",
            "Survive 12 min",
            "No radar loss",
        ),
        lose=(
            "Bomber breach inside 15 NM",
            "All long-range rounds expended with stream remaining",
        ),
    ),
    "mixed-threat": MissionBrief(
        name="mixed-threat",
        title="MIXED THREAT",
        text=(
            "Simultaneous high bombers, low SEAD, and fighters. "
            "Switch priorities fast; use terrain and emission control."
        ),
        win=(
            "Survive 12 min",
            "Kill all ARM carriers or force them off",
            "Don't lose radar twice",
        ),
        lose=(
            "SEAD breach + radar hit",
            "Bomber and SEAD both inside 20 NM",
        ),
    ),
}


def mission_brief(scenario_name: str) -> str:
    """Return human-readable brief text for a scenario name."""
    key = (scenario_name or "sandbox").strip().lower().replace("_", "-")
    # accept aliases
    aliases = {
        "soviet": "soviet-raid",
        "soviet_raid": "soviet-raid",
        "stealth": "stealth-raid",
        "stealth_raid": "stealth-raid",
        "wild_weasel": "wild-weasel",
        "weasel": "wild-weasel",
        "strike": "package",
        "strike-package": "package",
    }
    key = aliases.get(key, key)
    brief = _MISSIONS.get(key) or _MISSIONS["sandbox"]
    return brief.as_text()


def get_mission_brief(scenario_name: str) -> MissionBrief:
    """Structured brief (title / text / win / lose)."""
    text = mission_brief(scenario_name)
    key = (scenario_name or "sandbox").strip().lower().replace("_", "-")
    aliases = {
        "soviet": "soviet-raid",
        "stealth": "stealth-raid",
        "wild_weasel": "wild-weasel",
        "weasel": "wild-weasel",
        "strike": "package",
        "strike-package": "package",
    }
    key = aliases.get(key, key)
    return _MISSIONS.get(key) or _MISSIONS["sandbox"]


# ──────────────────────────────────────────────────────────────
#  Threat director
# ──────────────────────────────────────────────────────────────
def _ground_range_nm(t: Any) -> float:
    x = getattr(t, "x_m", 0.0)
    y = getattr(t, "y_m", 0.0)
    return math.sqrt(x * x + y * y) / NM_M


def _is_hostile(t: Any) -> bool:
    if getattr(t, "is_friendly", False):
        return False
    # wrecked / grounded not treated as air picture contacts
    if not getattr(t, "is_airborne", True):
        return False
    return True


def _is_arm_capable(t: Any) -> bool:
    return bool(getattr(t, "arm_capable", False))


class ThreatDirector:
    """
    Tracks sandbox pressure without arcade scoring.

    Call each sim sub-step:
        events = director.update(dt, targets, damage_state)
    Consume events (messages + optional spawn_request dicts).
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        empty_sky_s: float = EMPTY_SKY_REINFORCE_S,
        reinforce_cooldown_s: float = REINFORCE_COOLDOWN_S,
        auto_reinforce: bool = True,
    ):
        self._rng = random.Random(seed)
        self.empty_sky_s = float(empty_sky_s)
        self.reinforce_cooldown_s = float(reinforce_cooldown_s)
        self.auto_reinforce = bool(auto_reinforce)

        self.threat_level: int = 0
        self.time_since_contact_s: float = 0.0
        self.time_sky_empty_s: float = 0.0
        self.time_radar_down_s: float = 0.0
        self.breach_count: int = 0
        self._breached_ids: set = set()
        self._warned_ids: set = set()
        self._reinforce_cd_s: float = 0.0
        self.closest_hostile_nm: float = float("inf")
        self.arm_inbound_count: int = 0
        self.close_contacts: int = 0
        self.pressure_band_count: int = 0
        self.hostile_count: int = 0

    def update(
        self,
        dt: float,
        targets: Sequence[Any],
        damage_state: Any,
    ) -> List[Dict[str, Any]]:
        """
        Advance threat bookkeeping.

        targets: iterable of Target-like objects (x_m, y_m, arm_capable, ...)
        damage_state: RadarDamageSystem-like (state / emitting / to_dict)

        Returns list of event dicts, each with at least:
          {"type": str, "message": str, ...}
        Reinforcement events also include:
          {"type": "REINFORCEMENTS", "spawn_request": {...}}
        """
        dt = max(0.0, float(dt))
        events: List[Dict[str, Any]] = []

        hostiles = [t for t in targets if _is_hostile(t)]
        self.hostile_count = len(hostiles)

        closest = float("inf")
        arm_n = 0
        close_n = 0
        pressure_n = 0
        for t in hostiles:
            rng = _ground_range_nm(t)
            if rng < closest:
                closest = rng
            if _is_arm_capable(t):
                arm_n += 1
            if rng <= CLOSE_CONTACT_NM:
                close_n += 1
            if rng <= PRESSURE_BAND_NM:
                pressure_n += 1

            tid = getattr(t, "id", None)
            ac = getattr(t, "aircraft_type", "?").upper()

            # WARNING: first time a given target enters 25 NM
            if (
                rng <= WARNING_RANGE_NM
                and tid is not None
                and tid not in self._warned_ids
            ):
                self._warned_ids.add(tid)
                events.append(
                    {
                        "type": "WARNING",
                        "message": (
                            f"WARNING — TGT {tid} ({ac}) inside "
                            f"{WARNING_RANGE_NM:.0f} NM"
                        ),
                        "target_id": tid,
                        "range_nm": rng,
                    }
                )

            # Breach: first time a given target enters 15 NM
            if (
                rng <= BREACH_RANGE_NM
                and tid is not None
                and tid not in self._breached_ids
            ):
                self._breached_ids.add(tid)
                self.breach_count += 1
                events.append(
                    {
                        "type": "BREACH",
                        "message": (
                            f"!!! BREACH !!! TGT {tid} ({ac}) INSIDE "
                            f"{BREACH_RANGE_NM:.0f} NM — DEFEND"
                        ),
                        "target_id": tid,
                        "range_nm": rng,
                    }
                )

        self.closest_hostile_nm = closest
        self.arm_inbound_count = arm_n
        self.close_contacts = close_n
        self.pressure_band_count = pressure_n

        if hostiles:
            self.time_since_contact_s = 0.0
            self.time_sky_empty_s = 0.0
        else:
            self.time_since_contact_s += dt
            self.time_sky_empty_s += dt

        emitting = True
        if damage_state is not None:
            if hasattr(damage_state, "emitting"):
                emitting = bool(damage_state.emitting)
            elif isinstance(damage_state, dict):
                emitting = damage_state.get("state", "OPERATIONAL") == "OPERATIONAL"
            else:
                st = getattr(damage_state, "state", "OPERATIONAL")
                emitting = st == "OPERATIONAL"

        if not emitting:
            prev = self.time_radar_down_s
            self.time_radar_down_s += dt
            # Soft pressure cue when downtime crosses 20s while hostiles present
            if prev < 20.0 <= self.time_radar_down_s and hostiles:
                events.append(
                    {
                        "type": "RADAR_PRESSURE",
                        "message": (
                            "RADAR DOWNTIME PRESSURE — hostiles free to close "
                            f"while offline ({self.time_radar_down_s:.0f}s)"
                        ),
                    }
                )
        else:
            self.time_radar_down_s = 0.0

        if self._reinforce_cd_s > 0:
            self._reinforce_cd_s = max(0.0, self._reinforce_cd_s - dt)

        if (
            self.auto_reinforce
            and not hostiles
            and self.time_sky_empty_s >= self.empty_sky_s
            and self._reinforce_cd_s <= 0.0
        ):
            spawn_req = self._build_spawn_request()
            events.append(
                {
                    "type": "REINFORCEMENTS",
                    "message": "REINFORCEMENTS INBOUND",
                    "spawn_request": spawn_req,
                }
            )
            self.time_sky_empty_s = 0.0
            self._reinforce_cd_s = self.reinforce_cooldown_s

        self.threat_level = self._compute_threat_level(
            closest, arm_n, close_n, pressure_n, not emitting
        )
        return events

    def _compute_threat_level(
        self,
        closest_nm: float,
        arm_n: int,
        close_n: int,
        pressure_n: int,
        radar_down: bool,
    ) -> int:
        """Map situation → 0–5 (calm → critical). Aggressive with closest range."""
        if self.hostile_count == 0:
            level = 0
        else:
            # Range-driven base ramp (tight steps so pressure builds early)
            level = 1
            if closest_nm <= 100.0:
                level = 2
            if closest_nm <= 80.0 or close_n >= 1:
                level = max(level, 2)
            if closest_nm <= PRESSURE_BAND_NM:
                level = max(level, 3)
            if closest_nm <= 40.0 or close_n >= 2 or arm_n >= 1:
                level = max(level, 3)
            if closest_nm <= WARNING_RANGE_NM or arm_n >= 2 or close_n >= 3:
                level = max(level, 4)
            if closest_nm <= BREACH_RANGE_NM or arm_n >= 3 or close_n >= 5:
                level = 5
            # Mass in the 60 NM band raises stakes even if closest is farther
            if pressure_n >= 3:
                level = max(level, 3)
            if pressure_n >= 6:
                level = max(level, 4)
            if pressure_n >= 10:
                level = 5
        if radar_down and self.hostile_count > 0:
            level = min(5, level + 1)
        if self.breach_count > 0 and self.hostile_count > 0:
            level = min(5, max(level, 4))
        return int(level)

    def _build_spawn_request(self) -> Dict[str, Any]:
        """
        Deterministic-ish spawn request for the simulation/spawner.

        type_counts: aircraft_type -> count
        range_band_nm: (min, max) spawn range from origin
        """
        roll = self._rng.random()
        if roll < 0.35:
            counts = {"mig21": 2, "su15": 1}
            band = (80.0, 140.0)
            label = "fighter sweep"
        elif roll < 0.60:
            counts = {"f4": 2, "a6": 1}
            band = (100.0, 170.0)
            label = "SEAD element"
        elif roll < 0.80:
            counts = {"tu95": 2, "mig21": 2}
            band = (160.0, 220.0)
            label = "bomber pair + escort"
        else:
            counts = {"f4": 1, "mig21": 2, "su15": 1}
            band = (90.0, 160.0)
            label = "mixed raid"

        entry_brg = self._rng.uniform(0.0, 360.0)
        return {
            "label": label,
            "type_counts": counts,
            "range_band_nm": band,
            "entry_bearing_deg": entry_brg,
            "heading_to_origin": True,
        }

    def status_dict(self) -> Dict[str, Any]:
        closest = self.closest_hostile_nm
        return {
            "threat_level": self.threat_level,
            "hostile_count": self.hostile_count,
            "closest_hostile_nm": None if closest == float("inf") else closest,
            "arm_inbound": self.arm_inbound_count,
            "close_contacts": self.close_contacts,
            "pressure_band_count": self.pressure_band_count,
            "breach_count": self.breach_count,
            "time_since_contact_s": self.time_since_contact_s,
            "time_sky_empty_s": self.time_sky_empty_s,
            "time_radar_down_s": self.time_radar_down_s,
            "reinforce_cooldown_s": self._reinforce_cd_s,
        }
