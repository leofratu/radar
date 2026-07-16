"""
Point-defense (Pantsir-class) for the SAM battery.

Engages inbound anti-radiation missiles inside a short-range envelope.
Not a full SHORAD sim — enough to defend the site so the battery is not
instantly dead the first time ARMs arrive.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple


class PantsirBattery:
    """
    Two-module Pantsir-style SHORAD covering the radar site.

    - Ready missiles shared pool
    - Engages closest inbound ARMs within max range
    - Pk falls with range and rises slightly when target is closing hard
    """

    def __init__(
        self,
        ready: int = 16,
        max_range_m: float = 18_000.0,
        min_range_m: float = 1_200.0,
        engage_interval_s: float = 1.5,
        base_pk: float = 0.62,
        max_simultaneous: int = 2,
        seed: Optional[int] = None,
    ):
        self.ready = int(ready)
        self.magazine_cap = int(ready)
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)
        self.engage_interval_s = float(engage_interval_s)
        self.base_pk = float(base_pk)
        self.max_simultaneous = int(max_simultaneous)
        self._cooldown_s = 0.0
        self._rng = random.Random(seed)
        self.kills = 0
        self.misses = 0
        self.shots = 0

    def status_dict(self) -> Dict:
        return {
            "ready": self.ready,
            "cap": self.magazine_cap,
            "kills": self.kills,
            "misses": self.misses,
            "shots": self.shots,
            "cooldown_s": max(0.0, self._cooldown_s),
            "max_range_nm": self.max_range_m / 1852.0,
        }

    def reload(self, n: Optional[int] = None) -> int:
        """Top up ready rounds. Returns amount added."""
        want = self.magazine_cap if n is None else int(n)
        add = max(0, min(want, self.magazine_cap - self.ready))
        self.ready += add
        return add

    def update(
        self,
        dt: float,
        arms: Dict[int, object],
    ) -> List[Tuple[int, str]]:
        """
        Attempt intercepts on inbound ARMs.

        arms: dict arm_id -> object with range_from_origin(), state, and ideally
        closing kinematics (vx/vy optional).

        Returns list of (arm_id, event) where event is INTERCEPT or MISS.
        Destroyed ARMs should be removed by the caller.
        """
        if self._cooldown_s > 0.0:
            self._cooldown_s = max(0.0, self._cooldown_s - dt)

        events: List[Tuple[int, str]] = []
        if self.ready <= 0 or self._cooldown_s > 0.0:
            return events

        # Candidates: live ARMs inside envelope, sorted closest-first
        candidates = []
        for aid, arm in arms.items():
            st = getattr(arm, "state", "")
            if st in ("DETONATED", "MISSED", "BLIND"):
                continue
            rng = float(arm.range_from_origin())
            if rng > self.max_range_m or rng < self.min_range_m:
                continue
            # Prefer closing threats (moving toward origin)
            vx = getattr(arm, "vx_ms", 0.0)
            vy = getattr(arm, "vy_ms", 0.0)
            # radial vel positive outbound; we want inbound (negative radial approx)
            # position · velocity / r
            x = getattr(arm, "x_m", 0.0)
            y = getattr(arm, "y_m", 0.0)
            if rng > 1.0:
                radial = (x * vx + y * vy) / rng
            else:
                radial = 0.0
            candidates.append((rng, radial, aid, arm))

        candidates.sort(key=lambda c: c[0])
        engaged = 0
        for rng, radial, aid, arm in candidates:
            if engaged >= self.max_simultaneous or self.ready <= 0:
                break
            # Only shoot threats that are roughly inbound (or already very close)
            if radial > 80.0 and rng > 6_000.0:
                continue

            self.ready -= 1
            self.shots += 1
            engaged += 1
            self._cooldown_s = self.engage_interval_s

            # Pk: base, better close-in, better if strongly inbound
            range_factor = max(0.25, 1.0 - (rng / self.max_range_m) * 0.55)
            close_bonus = 0.12 if radial < -100.0 else 0.0
            pk = min(0.92, self.base_pk * range_factor + close_bonus)

            if self._rng.random() < pk:
                self.kills += 1
                arm.state = "MISSED"  # neutralized before impact
                events.append((aid, "INTERCEPT"))
            else:
                self.misses += 1
                events.append((aid, "MISS"))

        return events
