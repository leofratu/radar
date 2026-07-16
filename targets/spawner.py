"""
Target spawner and scenario generator.
Dense, close-in packages sized for a ~100 NM PPI.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import math
import random
from targets.aircraft import Target
from physics.rcs import ALL_AIRCRAFT


@dataclass
class SpawnConfig:
    aircraft_type: str
    position_range_nm: float
    position_bearing_deg: float
    altitude_ft: float
    heading_deg: float
    speed_ktas: float
    iff_mode_3: Optional[str] = None
    is_friendly: bool = False


class TargetManager:
    def __init__(self):
        self.targets: Dict[int, Target] = {}
        self.next_id = 1
        self.delete_beyond_range_nm = 500.0

    def spawn_target(self, config: SpawnConfig) -> Target:
        range_m = config.position_range_nm * 1852.0
        hr = math.radians(config.position_bearing_deg)
        x_m = range_m * math.sin(hr)
        y_m = range_m * math.cos(hr)
        z_m = config.altitude_ft * 0.3048
        speed_ms = config.speed_ktas * 0.514444

        t = Target(
            id=self.next_id,
            aircraft_type=config.aircraft_type,
            position=(x_m, y_m, z_m),
            velocity=(0, 0, 0),
            heading_deg=config.heading_deg,
        )
        t.set_velocity_polar(speed_ms, config.heading_deg)
        if config.iff_mode_3:
            t.iff_mode_3_code = config.iff_mode_3
            t.is_friendly = config.is_friendly
        t.callsign = f"TGT-{self.next_id:03d}"
        self.targets[self.next_id] = t
        self.next_id += 1
        return t

    def spawn_at_position(
        self,
        aircraft_type: str,
        range_nm: float,
        bearing_deg: float,
        altitude_ft: float,
        heading_deg: float,
        speed_ktas: float,
        iff_mode_3: str = None,
        is_friendly: bool = False,
    ) -> Target:
        return self.spawn_target(
            SpawnConfig(
                aircraft_type=aircraft_type,
                position_range_nm=range_nm,
                position_bearing_deg=bearing_deg,
                altitude_ft=altitude_ft,
                heading_deg=heading_deg,
                speed_ktas=speed_ktas,
                iff_mode_3=iff_mode_3,
                is_friendly=is_friendly,
            )
        )

    def spawn_formation(
        self,
        aircraft_type: str,
        num_aircraft: int,
        range_nm: float,
        bearing_deg: float,
        altitude_ft: float,
        heading_deg: float,
        speed_ktas: float,
        spacing_nm: float = 1.0,
    ) -> List[Target]:
        targets = []
        spread_r = math.radians(90 - heading_deg)
        lead_r = math.radians(bearing_deg)
        lead_m = range_nm * 1852.0
        for i in range(num_aircraft):
            offset_nm = (i - (num_aircraft - 1) / 2) * spacing_nm
            ox = offset_nm * math.cos(spread_r) * 1852.0
            oy = offset_nm * math.sin(spread_r) * 1852.0
            ax = lead_m * math.sin(lead_r) + ox
            ay = lead_m * math.cos(lead_r) + oy
            ar = math.sqrt(ax**2 + ay**2) / 1852.0
            ab = math.degrees(math.atan2(ax, ay)) % 360.0
            t = self.spawn_at_position(
                aircraft_type, ar, ab, altitude_ft, heading_deg, speed_ktas
            )
            targets.append(t)
        return targets

    def spawn_random_patrol(
        self,
        aircraft_type: str,
        min_range_nm: float = 50.0,
        max_range_nm: float = 150.0,
        is_friendly: bool = False,
    ) -> Target:
        rng = random.uniform(min_range_nm, max_range_nm)
        brg = random.uniform(0, 360)
        hdg = (brg + random.uniform(-90, 90)) % 360
        alt_map = {
            "mig25": (35000, 50000),
            "tu95": (30000, 45000),
            "f117": (20000, 35000),
            "b52": (35000, 50000),
        }
        alt_lo, alt_hi = alt_map.get(aircraft_type, (15000, 40000))
        alt = random.uniform(alt_lo, alt_hi)
        spd = random.uniform(350, 520)
        return self.spawn_at_position(
            aircraft_type, rng, brg, alt, hdg, spd, is_friendly=is_friendly
        )

    def update_all(self, dt: float):
        to_del = []
        for t in list(self.targets.values()):
            t.update(dt)
            rng_nm = math.sqrt(t.x_m**2 + t.y_m**2) / 1852.0
            if rng_nm > self.delete_beyond_range_nm:
                to_del.append(t.id)
        for tid in to_del:
            del self.targets[tid]

    def get_target(self, tid: int) -> Optional[Target]:
        return self.targets.get(tid)

    def get_all_targets(self) -> List[Target]:
        return list(self.targets.values())

    def remove_target(self, tid: int) -> bool:
        if tid in self.targets:
            del self.targets[tid]
            return True
        return False

    def clear_all(self):
        self.targets.clear()
        self.next_id = 1

    def count(self) -> int:
        return len(self.targets)

    def list_aircraft_types(self) -> List[str]:
        return list(ALL_AIRCRAFT.keys())


class ScenarioGenerator:
    """
    Scenario methods for the SAM battery terminal sim.

    Every dense scenario guarantees a first wave inside 45 NM (typically 3–6)
    so the 100 NM PPI has immediate action, plus a larger main body beyond.

    Expected counts (integration agent):
      soviet_strike_package(size=20)  → 18–24 (default size=20; clamp 18–24 if caller passes size)
      sead_attack()                   → 10–14 (several F-4 ≤45 NM)
      stealth_raid()                  → 7–10 (6–8 stealth + 1–2 decoy bombers)
      strike_package() / package()    → 16–22
      wild_weasel()                   → 8–12 (several F-4/A-6 ≤45 NM)
      mass_raid()                     → 30+
      night_bomber_stream()           → 12+
      mixed_threat()                  → 16–24
      immediate_pressure_wave(n=5)    → n hostiles at 20–40 NM (reinforcements helper)
      bomber_stream()                 → num_bombers (default 4, closer ranges)
      stealth_infiltration()          → 1
    """

    def __init__(self, target_manager: TargetManager):
        self.tm = target_manager

    @staticmethod
    def _inbound_hdg(bearing_deg: float, scatter_deg: float = 8.0) -> float:
        """Heading toward origin with small scatter."""
        return (bearing_deg + 180.0 + random.uniform(-scatter_deg, scatter_deg)) % 360.0

    def _spawn(
        self,
        aircraft_type: str,
        range_nm: float,
        bearing_deg: float,
        altitude_ft: float,
        speed_ktas: float,
        hdg: Optional[float] = None,
    ) -> Target:
        if hdg is None:
            hdg = self._inbound_hdg(bearing_deg)
        return self.tm.spawn_at_position(
            aircraft_type, range_nm, bearing_deg % 360.0, altitude_ft, hdg, speed_ktas
        )

    def immediate_pressure_wave(self, n: int = 5) -> List[Target]:
        """
        Reinforcement-style pressure: n hostiles at 20–40 NM inbound.
        Callable from scenarios or live play; does not clear existing tracks.
        """
        targets = []
        base_brg = random.uniform(0, 360)
        pool = ["mig21", "su7", "f4", "a6", "f104"]
        for i in range(max(1, int(n))):
            ac = pool[i % len(pool)]
            brg = (base_brg + random.uniform(-28, 28)) % 360
            rng = random.uniform(20.0, 40.0)
            if ac in ("f4", "a6"):
                alt = random.uniform(3000, 12000)
                spd = random.uniform(480, 560)
            else:
                alt = random.uniform(12000, 28000)
                spd = random.uniform(450, 530)
            targets.append(self._spawn(ac, rng, brg, alt, spd))
        return targets

    def _first_wave(
        self,
        types: List[str],
        n: int = 4,
        min_nm: float = 22.0,
        max_nm: float = 42.0,
        entry_brg: Optional[float] = None,
        alt_lo: float = 8000.0,
        alt_hi: float = 28000.0,
        spd_lo: float = 450.0,
        spd_hi: float = 540.0,
    ) -> List[Target]:
        """Guaranteed close-in wave so 100 NM PPI shows action immediately."""
        if entry_brg is None:
            entry_brg = random.uniform(0, 360)
        targets = []
        for i in range(max(0, int(n))):
            ac = types[i % len(types)]
            brg = (entry_brg + random.uniform(-22, 22)) % 360
            rng = random.uniform(min_nm, max_nm)
            targets.append(
                self._spawn(
                    ac,
                    rng,
                    brg,
                    random.uniform(alt_lo, alt_hi),
                    random.uniform(spd_lo, spd_hi),
                )
            )
        return targets

    # ── Legacy / simple helpers ───────────────────────────────────
    def bomber_stream(
        self,
        aircraft_type: str = "tu95",
        num_bombers: int = 4,
        entry_bearing: float = None,
        altitude_ft: float = 40000,
    ) -> List[Target]:
        if entry_bearing is None:
            entry_bearing = random.uniform(0, 360)
        hdg = self._inbound_hdg(entry_bearing, scatter_deg=3.0)
        targets = []
        for i in range(num_bombers):
            t = self._spawn(
                aircraft_type,
                50 + i * 8,  # 50–82 NM stream, visible on 100 NM PPI
                (entry_bearing + random.uniform(-3, 3)) % 360,
                altitude_ft - i * 400,
                430 + i * 8,
                hdg=hdg,
            )
            targets.append(t)
        return targets

    def stealth_infiltration(self) -> Target:
        brg = random.uniform(0, 360)
        return self._spawn(
            "f117",
            random.uniform(40, 90),
            brg,
            random.uniform(20000, 35000),
            random.uniform(400, 500),
        )

    # ── Dense package scenarios ───────────────────────────────────
    def soviet_strike_package(self, size: int = 20) -> List[Target]:
        """
        Bombers + fighters + escorts, staggered 45–95 NM in a ±30° corridor,
        plus a 4-ship first wave inside 45 NM. Default ~20; clamp 18–24.
        """
        n = max(18, min(24, int(size)))
        entry_brg = random.uniform(0, 360)
        targets = self._first_wave(
            ["mig21", "su7", "su15", "mig21"],
            n=4,
            min_nm=25.0,
            max_nm=42.0,
            entry_brg=entry_brg,
            alt_lo=18000,
            alt_hi=32000,
            spd_lo=450,
            spd_hi=530,
        )
        # Remaining body keeps large total; first wave already counted
        body = max(0, n - len(targets))
        n_bombers = max(4, body // 3)
        n_escorts = max(4, body // 4)
        n_fighters = max(0, body - n_bombers - n_escorts)

        def corridor_brg():
            return (entry_brg + random.uniform(-30, 30)) % 360

        for i in range(n_bombers):
            ac = "tu95" if i % 2 == 0 else "tu22"
            brg = corridor_brg()
            rng = 50 + (i / max(1, n_bombers - 1)) * 45 + random.uniform(-4, 4)
            targets.append(
                self._spawn(
                    ac,
                    max(48, min(95, rng)),
                    brg,
                    random.uniform(32000, 42000),
                    random.uniform(420, 480),
                )
            )

        for i in range(n_escorts):
            ac = "su15" if i % 2 == 0 else "mig25"
            brg = corridor_brg()
            rng = random.uniform(55, 90)
            targets.append(
                self._spawn(
                    ac,
                    rng,
                    brg,
                    random.uniform(28000, 40000),
                    random.uniform(480, 560),
                )
            )

        for i in range(n_fighters):
            ac = "mig21" if i % 3 else "su7"
            brg = corridor_brg()
            rng = random.uniform(48, 85)
            targets.append(
                self._spawn(
                    ac,
                    rng,
                    brg,
                    random.uniform(20000, 35000),
                    random.uniform(450, 520),
                )
            )

        return targets

    def sead_attack(self) -> List[Target]:
        """
        6–8 F-4 ARM shooters low + escorts/jammers. Total 10–14.
        First 3–4 F-4 start ≤45 NM (some ≤50 NM for near-term ARMs).
        """
        targets = []
        entry_brg = random.uniform(0, 360)
        n_f4 = random.randint(6, 8)
        n_escort = random.randint(2, 3)
        n_jammer = random.randint(1, 2)  # Tu-22 stand-in EW
        # pad to 10–14
        while n_f4 + n_escort + n_jammer < 10:
            n_f4 += 1
        while n_f4 + n_escort + n_jammer > 14:
            n_f4 = max(6, n_f4 - 1)

        n_close = min(n_f4, random.randint(3, 4))
        for i in range(n_f4):
            brg = (entry_brg + random.uniform(-20, 20)) % 360
            if i < n_close:
                rng = random.uniform(25.0, 45.0)  # near-term ARM threat
            else:
                rng = random.uniform(48.0, 75.0)
            targets.append(
                self._spawn(
                    "f4",
                    rng,
                    brg,
                    random.uniform(3000, 12000),  # low SEAD
                    random.uniform(480, 560),
                )
            )

        for _ in range(n_escort):
            brg = (entry_brg + random.uniform(-25, 25)) % 360
            targets.append(
                self._spawn(
                    "mig21",
                    random.uniform(45, 80),
                    brg,
                    random.uniform(18000, 30000),
                    random.uniform(460, 520),
                )
            )

        for _ in range(n_jammer):
            brg = (entry_brg + random.uniform(-15, 15)) % 360
            targets.append(
                self._spawn(
                    "tu22",
                    random.uniform(55, 80),
                    brg,
                    random.uniform(25000, 35000),
                    random.uniform(430, 480),
                )
            )

        return targets

    def stealth_raid(self) -> List[Target]:
        """
        6–8 F-117 / Have Blue + 1–2 decoy bombers. First wave ≤42 NM.
        (No b2 in ALL_AIRCRAFT — use f117/haveblue.)
        """
        targets = []
        base_brg = random.uniform(0, 360)
        n_stealth = random.randint(6, 8)
        n_decoy = random.randint(1, 2)
        n_close = min(n_stealth, 4)

        for i in range(n_stealth):
            ac = "f117" if i % 3 else "haveblue"
            brg = (base_brg + random.uniform(-25, 25) + i * 3) % 360
            rng = (
                random.uniform(28.0, 42.0)
                if i < n_close
                else random.uniform(50.0, 90.0)
            )
            targets.append(
                self._spawn(
                    ac,
                    rng,
                    brg,
                    random.uniform(18000, 32000),
                    random.uniform(400, 480),
                )
            )

        for i in range(n_decoy):
            ac = "b52" if i == 0 else "tu95"
            brg = (base_brg + random.uniform(-20, 20)) % 360
            targets.append(
                self._spawn(
                    ac,
                    random.uniform(55, 90),
                    brg,
                    random.uniform(35000, 42000),
                    random.uniform(420, 460),
                )
            )

        return targets

    def strike_package(self) -> List[Target]:
        """
        Full package: first-wave SEAD/fighters inside 45 NM + main body 50–95 NM.
        Total 16–22 aircraft.
        """
        entry_brg = random.uniform(0, 360)
        # Immediate SEAD / fighter pressure on PPI
        targets = self._first_wave(
            ["f4", "f4", "a6", "mig21", "f4"],
            n=random.randint(4, 5),
            min_nm=22.0,
            max_nm=42.0,
            entry_brg=entry_brg,
            alt_lo=3000,
            alt_hi=16000,
            spd_lo=480,
            spd_hi=560,
        )

        n_bombers = random.randint(5, 7)
        n_ew = random.randint(1, 2)
        n_escort = random.randint(4, 6)
        n_sead = random.randint(2, 4)
        # keep total ~16–22 including first wave
        total = len(targets) + n_bombers + n_ew + n_escort + n_sead
        if total < 16:
            n_escort += 16 - total
        elif total > 22:
            excess = total - 22
            cut = min(excess, n_sead - 2) if n_sead > 2 else 0
            n_sead -= cut
            excess -= cut
            if excess > 0 and n_escort > 3:
                n_escort = max(3, n_escort - excess)

        for i in range(n_bombers):
            ac = "tu95" if i % 2 == 0 else "b52"
            brg = (entry_brg + random.uniform(-18, 18)) % 360
            rng = 55 + i * 5 + random.uniform(-3, 3)
            targets.append(
                self._spawn(
                    ac,
                    max(50, min(95, rng)),
                    brg,
                    random.uniform(34000, 42000),
                    random.uniform(410, 450),
                )
            )

        for _ in range(n_ew):
            brg = (entry_brg + random.uniform(-12, 12)) % 360
            targets.append(
                self._spawn(
                    "tu22",
                    random.uniform(55, 85),
                    brg,
                    random.uniform(30000, 38000),
                    random.uniform(440, 490),
                )
            )

        for i in range(n_escort):
            ac = ["su15", "mig25", "mig21", "f4"][i % 4]
            brg = (entry_brg + random.uniform(-28, 28)) % 360
            targets.append(
                self._spawn(
                    ac,
                    random.uniform(50, 90),
                    brg,
                    random.uniform(22000, 38000),
                    random.uniform(470, 540),
                )
            )

        for _ in range(n_sead):
            brg = (entry_brg + random.uniform(-30, 30)) % 360
            targets.append(
                self._spawn(
                    "f4",
                    random.uniform(48, 75),
                    brg,
                    random.uniform(4000, 14000),
                    random.uniform(500, 560),
                )
            )

        return targets

    def package(self) -> List[Target]:
        """Alias for strike_package (CLI / scenario key 'package')."""
        return self.strike_package()

    def wild_weasel(self) -> List[Target]:
        """
        8–12 F-4 / A-6 from 2–3 sectors. Several start ≤45 NM (ARMs near-term).
        """
        targets = []
        n_sectors = random.randint(2, 3)
        n_total = random.randint(8, 12)
        base = random.uniform(0, 360)
        sectors = [
            (base + i * (360.0 / n_sectors) + random.uniform(-15, 15)) % 360
            for i in range(n_sectors)
        ]
        per = [n_total // n_sectors] * n_sectors
        for i in range(n_total % n_sectors):
            per[i] += 1

        # Guarantee ≥4 inside 45 NM (and ≤50 NM) for near-term ARM threat
        n_close = min(n_total, random.randint(4, 5))
        spawned = 0
        for brg0, count in zip(sectors, per):
            for j in range(count):
                ac = "f4" if j % 2 == 0 else "a6"
                brg = (brg0 + random.uniform(-12, 12)) % 360
                if spawned < n_close:
                    rng = random.uniform(22.0, 42.0)
                else:
                    rng = random.uniform(48.0, 70.0)
                targets.append(
                    self._spawn(
                        ac,
                        rng,
                        brg,
                        random.uniform(2000, 10000),
                        random.uniform(460, 540),
                    )
                )
                spawned += 1
        return targets

    def mass_raid(self) -> List[Target]:
        """
        Wall of steel: 30+ mixed aircraft. First wave 22–42 NM, main body to 100 NM.
        """
        base_brg = random.uniform(0, 360)
        corridors = [
            base_brg,
            (base_brg + 40) % 360,
            (base_brg - 40) % 360,
        ]
        # Guaranteed first wave across corridors
        targets = []
        first_types = ["f4", "mig21", "a6", "su7", "f104", "mig21"]
        n_first = random.randint(5, 6)
        for i in range(n_first):
            ac = first_types[i % len(first_types)]
            brg = (corridors[i % 3] + random.uniform(-15, 15)) % 360
            targets.append(
                self._spawn(
                    ac,
                    random.uniform(22.0, 42.0),
                    brg,
                    random.uniform(8000, 28000)
                    if ac not in ("f4", "a6")
                    else random.uniform(4000, 14000),
                    random.uniform(460, 540),
                )
            )

        n = random.randint(32, 40)
        body = max(0, n - len(targets))
        pool = [
            "tu95", "tu22", "b52", "mig21", "mig25", "su15", "su7",
            "f4", "f111", "a6", "f104",
        ]
        for i in range(body):
            ac = pool[i % len(pool)]
            brg = (corridors[i % 3] + random.uniform(-18, 18)) % 360
            if i < body - 3:
                rng = random.uniform(48, 95)
            else:
                rng = random.uniform(85, 100)
            if ac in ("tu95", "b52", "tu22"):
                alt = random.uniform(30000, 42000)
                spd = random.uniform(400, 470)
            elif ac in ("f4", "a6", "f111"):
                alt = random.uniform(8000, 22000)
                spd = random.uniform(460, 540)
            else:
                alt = random.uniform(18000, 36000)
                spd = random.uniform(450, 530)
            targets.append(self._spawn(ac, rng, brg, alt, spd))
        return targets

    def night_bomber_stream(self) -> List[Target]:
        """
        12+ Tu-95 / Tu-22 stream inbound; lead element starts inside 45 NM.
        """
        targets = []
        n = random.randint(12, 16)
        entry_brg = random.uniform(0, 360)
        hdg = self._inbound_hdg(entry_brg, scatter_deg=4.0)
        for i in range(n):
            ac = "tu95" if i % 3 else "tu22"
            # lead 3–4 aircraft 28–42 NM, rest stream out to ~95
            if i < 4:
                rng = 28 + i * 3.5 + random.uniform(-2, 2)
            else:
                t = (i - 4) / max(1, n - 5)
                rng = 48 + t * 47 + random.uniform(-3, 3)
            brg = (entry_brg + random.uniform(-8, 8)) % 360
            targets.append(
                self._spawn(
                    ac,
                    max(25, min(95, rng)),
                    brg,
                    random.uniform(32000, 40000) - i * 200,
                    420 + random.uniform(-10, 20),
                    hdg=(hdg + random.uniform(-3, 3)) % 360,
                )
            )
        return targets

    def mixed_threat(self) -> List[Target]:
        """
        Simultaneous: high bombers + low SEAD + medium fighters. ~16–24.
        First wave SEAD/fighters inside 45 NM for immediate action.
        """
        bomb_brg = random.uniform(0, 360)
        sead_brg = (bomb_brg + random.uniform(80, 140)) % 360
        ftr_brg = (bomb_brg + random.uniform(200, 280)) % 360

        # Immediate multi-axis pressure
        targets = self._first_wave(
            ["f4", "a6", "f4", "mig21"],
            n=4,
            min_nm=22.0,
            max_nm=40.0,
            entry_brg=sead_brg,
            alt_lo=2500,
            alt_hi=12000,
            spd_lo=480,
            spd_hi=550,
        )

        n_bombers = random.randint(5, 7)
        for i in range(n_bombers):
            ac = "tu95" if i % 2 == 0 else "b52"
            brg = (bomb_brg + random.uniform(-20, 20)) % 360
            targets.append(
                self._spawn(
                    ac,
                    random.uniform(55, 95),
                    brg,
                    random.uniform(34000, 42000),
                    random.uniform(410, 460),
                )
            )

        n_sead = random.randint(2, 4)
        for _ in range(n_sead):
            brg = (sead_brg + random.uniform(-20, 20)) % 360
            ac = "f4" if random.random() < 0.6 else "a6"
            targets.append(
                self._spawn(
                    ac,
                    random.uniform(48, 70),
                    brg,
                    random.uniform(2500, 11000),
                    random.uniform(480, 550),
                )
            )

        n_ftr = random.randint(5, 7)
        for i in range(n_ftr):
            ac = ["mig21", "su15", "mig25", "f104"][i % 4]
            brg = (ftr_brg + random.uniform(-25, 25)) % 360
            targets.append(
                self._spawn(
                    ac,
                    random.uniform(48, 85),
                    brg,
                    random.uniform(20000, 36000),
                    random.uniform(460, 540),
                )
            )

        return targets


# Integration agent — scenario method names and expected counts:
#   soviet_strike_package(size=20)  → 18–24; first wave 25–42 NM + body 48–95 NM corridor
#   sead_attack()                   → 10–14 (6–8 F-4 + escorts/jammers); ≥3 F-4 ≤45 NM
#   stealth_raid()                  → 7–10 (6–8 f117/haveblue + 1–2 decoys); lead ≤42 NM
#   strike_package() / package()    → 16–22; first-wave SEAD/fighters ≤42 NM + main body
#   wild_weasel()                   → 8–12 F-4/A-6, 2–3 sectors; ≥4 ≤45 NM (ARM threat)
#   mass_raid()                     → 32–40 mixed wall; first 5–6 at 22–42 NM, rest to 100
#   night_bomber_stream()           → 12–16 Tu-95/Tu-22; lead 4 inside ~42 NM
#   mixed_threat()                  → 16–24 high bombers + low SEAD + fighters; first wave ≤40
#   immediate_pressure_wave(n=5)    → callable helper: n hostiles 20–40 NM inbound
#   bomber_stream() / stealth_infiltration() retained
# Aircraft keys used (all in physics.rcs.ALL_AIRCRAFT):
#   tu95 tu22 b52 mig21 mig25 su15 su7 f4 a6 f111 f104 f117 haveblue
# Note: no "b2" key exists — stealth uses f117/haveblue.
# Headings: inbound ≈ (bearing + 180) % 360 with small scatter via _inbound_hdg.
# spawn_formation / spawn_at_position APIs unchanged on TargetManager.
