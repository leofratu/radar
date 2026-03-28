"""
Target spawner and scenario generator.
Includes SEAD, stealth-raid, package, wild-weasel scenarios.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import random
import numpy as np

from targets.aircraft import Target
from physics.rcs import ALL_AIRCRAFT, STEALTH_AIRCRAFT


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
    def __init__(self, target_manager: TargetManager):
        self.tm = target_manager

    # ── Existing ──────────────────────────────────────────────
    def soviet_strike_package(self, size: int = 8) -> List[Target]:
        targets = []
        entry_brg = random.uniform(0, 360)
        hdg = (entry_brg + 180) % 360
        types = ["tu95", "tu22", "mig21", "su15", "mig25"]
        for i in range(size):
            ac = random.choice(types)
            rng = random.uniform(160, 220)
            alt = random.uniform(28000, 42000)
            t = self.tm.spawn_at_position(
                ac, rng, entry_brg, alt, hdg, random.uniform(420, 540)
            )
            targets.append(t)
        return targets

    def bomber_stream(
        self,
        aircraft_type: str = "tu95",
        num_bombers: int = 4,
        entry_bearing: float = None,
        altitude_ft: float = 40000,
    ) -> List[Target]:
        if entry_bearing is None:
            entry_bearing = random.uniform(0, 360)
        hdg = (entry_bearing + 180) % 360
        targets = []
        for i in range(num_bombers):
            t = self.tm.spawn_at_position(
                aircraft_type,
                200 + i * 20,
                entry_bearing,
                altitude_ft - i * 500,
                hdg,
                450 + i * 10,
            )
            targets.append(t)
        return targets

    def stealth_infiltration(self) -> Target:
        brg = random.uniform(0, 360)
        return self.tm.spawn_at_position(
            "f117",
            random.uniform(80, 150),
            brg,
            random.uniform(20000, 35000),
            (brg + 180) % 360,
            random.uniform(400, 500),
        )

    # ── NEW Scenarios ─────────────────────────────────────────
    def sead_attack(self) -> List[Target]:
        """
        4× F-4 Phantoms (ARM-capable) approach low and fast from one bearing,
        escorted by 2× MiG-21 fighters at medium altitude.
        """
        targets = []
        entry_brg = random.uniform(0, 360)
        hdg = (entry_brg + 180) % 360

        # SEAD aircraft (F-4 with ARMs, low-medium altitude)
        for i in range(4):
            offset = random.uniform(-15, 15)
            t = self.tm.spawn_at_position(
                "f4",
                rng_nm := random.uniform(140, 200),
                (entry_brg + offset) % 360,
                random.uniform(5000, 15000),  # low altitude
                hdg,
                random.uniform(480, 550),
            )
            targets.append(t)

        # Escort fighters
        for i in range(2):
            offset = random.uniform(-20, 20)
            t = self.tm.spawn_at_position(
                "mig21",
                random.uniform(150, 190),
                (entry_brg + offset) % 360,
                random.uniform(25000, 35000),
                hdg,
                480,
            )
            targets.append(t)

        return targets

    def stealth_raid(self) -> List[Target]:
        """
        3× F-117s coming through a storm system, staggered entry bearings.
        """
        targets = []
        base_brg = random.uniform(0, 360)
        for i in range(3):
            brg = (base_brg + i * 15) % 360
            hdg = (brg + 180) % 360
            t = self.tm.spawn_at_position(
                "f117",
                random.uniform(90, 160),
                brg,
                random.uniform(20000, 32000),
                hdg,
                random.uniform(400, 480),
            )
            targets.append(t)
        return targets

    def strike_package(self) -> List[Target]:
        """
        Full Cold-War package: 4× Tu-95 bombers, 2× Su-15 escort,
        1× EW Tu-22 jammer aircraft, 2× F-4 SEAD cover.
        """
        targets = []
        entry_brg = random.uniform(0, 360)
        hdg = (entry_brg + 180) % 360

        # Bombers
        for i in range(4):
            t = self.tm.spawn_at_position(
                "tu95", 200 + i * 15, entry_brg, random.uniform(35000, 42000), hdg, 420
            )
            targets.append(t)

        # EW aircraft (Tu-22 with jammer)
        t = self.tm.spawn_at_position("tu22", 185, entry_brg, 38000, hdg, 450)
        targets.append(t)

        # Escort
        for ac in ["su15", "su15"]:
            t = self.tm.spawn_at_position(
                ac,
                random.uniform(170, 195),
                (entry_brg + random.uniform(-25, 25)) % 360,
                random.uniform(28000, 38000),
                hdg,
                500,
            )
            targets.append(t)

        # SEAD cover
        for _ in range(2):
            t = self.tm.spawn_at_position(
                "f4",
                random.uniform(140, 170),
                (entry_brg + random.uniform(-30, 30)) % 360,
                random.uniform(8000, 18000),
                hdg,
                520,
            )
            targets.append(t)

        return targets

    def wild_weasel(self) -> List[Target]:
        """
        Dedicated SEAD flight: 2× F-4 + 2× A-6, all ARM-capable,
        approaching fast and low from different sectors.
        """
        targets = []
        sectors = [random.uniform(0, 360)]
        sectors.append((sectors[0] + 140) % 360)  # Split approach

        for brg in sectors:
            hdg = (brg + 180) % 360
            for ac in ["f4", "a6"]:
                t = self.tm.spawn_at_position(
                    ac,
                    random.uniform(100, 160),
                    brg,
                    random.uniform(3000, 12000),  # very low
                    hdg,
                    random.uniform(460, 540),
                )
                targets.append(t)
        return targets
