"""
Target aircraft with:
  - 6-DoF kinematics
  - Radar Warning Receiver (RWR) that detects missile launches
  - AI evasion: Doppler-notch maneuver, split-S, chaff deployment
  - EW equipment: noise jammer, chaff dispenser
"""

from typing import Tuple, Optional
import math
import random


# Aircraft EW capability profiles
EW_PROFILES = {
    # type          : (has_jammer, has_chaff, arm_capable, jammer_power_w)
    "tu95": (True, False, False, 8000.0),
    "tu22": (True, False, False, 5000.0),
    "b52": (True, False, False, 10000.0),
    "mig21": (False, True, False, 0.0),
    "mig25": (False, False, False, 0.0),
    "su7": (False, True, False, 0.0),
    "su15": (False, True, False, 0.0),
    "f4": (False, True, True, 0.0),  # ARM carrier
    "f111": (True, True, False, 3000.0),
    "f117": (False, False, False, 0.0),  # stealth - no EW needed
    "a6": (False, True, True, 0.0),  # ARM carrier (Wild Weasel)
    "e3": (True, False, False, 15000.0),
}

# Max sustained turn rate (deg/s) by airframe class — bank / g limited, not instant.
# Rough order: fighters ~12–18 °/s, strike ~8–12, bombers/AWACS ~3–6.
_MAX_TURN_RATE_DEG_S = {
    "mig21": 16.0,
    "mig25": 10.0,
    "su7": 12.0,
    "su15": 12.0,
    "f4": 12.0,
    "f104": 14.0,
    "f111": 8.0,
    "a6": 9.0,
    "f117": 8.0,
    "haveblue": 8.0,
    "tu95": 3.5,
    "tu22": 5.0,
    "b52": 3.0,
    "e3": 3.5,
    "p3": 4.0,
    "kc135": 3.5,
    "c130": 5.0,
    "c141": 4.0,
    "an12": 5.0,
    "s3": 7.0,
    "mi24": 20.0,
    "uh1": 25.0,
}
_DEFAULT_MAX_TURN_RATE_DEG_S = 10.0


class Target:
    """
    Target aircraft with kinematics, EW, RWR, and evasion AI.
    """

    def __init__(
        self,
        id: int,
        aircraft_type: str,
        position: Tuple[float, float, float],
        velocity: Tuple[float, float, float],
        heading_deg: float = 0.0,
    ):
        self.id = id
        self.aircraft_type = aircraft_type.lower()
        self.x_m, self.y_m, self.z_m = position
        self.vx_ms, self.vy_ms, self.vz_ms = velocity
        self.heading_deg = heading_deg
        self.speed_ms = math.sqrt(self.vx_ms**2 + self.vy_ms**2 + self.vz_ms**2)

        self.is_airborne = True
        self.iff_mode_3_code: Optional[str] = None
        self.is_friendly = False
        self.callsign = f"TGT-{id:03d}"
        self.detected = False

        # ── EW Equipment ──────────────────────────────────────
        profile = EW_PROFILES.get(self.aircraft_type, (False, False, False, 0.0))
        self.has_jammer: bool = profile[0]
        self.has_chaff: bool = profile[1]
        self.arm_capable: bool = profile[2]
        self.jammer_power_w: float = profile[3]
        self.jammer_active: bool = False
        self.chaff_count: int = 20 if self.has_chaff else 0

        # ── RWR / Evasion state ───────────────────────────────
        self.missile_warning: bool = False
        self.evading: bool = False
        self.evasion_timer_s: float = 0.0
        self.chaff_deploy_timer_s: float = 0.0
        self.evasion_heading_deg: float = heading_deg
        self.desired_heading_deg: float = heading_deg
        self.arm_launch_cooldown_s: float = 0.0
        self.max_turn_rate_deg_s: float = _MAX_TURN_RATE_DEG_S.get(
            self.aircraft_type, _DEFAULT_MAX_TURN_RATE_DEG_S
        )

    # ─────────────────────────────────────────────────────────
    def update(self, dt: float):
        # Update evasion maneuver (heading is rate-limited, not snap-turned)
        if self.evading:
            self.evasion_timer_s -= dt
            if self.evasion_timer_s <= 0:
                self.evading = False
                self.missile_warning = False
                # Hold current heading after break (no instant snap-back)
                self.desired_heading_deg = self.heading_deg
            else:
                self.desired_heading_deg = self.evasion_heading_deg

        # Bank-limited turn toward desired heading (deg/s)
        if dt > 0.0:
            err = (self.desired_heading_deg - self.heading_deg + 180.0) % 360.0 - 180.0
            max_step = self.max_turn_rate_deg_s * dt
            if abs(err) <= max_step:
                new_hdg = self.desired_heading_deg
            else:
                new_hdg = (self.heading_deg + math.copysign(max_step, err)) % 360.0
            if abs(err) > 1e-6 or abs(new_hdg - self.heading_deg) > 1e-9:
                self.set_velocity_polar(self.speed_ms, new_hdg, self.vz_ms)

        # Jammer: auto-activate near radar (60 NM) or under missile warning
        if self.has_jammer and not self.jammer_active:
            if self.missile_warning:
                self.jammer_active = True
            else:
                ground_rng_m = math.sqrt(self.x_m**2 + self.y_m**2)
                if ground_rng_m <= 60.0 * 1852.0:
                    self.jammer_active = True

        # Chaff dispense timer
        if self.chaff_deploy_timer_s > 0:
            self.chaff_deploy_timer_s -= dt

        # ARM cooldown
        if self.arm_launch_cooldown_s > 0:
            self.arm_launch_cooldown_s -= dt

        # Kinematic integration
        self.x_m += self.vx_ms * dt
        self.y_m += self.vy_ms * dt
        self.z_m += self.vz_ms * dt

        if not self.is_airborne:
            self.z_m = 0.0

        gs = math.sqrt(self.vx_ms**2 + self.vy_ms**2)
        if gs > 0.1:
            self.heading_deg = math.degrees(math.atan2(self.vx_ms, self.vy_ms)) % 360.0

    # ─────────────────────────────────────────────────────────
    def trigger_missile_warning(self, radar_bearing_deg: float):
        """Called when a SAM launch is detected."""
        if self.missile_warning:
            return  # already evading
        self.missile_warning = True
        self.evading = True
        self.evasion_timer_s = random.uniform(25.0, 45.0)

        # Choose evasion maneuver
        roll = random.random()
        if roll < 0.45:
            # Doppler notch: turn 90 deg to radar bearing to kill radial velocity
            self.evasion_heading_deg = (radar_bearing_deg + 90.0) % 360.0
        elif roll < 0.80:
            # Hard break turn away from threat
            self.evasion_heading_deg = (
                radar_bearing_deg + 180.0 + random.uniform(-30, 30)
            ) % 360.0
        else:
            # Beam (perpendicular, opposite side)
            self.evasion_heading_deg = (radar_bearing_deg - 90.0) % 360.0

    def should_deploy_chaff(self) -> bool:
        """Returns True when target should drop chaff (and resets timer)."""
        if not self.has_chaff or self.chaff_count <= 0:
            return False
        if not self.missile_warning:
            return False
        if self.chaff_deploy_timer_s > 0:
            return False
        self.chaff_deploy_timer_s = 3.0  # deploy every 3s while evading
        self.chaff_count -= 1
        return True

    def should_fire_arm(self, radar_emitting: bool) -> bool:
        """Returns True if this aircraft should fire an ARM at the radar."""
        if not self.arm_capable or not radar_emitting:
            return False
        if self.arm_launch_cooldown_s > 0:
            return False
        # Fire if within ~90 NM of radar and radar is hot
        rng = math.sqrt(self.x_m**2 + self.y_m**2)
        if rng < 90 * 1852.0:
            self.arm_launch_cooldown_s = 45.0  # more aggressive SEAD cadence
            return True
        return False

    # ─────────────────────────────────────────────────────────
    def get_position(self) -> Tuple[float, float, float]:
        return (self.x_m, self.y_m, self.z_m)

    def get_position_range_bearing(self, rx: float, ry: float) -> Tuple[float, float]:
        dx = self.x_m - rx
        dy = self.y_m - ry
        return math.sqrt(dx**2 + dy**2), math.degrees(math.atan2(dx, dy)) % 360.0

    def get_relative_position(self, rx: float, ry: float, rz: float) -> dict:
        dx = self.x_m - rx
        dy = self.y_m - ry
        dz = self.z_m - rz
        slant = max(1.0, math.sqrt(dx**2 + dy**2 + dz**2))
        brg = math.degrees(math.atan2(dx, dy)) % 360.0
        el = math.degrees(math.asin(dz / slant))
        return {
            "range_m": slant,
            "ground_range_m": math.sqrt(dx**2 + dy**2),
            "bearing_deg": brg,
            "elevation_deg": el,
            "altitude_m": self.z_m,
        }

    def get_radial_velocity(self, rx: float, ry: float) -> float:
        dx = self.x_m - rx
        dy = self.y_m - ry
        rng = max(1.0, math.sqrt(dx**2 + dy**2))
        return self.vx_ms * (dx / rng) + self.vy_ms * (dy / rng)

    def get_aspect_angle_deg(self, rx: float, ry: float) -> float:
        dx = self.x_m - rx
        dy = self.y_m - ry
        look = math.degrees(math.atan2(dx, dy)) % 360.0
        return (look - self.heading_deg + 180) % 360

    def set_velocity_polar(
        self, speed_ms: float, heading_deg: float, climb_rate_ms: float = 0.0
    ):
        hr = math.radians(heading_deg)
        self.vx_ms = speed_ms * math.sin(hr)
        self.vy_ms = speed_ms * math.cos(hr)
        self.vz_ms = climb_rate_ms
        self.speed_ms = math.sqrt(self.vx_ms**2 + self.vy_ms**2 + self.vz_ms**2)
        self.heading_deg = heading_deg % 360.0
        # Spawner / external set: adopt heading as desired unless actively turning
        if not self.evading:
            self.desired_heading_deg = self.heading_deg

    def is_stealth(self) -> bool:
        from physics.rcs import STEALTH_AIRCRAFT

        return self.aircraft_type in STEALTH_AIRCRAFT

    def get_rcs_m2(
        self,
        rx: float,
        ry: float,
        with_scintillation: bool = True,
        freq_hz: Optional[float] = None,
    ) -> float:
        from physics.rcs import get_rcs

        return get_rcs(
            self.aircraft_type,
            self.get_aspect_angle_deg(rx, ry),
            with_scintillation,
            freq_hz=freq_hz,
        )

    def __repr__(self) -> str:
        return (
            f"Target({self.id}, {self.aircraft_type}, "
            f"pos=({self.x_m:.0f},{self.y_m:.0f},{self.z_m:.0f}), "
            f"hdg={self.heading_deg:.0f}°)"
        )
