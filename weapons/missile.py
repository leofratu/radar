"""
Complete missile module:
  - Missile           : 6-DoF kinematics + ARH seeker
  - AntiRadiationMissile : Homes on radar emissions
  - WeaponsManager    : Owns all in-flight missiles
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SPEED_OF_LIGHT = 299792458.0
BOLTZMANN_K = 1.380649e-23


# ──────────────────────────────────────────────────────────────
#  ARH Seeker
# ──────────────────────────────────────────────────────────────
class ARHSeeker:
    """
    Active Radar Homing seeker head (Ku-band, ~15 GHz).
    Calculates its own monostatic radar equation each update.
    """

    FREQ_HZ = 15.0e9
    PEAK_POWER_W = 10_000.0
    GAIN_DB = 35.0
    BANDWIDTH_HZ = 2.0e6
    NOISE_FIGURE_DB = 6.0
    LOSSES_DB = 4.0
    PITBULL_RANGE_M = 15_000.0
    LOCK_THRESHOLD_DB = 10.0

    def __init__(self):
        self.wavelength_m = SPEED_OF_LIGHT / self.FREQ_HZ
        self.gain_linear = 10 ** (self.GAIN_DB / 10.0)
        self.losses_linear = 10 ** (self.LOSSES_DB / 10.0)
        self.noise_figure_l = 10 ** (self.NOISE_FIGURE_DB / 10.0)
        self.noise_power_w = (
            BOLTZMANN_K * 290.0 * self.BANDWIDTH_HZ * self.noise_figure_l
        )
        self.active = False
        self.snr_db = -99.0

    def compute_snr(
        self, range_m: float, target_rcs_m2: float, extra_noise_w: float = 0.0
    ) -> float:
        if range_m < 1.0:
            range_m = 1.0
        num = (
            self.PEAK_POWER_W
            * self.gain_linear**2
            * self.wavelength_m**2
            * target_rcs_m2
        )
        den = (4 * math.pi) ** 3 * range_m**4 * self.losses_linear
        pr = num / den
        n = self.noise_power_w + extra_noise_w
        if n <= 0 or pr <= 0:
            self.snr_db = -99.0
            return -99.0
        self.snr_db = 10 * math.log10(pr / n)
        return self.snr_db

    def has_lock(self) -> bool:
        return self.active and self.snr_db >= self.LOCK_THRESHOLD_DB


# ──────────────────────────────────────────────────────────────
#  SAM
# ──────────────────────────────────────────────────────────────
class Missile:
    """
    Surface-to-Air Missile with 6-DoF kinematics + ARH terminal homing.
    Guidance states: SARH -> PITBULL -> COAST (or BLIND/DETONATED/MISSED)
    """

    # Two-stage solid-rocket motor
    # Stage 1 (boost, 0–3s):   200 kN — rapid off-rail acceleration, sets intercept heading
    # Stage 2 (sustain, 3–22s): 120 kN — maintains ~Mach 3-4 across the engagement
    MASS_KG = 600.0
    BOOST_THRUST_N = 200_000.0
    BOOST_TIME_S = 3.0
    THRUST_N = 120_000.0
    BURN_TIME_S = 22.0
    DRAG_COEFF = 0.30
    BODY_AREA_M2 = 0.10
    MAX_G = 35.0
    NAV_RATIO = 4.0
    FUZE_RANGE_M = 35.0
    PK_RADIUS_M = 100.0
    SEEKER_BLIND_GRACE = 20

    # How many consecutive update frames the seeker must fail before going BLIND.
    # At ~50ms/frame this is ~1 second of continuous SNR loss (not a single glitch).
    SEEKER_BLIND_GRACE = 20

    def __init__(self, mid: int, launcher_pos: Tuple[float, float, float]):
        self.id = mid
        self.x_m, self.y_m, self.z_m = launcher_pos
        self.vx_ms = 0.0
        self.vy_ms = 0.0
        self.vz_ms = 0.0
        self.flight_time_s = 0.0
        self.state = "SARH"
        self.target_id: Optional[int] = None
        self.seeker = ARHSeeker()
        self.dist_to_tgt_m = 999_999.0
        self.closing_vel_ms = 0.0
        self.seeker_snr_db = -99.0
        self._seeker_fail_frames: int = 0
        # Unit vector from launcher to target at launch — used during boost phase
        # so the high-thrust motor accelerates the missile in the right direction
        # before PN guidance takes over.  Set on first update() call.
        self._boost_dir: Optional[Tuple[float, float, float]] = None

    def speed(self) -> float:
        return math.sqrt(self.vx_ms**2 + self.vy_ms**2 + self.vz_ms**2)

    def get_position(self) -> Tuple[float, float, float]:
        return (self.x_m, self.y_m, self.z_m)

    def range_from_origin(self) -> float:
        return math.sqrt(self.x_m**2 + self.y_m**2)

    def bearing_from_origin(self) -> float:
        return math.degrees(math.atan2(self.x_m, self.y_m)) % 360.0

    def update(
        self,
        dt: float,
        target_pos: Tuple[float, float, float],
        target_vel: Tuple[float, float, float],
        target_rcs_m2: float,
        fcr_lock_active: bool,
        weather_att_db: float = 0.0,
        extra_jammer_noise_w: float = 0.0,
        chaff_rcs_m2: float = 0.0,
    ):
        if self.state in ("DETONATED", "MISSED", "BLIND"):
            return

        self.flight_time_s += dt
        tx, ty, tz = target_pos
        tvx, tvy, tvz = target_vel

        # Compute launch-LOS boost direction once, on first update
        if self._boost_dir is None:
            bdx, bdy, bdz = tx - self.x_m, ty - self.y_m, tz - self.z_m
            bd = max(1.0, math.sqrt(bdx**2 + bdy**2 + bdz**2))
            self._boost_dir = (bdx / bd, bdy / bd, bdz / bd)

        dx = tx - self.x_m
        dy = ty - self.y_m
        dz = tz - self.z_m
        dist = max(1.0, math.sqrt(dx**2 + dy**2 + dz**2))
        dvx = tvx - self.vx_ms
        dvy = tvy - self.vy_ms
        dvz = tvz - self.vz_ms
        closing_vel = -(dx * dvx + dy * dvy + dz * dvz) / dist
        self.dist_to_tgt_m = dist
        self.closing_vel_ms = closing_vel

        # ── State machine ─────────────────────────────────────
        if self.state == "SARH":
            if dist <= ARHSeeker.PITBULL_RANGE_M:
                self.state = "PITBULL"
                self.seeker.active = True
                self._seeker_fail_frames = 0
            elif not fcr_lock_active:
                # FCR illumination interrupted — coast for up to SEEKER_BLIND_GRACE
                # frames before declaring BLIND.  This prevents a single missed
                # radar update (e.g. target momentarily outside FCR beam during
                # slew) from aborting the engagement.
                self._seeker_fail_frames += 1
                if self._seeker_fail_frames > self.SEEKER_BLIND_GRACE:
                    self.state = "BLIND"
                    return
            else:
                self._seeker_fail_frames = 0

        if self.state == "PITBULL":
            eff_rcs = target_rcs_m2
            # Chaff confusion: if chaff RCS >> target, seeker may track chaff
            if chaff_rcs_m2 > eff_rcs * 5 and chaff_rcs_m2 > 0:
                eff_rcs = chaff_rcs_m2
            att_f = 10 ** (-weather_att_db / 10.0)
            snr = self.seeker.compute_snr(dist, eff_rcs * att_f, extra_jammer_noise_w)
            self.seeker_snr_db = snr
            if not self.seeker.has_lock():
                # Seeker SNR below threshold — allow SEEKER_BLIND_GRACE frames
                # of coasting (last known heading) before going BLIND.
                self._seeker_fail_frames += 1
                if self._seeker_fail_frames > self.SEEKER_BLIND_GRACE:
                    self.state = "BLIND"
                    return
                # Keep last guidance command — coast through momentary dropout
            else:
                self._seeker_fail_frames = 0

        # ── Missed check ──────────────────────────────────────────────────────
        # Declare MISSED only when:
        #   1. Missile has been flying > 3s (ignore launch-phase transients)
        #   2. Closing velocity is clearly negative (missile is diverging from tgt)
        #   3. Distance is well outside the lethal radius (not just a glancing pass)
        # Previous code used closing_vel < -200 from t=2s, which fired immediately
        # because the stationary missile had target velocity fully subtracted.
        if (
            self.flight_time_s > 3.0
            and closing_vel < -50.0  # clearly diverging (not marginal)
            and dist > self.PK_RADIUS_M * 3  # well outside 300 m kill zone
        ):
            self.state = "MISSED"
            return

        # ── Safety destruct (max flight time) ─────────────────────────────────
        if self.flight_time_s > 120.0:
            self.state = "MISSED"
            return

        # ── 10 sub-steps integration ──────────────────────────
        sub_dt = dt / 10
        for _ in range(10):
            spd = max(self.speed(), 1.0)
            dx = tx - self.x_m
            dy = ty - self.y_m
            dz = tz - self.z_m
            dvx = tvx - self.vx_ms
            dvy = tvy - self.vy_ms
            dvz = tvz - self.vz_ms
            sd = max(1.0, math.sqrt(dx**2 + dy**2 + dz**2))

            # Proximity fuze check inside sub-step
            sv = -(dx * dvx + dy * dvy + dz * dvz) / sd
            if sd < self.FUZE_RANGE_M and self.flight_time_s > 1.0:
                self.state = "DETONATED"
                self.dist_to_tgt_m = sd
                return

            lx = dx / sd
            ly = dy / sd
            lz = dz / sd
            # LOS rotation rate (omega) = (r × v_rel) / |r|²
            wx = (dy * dvz - dz * dvy) / sd**2
            wy = (dz * dvx - dx * dvz) / sd**2
            wz = (dx * dvy - dy * dvx) / sd**2
            omega = math.sqrt(wx**2 + wy**2 + wz**2)

            if self.flight_time_s < 2.0 or spd < 200.0:
                # Pure-pursuit phase (first 2s or below 200 m/s airspeed).
                # Steer lateral acceleration directly toward target.
                # PN requires non-zero omega; at low speed omega ≈ 0 so PN
                # commands are negligible — pure pursuit bridges that gap.
                pursuit_ax = lx * self.MAX_G * 9.81
                pursuit_ay = ly * self.MAX_G * 9.81
                pursuit_az = lz * self.MAX_G * 9.81
                # Project out the component along velocity (no reverse thrust)
                vhat_x = self.vx_ms / spd
                vhat_y = self.vy_ms / spd
                vhat_z = self.vz_ms / spd
                dot = pursuit_ax * vhat_x + pursuit_ay * vhat_y + pursuit_az * vhat_z
                ax = pursuit_ax - dot * vhat_x
                ay = pursuit_ay - dot * vhat_y
                az_cmd = pursuit_az - dot * vhat_z
            else:
                # True Proportional Navigation:
                #   a_cmd = N * Vc * ω_LOS
                # where:
                #   N    = navigation ratio (dimensionless, typically 3-5)
                #   Vc   = closing speed (m/s)  — floored to 100 m/s to prevent
                #          near-zero commands during slow approach phase
                #   ω_LOS = LOS rotation rate vector (rad/s)
                #          = (r × v_rel) / |r|²  (cross-product form)
                # The command direction is perpendicular to LOS in the ω plane.
                closing_speed = max(abs(sv), 100.0)
                ax = self.NAV_RATIO * closing_speed * (wy * lz - wz * ly)
                ay = self.NAV_RATIO * closing_speed * (wz * lx - wx * lz)
                az_cmd = self.NAV_RATIO * closing_speed * (wx * ly - wy * lx)

            cmd = math.sqrt(ax**2 + ay**2 + az_cmd**2)
            if cmd > self.MAX_G * 9.81 and cmd > 0:
                s = self.MAX_G * 9.81 / cmd
                ax *= s
                ay *= s
                az_cmd *= s

            # Thrust: high-thrust boost toward LOS for first 3s, then sustain
            if self.flight_time_s < self.BURN_TIME_S:
                if (
                    self.flight_time_s < self.BOOST_TIME_S
                    and self._boost_dir is not None
                ):
                    ta = self.BOOST_THRUST_N / self.MASS_KG
                    bx, by, bz = self._boost_dir
                    ax += ta * bx
                    ay += ta * by
                    az_cmd += ta * bz
                else:
                    ta = self.THRUST_N / self.MASS_KG
                    ax += ta * (self.vx_ms / spd)
                    ay += ta * (self.vy_ms / spd)
                    az_cmd += ta * (self.vz_ms / spd)

            # Aerodynamic drag
            rho = 1.225 * math.exp(-self.z_m / 8500.0)
            drag = (
                0.5 * rho * spd**2 * self.DRAG_COEFF * self.BODY_AREA_M2 / self.MASS_KG
            )
            ax -= drag * (self.vx_ms / spd)
            ay -= drag * (self.vy_ms / spd)
            az_cmd -= drag * (self.vz_ms / spd)
            az_cmd -= 9.81  # gravity

            self.vx_ms += ax * sub_dt
            self.vy_ms += ay * sub_dt
            self.vz_ms += az_cmd * sub_dt
            self.x_m += self.vx_ms * sub_dt
            self.y_m += self.vy_ms * sub_dt
            self.z_m += self.vz_ms * sub_dt

            # Ground impact check — suppressed for first 2s so the boost phase
            # can build speed before gravity has a chance to pull z below 0.
            if self.z_m < 0 and self.flight_time_s > 2.0:
                self.z_m = 0.0
                self.state = "MISSED"
                return


# ──────────────────────────────────────────────────────────────
#  Anti-Radiation Missile (ARM)  – enemy weapon
# ──────────────────────────────────────────────────────────────
class AntiRadiationMissile:
    SPEED_MS = 700.0
    FUZE_RANGE_M = 20.0
    LETHAL_RAD_M = 50.0

    def __init__(
        self, arm_id: int, pos: Tuple[float, float, float], heading_deg: float
    ):
        self.id = arm_id
        self.x_m, self.y_m, self.z_m = pos
        spd = self.SPEED_MS
        hr = math.radians(heading_deg)
        self.vx_ms = spd * math.sin(hr)
        self.vy_ms = spd * math.cos(hr)
        self.vz_ms = 0.0
        self.state = "HOMING"

    def update(
        self, dt: float, radar_emitting: bool, radar_pos: Tuple[float, float, float]
    ):
        if self.state in ("DETONATED", "MISSED", "BLIND"):
            return
        if not radar_emitting:
            self.state = "BLIND"
            return
        tx, ty, _ = radar_pos
        dx = tx - self.x_m
        dy = ty - self.y_m
        dist = math.sqrt(dx**2 + dy**2)
        if dist < self.FUZE_RANGE_M:
            self.state = "DETONATED"
            return
        if dist > 1.0:
            self.vx_ms = self.SPEED_MS * (dx / dist)
            self.vy_ms = self.SPEED_MS * (dy / dist)
        self.x_m += self.vx_ms * dt
        self.y_m += self.vy_ms * dt

    def range_from_origin(self) -> float:
        return math.sqrt(self.x_m**2 + self.y_m**2)

    def bearing_from_origin(self) -> float:
        return math.degrees(math.atan2(self.x_m, self.y_m)) % 360.0


# ──────────────────────────────────────────────────────────────
#  Weapons Manager
# ──────────────────────────────────────────────────────────────
class WeaponsManager:
    def __init__(self):
        self.missiles: Dict[int, Missile] = {}
        self.arms: Dict[int, AntiRadiationMissile] = {}
        self._next_mid = 1
        self._next_arm_id = 1

    def launch(self, target_id: int, launcher_pos: Tuple[float, float, float]) -> int:
        mid = self._next_mid
        m = Missile(mid, launcher_pos)
        m.target_id = target_id
        self.missiles[mid] = m
        self._next_mid += 1
        return mid

    def spawn_arm(self, pos: Tuple[float, float, float], heading_deg: float) -> int:
        aid = self._next_arm_id
        self.arms[aid] = AntiRadiationMissile(aid, pos, heading_deg)
        self._next_arm_id += 1
        return aid

    def update_missiles(
        self,
        dt: float,
        targets: dict,
        fcr_locked_id: Optional[int],
        weather_fn,
        ew_manager,
        active_jammers: list,
    ) -> List[int]:
        done = []
        for mid, m in list(self.missiles.items()):
            if m.state in ("DETONATED", "MISSED", "BLIND"):
                done.append(mid)
                continue
            t = targets.get(m.target_id)
            if t is None:
                m.state = "MISSED"
                done.append(mid)
                continue

            att_db = weather_fn(
                m.x_m, m.y_m, m.z_m, t.x_m, t.y_m, t.z_m, ARHSeeker.FREQ_HZ
            )

            total_jnoise_w = 0.0
            for jammer, jpos in active_jammers:
                rng = math.sqrt((jpos[0] - m.x_m) ** 2 + (jpos[1] - m.y_m) ** 2)
                total_jnoise_w += jammer.jamming_noise_watts(
                    rng, ARHSeeker.BANDWIDTH_HZ, ARHSeeker.FREQ_HZ
                )

            chaff_rcs = 0.0
            for cb in ew_manager.chaff_bundles.values():
                cdx = cb.x_m - m.x_m
                cdy = cb.y_m - m.y_m
                cr = math.sqrt(cdx**2 + cdy**2 + (cb.z_m - m.z_m) ** 2)
                if cr < 800.0:
                    chaff_rcs = max(chaff_rcs, cb.current_rcs_m2)

            target_rcs = t.get_rcs_m2(m.x_m, m.y_m)
            m.update(
                dt,
                t.get_position(),
                (t.vx_ms, t.vy_ms, t.vz_ms),
                target_rcs,
                fcr_locked_id == m.target_id,
                att_db,
                total_jnoise_w,
                chaff_rcs,
            )

            if m.state in ("DETONATED", "MISSED", "BLIND"):
                done.append(mid)
        return done

    def update_arms(
        self, dt: float, radar_emitting: bool, radar_pos: Tuple[float, float, float]
    ) -> List[int]:
        done = []
        for aid, arm in list(self.arms.items()):
            arm.update(dt, radar_emitting, radar_pos)
            if arm.state in ("DETONATED", "MISSED", "BLIND"):
                done.append(aid)
        return done
