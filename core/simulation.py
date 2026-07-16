"""
SAM Battery Simulator backend orchestration.
Systems wired here:
  • AN/FPS-20  early-warning search radar
  • AN/MPQ-46  fire-control / tracking radar (FCR)
  • ARH SAM interceptors (Pitbull mode, own radar equation)
  • Anti-Radiation Missile (ARM) threat with 60s repair timer
  • Electronic Warfare: noise jammers + chaff decoys
  • Target AI: Doppler-notch evasion, chaff dispensing, ARM firing
  • Volumetric weather with rain-attenuation ray-casting
"""

import math, time, datetime, warnings, random
from typing import Dict, List, Optional

import numpy as np

warnings.filterwarnings("ignore")

from core.radar import Radar
from core.fcr import TrackingRadar
from core.constants import bearing_to_xy, angle_in_sector, shortest_angle_deg
from core.engagement import ThreatDirector, MagazineState, mission_brief
from physics.propagation import horizon_range_m
from physics.rcs import ALL_AIRCRAFT
from physics.doppler import MTIProcessor
from physics.weather import WeatherManager
from physics.ew import EWManager, NoiseJammer
from physics.terrain import TerrainManager
from weapons.missile import MISSILE_VARIANTS, WeaponsManager
from weapons.point_defense import PantsirBattery
from targets.spawner import TargetManager, ScenarioGenerator
from display.ppi import PPIDisplay
from display.tui import CursesTUI

REPAIR_TIME_S = 60.0
# Cap sim dt so sub-systems stay stable; detection uses the full sweep arc
# so large steps no longer skip the beam over targets.
MAX_SIM_DT_S = 0.25


# After coming back online, short grace so ARMs don't re-kill before the
# operator can re-establish a picture (also models seeker reacquisition).
POST_REPAIR_GRACE_S = 12.0


class RadarDamageSystem:
    def __init__(self):
        self.state = "OPERATIONAL"
        self.repair_timer_s = 0.0
        self.times_hit = 0
        self.post_repair_grace_s = 0.0

    def take_hit(self):
        self.state = "REPAIRING"
        self.repair_timer_s = REPAIR_TIME_S
        self.times_hit += 1
        self.post_repair_grace_s = 0.0

    def update(self, dt: float) -> bool:
        """Advance repair/grace. Returns True once when radar returns OPERATIONAL."""
        came_online = False
        if self.state == "REPAIRING":
            self.repair_timer_s -= dt
            if self.repair_timer_s <= 0:
                self.state = "OPERATIONAL"
                self.repair_timer_s = 0.0
                self.post_repair_grace_s = POST_REPAIR_GRACE_S
                came_online = True
        if self.post_repair_grace_s > 0.0:
            self.post_repair_grace_s = max(0.0, self.post_repair_grace_s - dt)
        return came_online

    @property
    def emitting(self) -> bool:
        return self.state == "OPERATIONAL"

    @property
    def arm_vulnerable(self) -> bool:
        """False during repair and for a short period after coming online."""
        return self.state == "OPERATIONAL" and self.post_repair_grace_s <= 0.0

    def to_dict(self) -> Dict:
        return {
            "state": self.state,
            "repair_time_left_s": max(0.0, self.repair_timer_s),
            "times_hit": self.times_hit,
            "post_repair_grace_s": max(0.0, self.post_repair_grace_s),
        }


class RadarSimulation:
    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.radar = Radar.fps20_gci()
        self.fcr = TrackingRadar.hawk_fcr()
        self.damage = RadarDamageSystem()
        self.weather = WeatherManager()
        self.ew = EWManager()
        self.terrain = TerrainManager(seed=seed)
        self.terrain.spawn_default_battlefield()
        self.tm = TargetManager()
        self.scenario = ScenarioGenerator(self.tm)
        self.weapons = WeaponsManager()
        self.point_defense = PantsirBattery(seed=seed)
        self.magazine = MagazineState()
        self.threat = ThreatDirector(seed=seed)
        self.ppi = PPIDisplay()
        self.tui = CursesTUI(self.ppi)

        self.running = False
        self.time_scale = 10.0
        self.sim_time = 0.0
        self.last_real_time = time.time()

        self.det_threshold_db = 13.0
        self.false_alarm_rate_per_scan = 0.25
        self.mti_proc = MTIProcessor(
            prf_hz=self.radar.transmitter.prf_hz,
            wavelength_m=self.radar.wavelength_m,
            num_cancellers=2,
        )

        self.detected_targets: Dict[int, Dict] = {}
        self._sweep_prev_az_deg = 0.0
        # Last operator-facing note after pwr/freq/gain/mti/range changes
        self.last_control_note = "TX power 2.0 MW — default L-band search"
        # Soft session stats (sandbox feedback, not arcade score)
        self.stats = {
            "kills": 0,
            "survived": 0,
            "misses": 0,
            "blind": 0,
            "shots": 0,
            "arms_inbound": 0,
            "radar_hits": 0,
        }
        self._setup_demo()

    def _setup_demo(self):
        """
        Dense startup air picture (8–12 contacts, most inside 80 NM):
          mixed bombers / fighters / SEAD / stealth for systems checkout.
        """
        for _ in range(2):
            self.weather.spawn_random_storm()
        # Default PPI is 100 NM so demo contacts sit well inside the scope.
        self.ppi.set_range(100.0)
        # Core engagement targets (HAWK envelope + long paint)
        self.tm.spawn_at_position("tu95", 75, 45, 35000, 225, 420)
        self.tm.spawn_at_position("mig21", 28, 120, 28000, 300, 480)
        self.tm.spawn_at_position("mig25", 42, 270, 45000, 90, 550)
        self.tm.spawn_at_position("f117", 65, 200, 25000, 20, 450)
        # Density fill — all inside ~80 NM
        self.tm.spawn_at_position("su15", 55, 15, 32000, 195, 500)
        self.tm.spawn_at_position("f4", 48, 330, 12000, 150, 520)
        self.tm.spawn_at_position("a6", 38, 95, 8000, 275, 480)
        self.tm.spawn_at_position("tu22", 70, 180, 36000, 0, 450)
        self.tm.spawn_at_position("mig21", 60, 240, 25000, 60, 470)
        self.tm.spawn_at_position("su7", 50, 300, 22000, 120, 490)
        self._sweep_prev_az_deg = self.radar.current_azimuth_deg

    def update(self, real_dt: float):
        # Sub-step large wall-clock jumps so physics/FCR stay stable.
        remaining = max(0.0, real_dt) * self.time_scale
        while remaining > 1e-9:
            dt = min(remaining, MAX_SIM_DT_S)
            remaining -= dt
            self.sim_time += dt
            self.ppi.set_sim_time(self.sim_time)
            self.weather.update(dt)
            self.ew.update(dt)
            came_online = self.damage.update(dt)
            if came_online:
                self._on_radar_repaired()
            for variant in self.magazine.tick_reload(dt):
                self.tui.add_message(f"RELOAD complete: {variant}")
            self._update_targets(dt)
            self._update_point_defense(dt)
            self._update_weapons(dt)
            self._update_threat(dt)
            prev_az = self.radar.current_azimuth_deg
            if self.damage.emitting:
                self.radar.update_sweep(dt)
            self._sweep_prev_az_deg = prev_az
            self.ppi.set_sweep_angle(self.radar.current_azimuth_deg)
            if self.damage.emitting:
                self._run_ew_detections(prev_az, self.radar.current_azimuth_deg)
            self._update_fcr(dt)
            self.ppi._clear_old_hits()

    def _update_targets(self, dt: float):
        for t in list(self.tm.get_all_targets()):
            t.update(dt)
            if t.should_deploy_chaff():
                self.ew.deploy_chaff(t.x_m, t.y_m, t.z_m, count=3)
                self.tui.add_message(
                    f"TGT {t.id} ({t.aircraft_type.upper()}) DEPLOYS CHAFF"
                )
            if self._should_arm_engage(t):
                dx = -t.x_m
                dy = -t.y_m
                hdg = math.degrees(math.atan2(dx, dy)) % 360.0
                aid = self.weapons.spawn_arm((t.x_m, t.y_m, t.z_m), hdg)
                self.stats["arms_inbound"] += 1
                self.tui.add_message(
                    f"ARM LAUNCH from TGT {t.id} ({t.aircraft_type.upper()}) "
                    f"— ARM-{aid} inbound!"
                )
        purge = [
            tid
            for tid, t in self.tm.targets.items()
            if math.sqrt(t.x_m**2 + t.y_m**2) > 500 * 1852
        ]
        for tid in purge:
            del self.tm.targets[tid]

    def _update_weapons(self, dt: float):
        active_jammers = []
        for t in self.tm.get_all_targets():
            if t.has_jammer and t.jammer_active:
                jm = NoiseJammer(power_w=t.jammer_power_w)
                jm.active = True
                active_jammers.append((jm, (t.x_m, t.y_m, t.z_m)))

        def wx_att(x1, y1, z1, x2, y2, z2, freq):
            return self.weather.calculate_attenuation_db(x1, y1, z1, x2, y2, z2, freq)

        completed = self.weapons.update_missiles(
            dt,
            self.tm.targets,
            self.fcr.tracking_target_id,
            wx_att,
            self.ew,
            active_jammers,
        )

        for mid in completed:
            m = self.weapons.missiles.get(mid)
            if m is None:
                continue
            if m.state == "DETONATED":
                dist = m.dist_to_tgt_m
                pk_radius = max(1.0, m.variant.pk_radius_m)
                pk = max(0.0, 1.0 - dist / pk_radius)
                self.tui.add_message(
                    f"MSL-{mid} DETONATED {dist:.1f}m from TGT {m.target_id}"
                    f"  Pk={pk:.2f}"
                )
                if random.random() < pk:
                    self.tui.add_message(f"TARGET {m.target_id} DESTROYED")
                    self.stats["kills"] += 1
                    self.tm.remove_target(m.target_id)
                    if self.fcr.tracking_target_id == m.target_id:
                        self.fcr.break_lock()
                else:
                    self.tui.add_message(f"TGT {m.target_id} SURVIVED (Pk={pk:.2f})")
                    self.stats["survived"] += 1
            elif m.state == "MISSED":
                self.tui.add_message(f"MSL-{mid} MISSED")
                self.stats["misses"] += 1
            elif m.state == "BLIND":
                self.tui.add_message(f"MSL-{mid} BLIND (jammed/chaff/FCR loss)")
                self.stats["blind"] += 1

        # ARMs only home while the battery is a valid emitter (not repairing /
        # not in post-repair grace). During grace they coast/blind.
        completed_arms = self.weapons.update_arms(
            dt, self.damage.arm_vulnerable, (0.0, 0.0, 0.0)
        )
        for aid in completed_arms:
            arm = self.weapons.arms.get(aid)
            if arm is None:
                continue
            if arm.state == "DETONATED":
                self.damage.take_hit()
                self.stats["radar_hits"] += 1
                self.tui.add_message(
                    f"RADAR HIT BY ARM-{aid}! OFFLINE — REPAIRING {REPAIR_TIME_S:.0f}s"
                )
                self.fcr.break_lock()
            elif arm.state == "BLIND":
                self.tui.add_message(f"ARM-{aid} BLIND (radar shutdown)")
            if aid in self.weapons.arms:
                del self.weapons.arms[aid]

        for mid in completed:
            if mid in self.weapons.missiles:
                del self.weapons.missiles[mid]

    def _on_radar_repaired(self):
        """Radar back online after ARM hit — clear stale paints and resume sweep."""
        self.detected_targets.clear()
        self.ppi.clear_screen()
        self.ppi.set_sim_time(self.sim_time)
        # Inbound ARMs lose lock when the emitter was dark for a full repair cycle
        for aid in list(self.weapons.arms.keys()):
            arm = self.weapons.arms.get(aid)
            if arm is not None:
                arm.state = "BLIND"
            del self.weapons.arms[aid]
        self.tui.add_message(
            f"RADAR ONLINE — sweep resumed ({POST_REPAIR_GRACE_S:.0f}s ARM grace). "
            "Wait for PPI paints, then lock."
        )
        self.tui.add_message(
            "TIP: jammers nearby weaken paints — lock by ID still works on known tracks."
        )

    def _search_jammer_penalty_db(self, look_bearing_deg: float) -> float:
        """
        Noise-jammer effect on the *search beam looking at look_bearing*.

        Mainlobe (within ~half-beam of jammer): full contribution.
        Elsewhere: sidelobe leakage only. Total floor-raise is capped so a
        single escort jammer cannot blank the entire PPI after repair.
        """
        half_bw = max(1.0, self.radar.antenna.beamwidth_az_deg / 2.0)
        noise_w = max(self.radar.receiver.noise_power_w, 1e-30)
        total_j = 0.0
        for t in self.tm.get_all_targets():
            if not (t.has_jammer and t.jammer_active):
                continue
            rng = max(1.0, math.sqrt(t.x_m**2 + t.y_m**2))
            jam_brg = math.degrees(math.atan2(t.x_m, t.y_m)) % 360.0
            az_off = abs(shortest_angle_deg(look_bearing_deg, jam_brg))
            # Mainlobe weight 1.0 inside beam, falls to ~0.05 far sidelobes
            if az_off <= half_bw:
                weight = 1.0
            else:
                # Gaussian-ish sidelobe leakage
                weight = max(0.05, math.exp(-0.5 * (az_off / (half_bw * 4.0)) ** 2))
            jm = NoiseJammer(power_w=t.jammer_power_w)
            jm.active = True
            jn = jm.jamming_noise_watts(
                rng,
                self.radar.receiver.bandwidth_hz,
                self.radar.transmitter.frequency_hz,
            )
            total_j += jn * weight
        if total_j <= 0:
            return 0.0
        # Cap: never more than +18 dB global floor raise from noise jamming
        pen = 10.0 * math.log10(1.0 + total_j / noise_w)
        return min(18.0, pen)

    def _run_ew_detections(self, prev_az_deg: float, curr_az_deg: float):
        """
        Detect targets whose bearing was swept by the beam during this tick.

        At high time_scale the antenna jumps many degrees per frame; an
        instantaneous half-beamwidth gate then skips over every target. We
        paint a hit if the target's bearing lies on the clockwise arc from
        prev→curr expanded by half the beamwidth.
        """
        half_bw = self.radar.antenna.beamwidth_az_deg / 2.0
        arc_start = (prev_az_deg - half_bw) % 360.0
        arc_end = (curr_az_deg + half_bw) % 360.0
        # If the expanded arc covers the whole circle (large dt), treat as full scan.
        swept_with_beam = (curr_az_deg - prev_az_deg) % 360.0 + 2.0 * half_bw
        full_scan = swept_with_beam >= 360.0 - 1e-6
        # Beam look center for jammer sector weighting
        if full_scan:
            look_brg = curr_az_deg
        else:
            mid = (prev_az_deg + ((curr_az_deg - prev_az_deg) % 360.0) * 0.5) % 360.0
            look_brg = mid
        jammer_penalty_db = self._search_jammer_penalty_db(look_brg)

        for target in self.tm.get_all_targets():
            rel = target.get_relative_position(0, 0, 0)
            # Gate 1: unambiguous range (PRF limit)
            if rel["range_m"] > self.radar.transmitter.unambiguous_range_m:
                continue
            # Gate 2: radio horizon
            if rel["range_m"] > horizon_range_m(self.radar.location_alt_m, target.z_m):
                continue
            # Gate 3: target must be airborne (above ground clutter floor)
            if target.z_m < 30.0:
                continue
            # Gate 4: target bearing must fall in this tick's swept sector
            brg = rel["bearing_deg"]
            if not full_scan and not angle_in_sector(arc_start, arc_end, brg):
                continue

            # Off-boresight for gain: nearest point on the arc to the target bearing
            az_err = abs(shortest_angle_deg(curr_az_deg, brg))
            az_err = min(az_err, abs(shortest_angle_deg(prev_az_deg, brg)), half_bw)

            rcs = target.get_rcs_m2(0, 0, with_scintillation=True)
            thr = self._effective_det_threshold_db()
            detected, snr, _, _ = self.radar.can_detect(
                rcs,
                rel["range_m"],
                az_err,
                rel["elevation_deg"],
                thr,
            )

            tx, ty = bearing_to_xy(rel["range_m"], brg)
            att = self.weather.calculate_attenuation_db(
                0, 0, 0, tx, ty, target.z_m, self.radar.transmitter.frequency_hz
            )
            terrain_pen = self.terrain.detection_penalty_db(
                (0.0, 0.0, self.radar.location_alt_m),
                (target.x_m, target.y_m, target.z_m),
            )
            # Sector jammer floor + extra self-screen if THIS target is jamming
            snr -= att + jammer_penalty_db + terrain_pen
            if target.has_jammer and target.jammer_active:
                # Self-protect screen: extra loss on the jamming aircraft only
                snr -= min(12.0, 4.0 + jammer_penalty_db * 0.25)

            # Low-band search couples better into stealth coatings (gameplay amp)
            if target.is_stealth():
                freq_ghz = self.radar.transmitter.frequency_hz / 1e9
                snr += (1.3 - freq_ghz) * 3.5

            if self.ppi.mti_enabled:
                rv = target.get_radial_velocity(0, 0)
                resp = self.mti_proc.get_response_at_velocity(abs(rv))
                if resp < 0.1:
                    continue
                snr += 10 * math.log10(max(resp, 0.01))

            snr += 10 * math.log10(max((self.ppi.gain_pct / 100.0) ** 2, 1e-9))

            if self._detection_roll(snr):
                self.ppi.add_hit(rel["range_m"], brg, snr, target.id)
                self.detected_targets[target.id] = {
                    "target_id": target.id,
                    "aircraft_type": target.aircraft_type,
                    "range_nm": rel["range_m"] / 1852.0,
                    "bearing_deg": brg,
                    "elevation_deg": rel["elevation_deg"],
                    "altitude_ft": target.z_m * 3.28084,
                    "speed_ktas": target.speed_ms / 0.514444,
                    "heading_deg": target.heading_deg,
                    "snr_db": snr,
                    "detected": True,
                    "is_stealth": target.is_stealth(),
                    "jamming": target.jammer_active,
                    "chaff": target.chaff_count < 15,
                    "last_paint_s": self.sim_time,
                }

        self._inject_false_alarms(prev_az_deg, curr_az_deg, full_scan)

    def _effective_det_threshold_db(self) -> float:
        """Gain slightly shifts detection threshold (low gain = harder paints)."""
        g = max(self.ppi.gain_pct, 0) / 100.0
        return self.det_threshold_db + (1.0 - g) * 4.0

    def _should_arm_engage(self, t) -> bool:
        """
        ARM-capable AI only shoots when radar is hot *and* radiating enough
        power to home on. High TX power expands SEAD envelope (range + CD).
        """
        power_mw = self.radar.transmitter.peak_power_w / 1e6
        if not self.damage.arm_vulnerable or power_mw <= 0.2:
            return False
        if t.should_fire_arm(True):
            if power_mw > 3.0:
                t.arm_launch_cooldown_s = min(t.arm_launch_cooldown_s, 40.0)
            return True
        # Loud emitter: expanded engagement ring for SEAD
        if (
            power_mw > 3.0
            and t.arm_capable
            and t.arm_launch_cooldown_s <= 0
            and math.hypot(t.x_m, t.y_m) < 110.0 * 1852.0
        ):
            t.arm_launch_cooldown_s = 40.0
            return True
        return False

    def _detection_roll(self, snr_db: float) -> bool:
        margin_db = snr_db - self._effective_det_threshold_db()
        probability = 1.0 / (1.0 + math.exp(-margin_db / 2.5))
        return random.random() < probability

    def _inject_false_alarms(
        self, prev_az_deg: float, curr_az_deg: float, full_scan: bool
    ):
        gain_factor = max(self.ppi.gain_pct, 1) / 100.0
        # Scale FAR by fraction of circle swept this tick (full_scan → full rate).
        if full_scan:
            arc_frac = 1.0
        else:
            arc_frac = max(0.0, ((curr_az_deg - prev_az_deg) % 360.0) / 360.0)
        expected = self.false_alarm_rate_per_scan * gain_factor**2 * max(arc_frac, 0.02)
        if random.random() >= expected:
            return
        if full_scan:
            bearing = random.uniform(0.0, 360.0)
        else:
            span = (curr_az_deg - prev_az_deg) % 360.0
            bearing = (prev_az_deg + random.uniform(0.0, max(span, 0.1))) % 360.0
        range_m = random.uniform(5.0, self.ppi.range_scale_nm) * 1852.0
        thr = self._effective_det_threshold_db()
        snr_db = random.uniform(6.0, thr + 3.0)
        self.ppi.add_hit(range_m, bearing, snr_db, target_id=None)

    def _update_fcr(self, dt: float):
        if self.fcr.tracking_target_id is None:
            return
        t = self.tm.get_target(self.fcr.tracking_target_id)
        if t is None:
            self.fcr.break_lock()
            self.tui.add_message("FCR: track lost — target gone")
            return
        rel = t.get_relative_position(0, 0, 0)
        rcs = t.get_rcs_m2(0, 0)
        rv = t.get_radial_velocity(0, 0)
        self.fcr.update_track(dt, rel, rcs, rv, self.weather)
        if self.fcr.tracking_target_id is None:
            self.tui.add_message("FCR: TRACK LOST")

    def get_targets_data(self) -> List[Dict]:
        self.ppi._clear_old_hits()
        active = {
            h["target_id"]
            for h in self.ppi.hits
            if h.get("target_id") is not None
        }
        return [v for k, v in self.detected_targets.items() if k in active]

    def get_fcr_status(self) -> Dict:
        s = {
            "state": (
                "TRACKING"
                if self.fcr.lock_quality >= 0.8
                else "ACQUIRING"
                if self.fcr.tracking_target_id
                else "STANDBY"
            ),
            "current_az_deg": self.fcr.current_azimuth_deg,
            "current_el_deg": self.fcr.current_elevation_deg,
            "locked_target_id": self.fcr.tracking_target_id,
            "lock_quality": self.fcr.lock_quality,
            "lock_snr_db": self.fcr.lock_snr_db,
            "in_notch": False,
        }
        if self.fcr.tracking_target_id:
            t = self.tm.get_target(self.fcr.tracking_target_id)
            if t:
                rel = t.get_relative_position(0, 0, 0)
                rv = t.get_radial_velocity(0, 0)
                s.update(
                    {
                        "target_type": t.aircraft_type,
                        "target_range_nm": rel["range_m"] / 1852.0,
                        "target_az_deg": rel["bearing_deg"],
                        "target_el_deg": rel["elevation_deg"],
                        "target_alt_ft": t.z_m * 3.28084,
                        "target_speed_ktas": t.speed_ms / 0.514444,
                        "in_notch": abs(rv) < 30.0,
                    }
                )
        return s

    def get_missiles_data(self) -> List[Dict]:
        out = []
        for m in self.weapons.missiles.values():
            if m.state in ("DETONATED", "MISSED"):
                continue
            mode = (
                "PITBULL"
                if m.state == "PITBULL"
                else "SARH"
                if "SARH" in m.state
                else m.state
            )
            out.append(
                {
                    "id": m.id,
                    "state": m.state,
                    "guide_mode": mode,
                    "range_m": m.range_from_origin(),
                    "bearing_deg": m.bearing_from_origin(),
                    "altitude_m": m.z_m,
                    "velocity_ms": m.speed(),
                    "dist_to_tgt_m": m.dist_to_tgt_m,
                    "closing_vel_ms": m.closing_vel_ms,
                    "seeker_snr_db": m.seeker_snr_db,
                    "variant": m.variant.name,
                    "variant_display": m.variant.display_name,
                    "look_angle_deg": m.seeker_look_angle_deg,
                    "weather_att_db": m.weather_att_db,
                    "guidance_quality": m.guidance_quality,
                }
            )
        return out

    def get_arms_data(self) -> List[Dict]:
        return [
            {
                "range_m": arm.range_from_origin(),
                "bearing_deg": arm.bearing_from_origin(),
            }
            for arm in self.weapons.arms.values()
            if arm.state not in ("DETONATED", "MISSED", "BLIND")
        ]

    def get_weather_data(self) -> List[Dict]:
        return [
            {
                "range_m": math.sqrt(s.x_m**2 + s.y_m**2),
                "bearing_deg": math.degrees(math.atan2(s.x_m, s.y_m)) % 360,
                "radius_m": s.radius_m,
                "intensity": s.rain_rate_mm_hr,
            }
            for s in self.weather.storms
        ]

    def get_chaff_data(self) -> List[Dict]:
        return self.ew.get_chaff_for_ppi()

    def get_jamming_data(self) -> List[Dict]:
        return [
            {"bearing_deg": math.degrees(math.atan2(t.x_m, t.y_m)) % 360}
            for t in self.tm.get_all_targets()
            if t.has_jammer and t.jammer_active
        ]

    def get_terrain_data(self) -> List[Dict]:
        max_range_m = self.ppi.range_scale_nm * 1852.0
        return self.terrain.get_features_for_ppi(max_range_m)

    def get_magazine_status(self) -> Dict:
        st = self.magazine.status_dict()
        pd = self.point_defense.status_dict()
        # TUI accepts ready/total and/or by_type
        st["ready"] = st.get("total", 0)
        st["by_type"] = {
            "hawk": st.get("hawk", 0),
            "hawk_pip3": st.get("hawk_pip3", 0),
            "erint": st.get("erint", 0),
            "pantsir": pd.get("ready", 0),
        }
        st["pantsir"] = pd
        return st

    def get_threat_status(self) -> Dict:
        st = self.threat.status_dict()
        level_n = int(st.get("threat_level", 0) or 0)
        level_names = ["IDLE", "LOW", "MED", "HIGH", "CRIT", "MAX"]
        level = level_names[min(level_n, len(level_names) - 1)]
        closest = st.get("closest_hostile_nm")
        return {
            **st,
            "level": level,
            "closest_nm": closest,
            "arms_inbound": int(st.get("arm_inbound", 0) or 0),
        }

    def _update_point_defense(self, dt: float):
        """Pantsir engages inbound ARMs before they reach the site."""
        events = self.point_defense.update(dt, self.weapons.arms)
        for aid, kind in events:
            if kind == "INTERCEPT":
                self.tui.add_message(
                    f"PANTSIR INTERCEPT — ARM-{aid} destroyed  "
                    f"[{self.point_defense.ready}/{self.point_defense.magazine_cap} ready]"
                )
                if aid in self.weapons.arms:
                    del self.weapons.arms[aid]
            elif kind == "MISS":
                self.tui.add_message(
                    f"PANTSIR MISS on ARM-{aid}  "
                    f"[{self.point_defense.ready} ready]"
                )

    def _update_threat(self, dt: float):
        events = self.threat.update(dt, self.tm.get_all_targets(), self.damage)
        for ev in events:
            msg = ev.get("message")
            if msg:
                self.tui.add_message(msg)
            if ev.get("type") == "REINFORCEMENTS":
                self._handle_spawn_request(ev.get("spawn_request") or {})

    def _handle_spawn_request(self, req: Dict):
        """Spawn reinforcements from ThreatDirector spawn_request dict."""
        if not req:
            return
        type_counts = req.get("type_counts") or {}
        band = req.get("range_band_nm") or (80.0, 140.0)
        r_lo, r_hi = float(band[0]), float(band[1])
        entry = float(req.get("entry_bearing_deg", random.uniform(0, 360)))
        heading_to_origin = bool(req.get("heading_to_origin", True))
        spawned = 0
        for ac, n in type_counts.items():
            if ac not in ALL_AIRCRAFT:
                continue
            for i in range(int(n)):
                brg = (entry + random.uniform(-15, 15)) % 360.0
                rng = random.uniform(r_lo, r_hi)
                hdg = (brg + 180.0) % 360.0 if heading_to_origin else random.uniform(0, 360)
                alt = random.uniform(15000, 35000)
                spd = random.uniform(400, 520)
                self.tm.spawn_at_position(ac, rng, brg, alt, hdg, spd)
                spawned += 1
        label = req.get("label", "reinforcements")
        if spawned:
            self.tui.add_message(f"SPAWN {spawned} ({label})")

    def process_command(self, cmd: str):
        if not cmd.strip():
            return
        cmd = cmd.strip()
        if cmd.startswith("/"):
            cmd = cmd[1:].strip() or "/"
        parts = cmd.split()
        command = parts[0].lower()
        args = parts[1:]
        try:
            self._dispatch(command, args)
        except Exception as e:
            self.tui.add_message(f"ERROR: {e}")

    def get_radar_panel(self) -> Dict:
        return {
            "power_mw": self.radar.transmitter.peak_power_w / 1e6,
            "freq_ghz": self.radar.transmitter.frequency_hz / 1e9,
            "mti_on": bool(self.ppi.mti_enabled),
            "gain_pct": int(self.ppi.gain_pct),
            "range_nm": float(self.ppi.range_scale_nm),
            "det_threshold_db": self._effective_det_threshold_db(),
            "note": self.last_control_note,
        }

    def _note_control(self, msg: str):
        self.last_control_note = msg
        self.tui.add_message(msg)

    def _set_power_mw(self, mw: float):
        mw = max(0.05, min(5.0, float(mw)))
        self.radar.set_peak_power(mw * 1e6)
        if mw <= 0.5:
            note = f"TX power {mw:.1f} MW — reduced detection range / lower ARM attract"
        elif mw >= 4.0:
            note = f"TX power {mw:.1f} MW — max paint, higher SEAD risk"
        elif mw > 3.0:
            note = f"TX power {mw:.1f} MW — strong paint, elevated ARM risk"
        else:
            note = f"TX power {mw:.1f} MW — search range scales with sqrt-power"
        self._note_control(note)

    def _set_freq_ghz(self, ghz: float):
        ghz = max(0.4, min(3.0, float(ghz)))
        self.radar.set_frequency(ghz * 1e9)
        self.mti_proc.wavelength_m = self.radar.wavelength_m
        self.mti_proc.blind_velocity = (
            self.radar.wavelength_m * self.mti_proc.prf_hz / 2.0
        )
        if ghz < 0.7:
            note = f"FREQ {ghz:.1f} GHz (VHF) — better vs stealth coatings, worse resolution"
        elif abs(ghz - 1.3) < 0.05:
            note = f"FREQ {ghz:.1f} GHz — default L-band search"
        elif ghz < 1.0:
            note = f"FREQ {ghz:.1f} GHz (UHF/L-low) — good volume search, modest resolution"
        elif ghz < 2.0:
            note = f"FREQ {ghz:.1f} GHz (L-band) — balanced search paint"
        else:
            note = f"FREQ {ghz:.1f} GHz (S-band) — finer resolution, weaker vs stealth"
        self._note_control(note)

    def _set_gain_pct(self, pct: int):
        pct = max(0, min(100, int(pct)))
        self.ppi.set_gain(pct)
        if pct <= 30:
            note = f"GAIN {pct}% — weak paints, few false alarms"
        elif pct <= 50:
            note = f"GAIN {pct}% — weaker paints, fewer false alarms"
        elif pct >= 90:
            note = f"GAIN {pct}% — hot scope, more false alarms"
        else:
            note = f"GAIN {pct}% — receiver gain (SNR & FAR)"
        self._note_control(note)

    def _set_range_nm(self, nm: float):
        nm = max(25.0, min(400.0, float(nm)))
        # snap coarse steps to whole NM for clean display
        nm = round(nm)
        self.ppi.set_range(nm)
        note = f"PPI range {nm:.0f} NM — display scale only (not TX power)"
        self._note_control(note)

    def _toggle_mti(self):
        self.ppi.mti_enabled = not self.ppi.mti_enabled
        if self.ppi.mti_enabled:
            note = "MTI ON — notch slow/radial-zero targets; clutter down"
        else:
            note = "MTI OFF — full velocity response; more clutter/slow tracks"
        self._note_control(note)

    def _dispatch(self, cmd: str, args: List[str]):
        if cmd in ("help", "h", "?", "/"):
            self.tui.add_message("ENGAGEMENT : lock <id>  unlock  fire [missile]  salvo [missile]")
            self.tui.add_message("MISSILES   : missile list  missile select <hawk|hawk-pip3|erint>")
            self.tui.add_message(
                "MAGAZINE  : ammo  reload [hawk|hawk-pip3|erint|all|pantsir]"
            )
            self.tui.add_message(
                "DEFENSE   : Pantsir auto-engages inbound ARMs (status in ammo)"
            )
            self.tui.add_message(
                "RADAR      : radar  freq <GHz>  pwr <MW>  mti  gain <n>  +  -"
            )
            self.tui.add_message(
                "SPAWN      : spawn <type> <rng> <brg> <alt> <hdg> <spd>"
            )
            self.tui.add_message(
                "SCENARIOS  : scenario sead|stealth-raid|package|wild-weasel|"
                "soviet-raid|mass-raid|night-bomber|mixed-threat"
            )
            self.tui.add_message("OTHER      : weather  status  clear  list  quit")
            self.tui.add_message("HOTKEYS   : (empty CMD) f=fire  u=unlock  s=status  ?=help")
            self.tui.add_message("TIP       : paint on PPI → lock <id> → wait QUAL≥0.75 → fire")

        elif cmd == "lock" and args:
            try:
                tid = int(args[0])
            except ValueError:
                self.tui.add_message("FCR: lock needs a track ID number — e.g. lock 2")
                return
            if not self.damage.emitting:
                self.tui.add_message("FCR: radar offline — wait for repair")
                return
            t = self.tm.get_target(tid)
            if t:
                rel = t.get_relative_position(0, 0, 0)
                rcs = t.get_rcs_m2(0, 0, with_scintillation=False)
                can_acquire, reason, snr_db = self.fcr.acquisition_status(
                    rel, rcs, self.weather
                )
                if not can_acquire:
                    # Helpful alternatives when the requested ID fails
                    self.tui.add_message(f"FCR: cannot lock TGT {tid} — {reason}")
                    alts = []
                    for ot in sorted(
                        self.tm.get_all_targets(),
                        key=lambda x: x.get_relative_position(0, 0, 0)["range_m"],
                    ):
                        if ot.id == tid:
                            continue
                        orel = ot.get_relative_position(0, 0, 0)
                        orcs = ot.get_rcs_m2(0, 0, with_scintillation=False)
                        ok, _, _ = self.fcr.acquisition_status(orel, orcs, self.weather)
                        if ok:
                            alts.append(
                                f"{ot.id}:{ot.aircraft_type}"
                                f"@{orel['range_m']/1852.0:.0f}nm"
                            )
                        if len(alts) >= 4:
                            break
                    if alts:
                        self.tui.add_message("FCR: try lock " + "  ".join(alts))
                    return
                painted = tid in {
                    h.get("target_id")
                    for h in self.ppi.hits
                    if h.get("target_id") is not None
                }
                self.fcr.attempt_lock(tid, rel["bearing_deg"], rel["elevation_deg"])
                self.fcr.lock_snr_db = snr_db
                note = "" if painted else "  (no recent PPI paint — sandbox lock OK)"
                self.tui.add_message(
                    f"FCR: locking TGT {tid} ({t.aircraft_type})  "
                    f"SNR={snr_db:.1f}dB  Q={self.fcr.lock_quality:.2f}{note}"
                )
                self.tui.add_message(
                    f"FCR: QUAL building — fire when ≥0.75  "
                    f"(RNG {rel['range_m']/1852.0:.0f}NM BRG {rel['bearing_deg']:.0f}°)"
                )
            else:
                known = sorted(self.tm.targets.keys())
                self.tui.add_message(
                    f"Target {tid} not found — live IDs: "
                    + (", ".join(str(i) for i in known[:12]) if known else "none")
                )

        elif cmd == "unlock":
            self.fcr.break_lock()
            self.tui.add_message("FCR: lock released")

        elif cmd in ("fire", "launch"):
            self._fire(1, args[0].lower() if args else None)

        elif cmd == "salvo":
            self._fire(2, args[0].lower() if args else None)

        elif cmd == "missile" and args and args[0] == "list":
            for variant in MISSILE_VARIANTS.values():
                self.tui.add_message(
                    f"{variant.name}: {variant.display_name}  "
                    f"Rmax={variant.max_launch_range_m / 1852.0:.0f}NM  "
                    f"ceil={variant.max_launch_altitude_m * 3.28084:.0f}ft  "
                    f"FOV={variant.seeker_fov_deg:.0f}deg"
                )

        elif cmd == "missile" and len(args) >= 2 and args[0] == "select":
            if self.weapons.select_variant(args[1]):
                variant = self.weapons.selected_variant
                self.tui.add_message(f"Selected missile: {variant.display_name}")
            else:
                self.tui.add_message("Unknown missile — use 'missile list'")

        elif cmd == "missile":
            variant = self.weapons.selected_variant
            self.tui.add_message(f"Selected missile: {variant.name} ({variant.display_name})")
            self.tui.add_message("Use: missile list | missile select <type>")

        elif cmd == "freq" and args:
            self._set_freq_ghz(float(args[0]))

        elif cmd == "pwr" and args:
            self._set_power_mw(float(args[0]))

        elif cmd in ("mti", "radar_mti_toggle"):
            self._toggle_mti()

        elif cmd == "gain" and args:
            self._set_gain_pct(int(float(args[0])))

        elif cmd == "radar_pwr_delta" and args:
            cur = self.radar.transmitter.peak_power_w / 1e6
            self._set_power_mw(cur + float(args[0]))

        elif cmd == "radar_freq_delta" and args:
            cur = self.radar.transmitter.frequency_hz / 1e9
            self._set_freq_ghz(cur + float(args[0]))

        elif cmd == "radar_gain_delta" and args:
            self._set_gain_pct(self.ppi.gain_pct + int(float(args[0])))

        elif cmd == "radar_range_delta" and args:
            self._set_range_nm(self.ppi.range_scale_nm + float(args[0]))

        elif cmd == "radar_close":
            self.tui.add_message("Radar panel closed")

        elif cmd == "radar":
            p = self.get_radar_panel()
            self.tui.add_message(
                f"RADAR  PWR={p['power_mw']:.2f}MW  FREQ={p['freq_ghz']:.2f}GHz  "
                f"GAIN={p['gain_pct']}%  MTI={'ON' if p['mti_on'] else 'OFF'}  "
                f"RNG={p['range_nm']:.0f}NM  THR={p['det_threshold_db']:.1f}dB"
            )
            if p.get("note"):
                self.tui.add_message(p["note"])
            self.tui.add_message(
                "Adjust: pwr/freq/gain <val> | radar_*_delta | mti | + -"
            )

        elif cmd in ("+", "zoomin"):
            self._set_range_nm(self.ppi.range_scale_nm - 25)

        elif cmd in ("-", "zoomout"):
            self._set_range_nm(self.ppi.range_scale_nm + 25)

        elif cmd == "zoomfine_in":
            self._set_range_nm(self.ppi.range_scale_nm - 10)

        elif cmd == "zoomfine_out":
            self._set_range_nm(self.ppi.range_scale_nm + 10)

        elif cmd == "spawn" and len(args) >= 6:
            ac, rng, brg, alt, hdg, spd = (
                args[0],
                float(args[1]),
                float(args[2]),
                float(args[3]),
                float(args[4]),
                float(args[5]),
            )
            if ac not in ALL_AIRCRAFT:
                self.tui.add_message(f"Unknown type '{ac}' — use 'list'")
            else:
                t = self.tm.spawn_at_position(ac, rng, brg, alt, hdg, spd)
                self.tui.add_message(
                    f"Spawned {ac} ID={t.id} at {rng:.0f}nm/{brg:.0f}deg"
                )

        elif cmd == "random":
            ac = args[0] if args else "mig21"
            t = self.tm.spawn_random_patrol(ac)
            self.tui.add_message(f"Random {ac} patrol  ID={t.id}")

        elif cmd == "scenario" and args:
            self._run_scenario(args[0].lower())
        elif cmd == "scenario":
            self.tui.add_message(
                "Scenarios: soviet-raid sead stealth-raid package wild-weasel "
                "mass-raid night-bomber mixed-threat"
            )

        elif cmd in ("ammo", "magazine", "mag"):
            st = self.magazine.status_dict()
            pd = self.point_defense.status_dict()
            self.tui.add_message(
                f"MAGAZINE  hawk:{st['hawk']}  hawk_pip3:{st['hawk_pip3']}  "
                f"erint:{st['erint']}  total:{st['total']}"
            )
            self.tui.add_message(
                f"PANTSIR   ready:{pd['ready']}/{pd['cap']}  "
                f"intercepts:{pd['kills']}  miss:{pd['misses']}"
            )
            reloading = st.get("reloading") or {}
            if reloading:
                bits = [f"{k}:{v:.0f}s" for k, v in reloading.items()]
                self.tui.add_message("RELOADING " + "  ".join(bits))

        elif cmd == "reload":
            # reload pantsir | reload [hawk|erint|all]
            if args and args[0].lower() in ("pantsir", "pd", "shorad"):
                added = self.point_defense.reload()
                self.tui.add_message(
                    f"PANTSIR reloaded +{added}  "
                    f"ready {self.point_defense.ready}/{self.point_defense.magazine_cap}"
                )
            else:
                variants = (
                    ["hawk", "hawk_pip3", "erint"]
                    if not args or args[0].lower() in ("all", "*")
                    else [args[0].lower()]
                )
                for v in variants:
                    if self.magazine.start_reload(v):
                        self.tui.add_message(
                            f"RELOAD started: {v} ({self.magazine.reload_time_s:.0f}s)"
                        )
                    else:
                        self.tui.add_message(
                            f"RELOAD denied: {v} (full or already reloading)"
                        )

        elif cmd == "weather":
            s = self.weather.spawn_random_storm()
            rng = math.sqrt(s.x_m**2 + s.y_m**2) / 1852.0
            self.tui.add_message(
                f"Storm at {rng:.0f}NM  R={s.radius_m / 1852:.0f}NM  {s.rain_rate_mm_hr:.0f}mm/hr"
            )

        elif cmd == "status":
            st = self.magazine.status_dict()
            thr = self.threat.status_dict()
            self.tui.add_message(
                f"Targets:{self.tm.count()}  "
                f"Missiles:{len(self.weapons.missiles)}  "
                f"ARMs:{len(self.weapons.arms)}  "
                f"Chaff:{len(self.ew.chaff_bundles)}  "
                f"Radar:{self.damage.state}  "
                f"SAM:{self.weapons.selected_variant.name}  "
                f"t={self.sim_time:.0f}s"
            )
            self.tui.add_message(
                f"MAG  hawk:{st['hawk']} pip3:{st['hawk_pip3']} "
                f"erint:{st['erint']} total:{st['total']}  "
                f"THREAT L{thr.get('threat_level', 0)}  "
                f"close:{thr.get('close_contacts', 0)}  "
                f"breach:{thr.get('breach_count', 0)}"
            )
            pd = self.point_defense.status_dict()
            self.tui.add_message(
                f"SESSION  kills:{self.stats['kills']}  "
                f"survived:{self.stats['survived']}  "
                f"miss:{self.stats['misses']}  "
                f"blind:{self.stats['blind']}  "
                f"shots:{self.stats['shots']}  "
                f"ARMs:{self.stats['arms_inbound']}  "
                f"radar_hits:{self.stats['radar_hits']}"
            )
            self.tui.add_message(
                f"PANTSIR  ready:{pd['ready']}/{pd['cap']}  "
                f"kills:{pd['kills']}  miss:{pd['misses']}  "
                f"Rmax:{pd['max_range_nm']:.0f}NM"
            )

        elif cmd == "list":
            self.tui.add_message("  ".join(sorted(ALL_AIRCRAFT.keys())))

        elif cmd == "clear":
            self.tm.clear_all()
            self.detected_targets.clear()
            self.ppi.clear_screen()
            self.fcr.break_lock()
            self.weapons.missiles.clear()
            self.weapons.arms.clear()
            self.ew.chaff_bundles.clear()
            self.weather.storms.clear()
            self.tui.add_message("Cleared all")

        elif cmd in ("quit", "exit", "q"):
            self.running = False

        else:
            self.tui.add_message(f"Unknown: '{cmd}' — type 'help'")

    def _fire(self, count: int, variant_name: Optional[str] = None):
        if variant_name is not None and variant_name not in MISSILE_VARIANTS:
            self.tui.add_message("WEAPONS: unknown missile — use 'missile list'")
            return
        if not self.damage.emitting:
            self.tui.add_message("WEAPONS: radar offline")
            return
        if self.fcr.tracking_target_id is None:
            self.tui.add_message("WEAPONS: no FCR lock — use 'lock <id>'")
            return
        if self.fcr.lock_quality < 0.75:
            self.tui.add_message(
                f"WEAPONS: lock too weak ({self.fcr.lock_quality:.2f}) — wait"
            )
            return
        # Resolve magazine key for the selected/override variant
        fire_variant = variant_name or self.weapons.selected_variant.name
        if not self.magazine.can_fire(fire_variant):
            self.tui.add_message(
                f"WEAPONS: magazine empty for {fire_variant} — reload"
            )
            return
        tid = self.fcr.tracking_target_id
        t = self.tm.get_target(tid)
        if t:
            can_launch, reason = self.weapons.launch_envelope_status(
                t.get_position(), (0.0, 0.0, 0.0), variant_name
            )
            if not can_launch:
                self.tui.add_message(f"WEAPONS: hold fire — {reason}")
                return
            brg = math.degrees(math.atan2(t.x_m, t.y_m)) % 360.0
            t.trigger_missile_warning(brg)
        launched = 0
        for _ in range(count):
            if not self.magazine.can_fire(fire_variant):
                self.tui.add_message(
                    f"WEAPONS: magazine empty for {fire_variant} — stop"
                )
                break
            if not self.magazine.consume(fire_variant, 1):
                self.tui.add_message(
                    f"WEAPONS: magazine empty for {fire_variant} — stop"
                )
                break
            mid = self.weapons.launch(tid, (0.0, 0.0, 0.0), variant_name)
            variant = self.weapons.missiles[mid].variant
            self.stats["shots"] += 1
            launched += 1
            self.tui.add_message(
                f"FOX! {variant.display_name} MSL-{mid} -> TGT {tid}  "
                f"PITBULL@{variant.pitbull_range_m / 1000.0:.0f}km"
            )
        if launched and count > 1 and launched < count:
            self.tui.add_message(f"WEAPONS: salvo partial ({launched}/{count})")

    def _run_scenario(self, name: str):
        # Normalize aliases
        aliases = {
            "soviet": "soviet-raid",
            "soviet_raid": "soviet-raid",
            "stealth": "stealth-raid",
            "stealth_raid": "stealth-raid",
            "wild_weasel": "wild-weasel",
            "weasel": "wild-weasel",
            "mass_raid": "mass-raid",
            "mass": "mass-raid",
            "night_bomber": "night-bomber",
            "night_bomber_stream": "night-bomber",
            "night-bomber-stream": "night-bomber",
            "bomber-stream": "night-bomber",
            "mixed_threat": "mixed-threat",
            "mixed": "mixed-threat",
            "strike": "package",
            "strike-package": "package",
        }
        name = aliases.get(name, name)

        tbl = {
            "soviet-raid": (self.scenario.soviet_strike_package, ()),
            "sead": (self.scenario.sead_attack, ()),
            "stealth-raid": (self.scenario.stealth_raid, ()),
            "package": (self.scenario.strike_package, ()),
            "wild-weasel": (self.scenario.wild_weasel, ()),
            "mass-raid": (self.scenario.mass_raid, ()),
            "night-bomber": (self.scenario.night_bomber_stream, ()),
            "mixed-threat": (self.scenario.mixed_threat, ()),
        }
        # Skip entries if peer agent has not landed the method yet
        tbl = {k: v for k, v in tbl.items() if callable(v[0])}
        if name not in tbl:
            self.tui.add_message("Scenarios: " + "  ".join(sorted(tbl.keys())))
            return

        # Prefer clear-then-spawn so scenario picture is clean
        self.tm.clear_all()
        self.detected_targets.clear()
        self.ppi.clear_screen()
        self.fcr.break_lock()
        self.weapons.missiles.clear()
        self.weapons.arms.clear()
        self.ew.chaff_bundles.clear()

        fn, fn_args = tbl[name]
        ts = fn(*fn_args)
        brief = mission_brief(name)
        for line in brief.splitlines():
            self.tui.add_message(line)
        self.tui.add_message(
            f"SCENARIO [{name.upper()}] — {len(ts)} aircraft inbound"
        )

    def run_curses(self, stdscr):
        import traceback

        try:
            self.tui.init_curses(stdscr)
            self.running = True
            self.tui.add_message("AN/FPS-20 + AN/MPQ-46 SAM Battery online")
            self.tui.add_message(
                f"Demo: {self.tm.count()} contacts + terrain + Pantsir SHORAD online"
            )
            self.tui.add_message(
                "Loop: lock <id> → QUAL≥0.75 → fire | r=radar panel | ammo"
            )
            self.tui.add_message(
                "Hotkeys: f=fire u=unlock s=status r=radar ?=help  +/- zoom"
            )
            self.tui.add_message(
                "Type 'radar' for control panel — power/freq change detection & SEAD risk"
            )

            while self.running:
                now = time.time()
                dt = min(now - self.last_real_time, 0.1)
                self.last_real_time = now

                self.update(dt)
                cmd = self.tui.handle_input()
                if cmd is not None:
                    self.process_command(cmd)

                status = {
                    "freq_ghz": self.radar.transmitter.frequency_hz / 1e9,
                    "power_mw": self.radar.transmitter.peak_power_w / 1e6,
                    "prf_hz": self.radar.transmitter.prf_hz,
                    "tracks": self.get_targets_data(),
                }
                utc = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%SZ")

                render_kwargs = dict(
                    targets_data=self.get_targets_data(),
                    radar_status=status,
                    fcr_status=self.get_fcr_status(),
                    missiles_data=self.get_missiles_data(),
                    weather_data=self.get_weather_data(),
                    chaff_data=self.get_chaff_data(),
                    jamming_data=self.get_jamming_data(),
                    arms_data=self.get_arms_data(),
                    damage_status=self.damage.to_dict(),
                    time_utc=utc,
                    terrain_data=self.get_terrain_data(),
                    threat_status=self.get_threat_status(),
                    magazine_status=self.get_magazine_status(),
                )
                # Pass radar_panel only if TUI signature accepts it
                try:
                    import inspect

                    sig = inspect.signature(self.tui.render)
                    if "radar_panel" in sig.parameters:
                        render_kwargs["radar_panel"] = self.get_radar_panel()
                except (TypeError, ValueError):
                    pass
                self.tui.render(**render_kwargs)
                time.sleep(0.02)

        except Exception:
            with open("crash.log", "w") as f:
                f.write(traceback.format_exc())
            raise
