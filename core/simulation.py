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
from physics.propagation import horizon_range_m
from physics.rcs import ALL_AIRCRAFT
from physics.doppler import MTIProcessor
from physics.weather import WeatherManager
from physics.ew import EWManager, NoiseJammer
from weapons.missile import MISSILE_VARIANTS, WeaponsManager
from targets.spawner import TargetManager, ScenarioGenerator
from display.ppi import PPIDisplay
from display.tui import CursesTUI

REPAIR_TIME_S = 60.0


class RadarDamageSystem:
    def __init__(self):
        self.state = "OPERATIONAL"
        self.repair_timer_s = 0.0
        self.times_hit = 0

    def take_hit(self):
        self.state = "REPAIRING"
        self.repair_timer_s = REPAIR_TIME_S
        self.times_hit += 1

    def update(self, dt: float):
        if self.state == "REPAIRING":
            self.repair_timer_s -= dt
            if self.repair_timer_s <= 0:
                self.state = "OPERATIONAL"
                self.repair_timer_s = 0.0

    @property
    def emitting(self) -> bool:
        return self.state == "OPERATIONAL"

    def to_dict(self) -> Dict:
        return {
            "state": self.state,
            "repair_time_left_s": max(0.0, self.repair_timer_s),
            "times_hit": self.times_hit,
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
        self.tm = TargetManager()
        self.scenario = ScenarioGenerator(self.tm)
        self.weapons = WeaponsManager()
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
        self._setup_demo()

    def _setup_demo(self):
        """
        Spawn a representative startup scenario:
          - Tu-95 Bear bomber at long range (near FCR engagement limit)
          - MiG-21 Fishbed at medium range (reliable detection and engagement)
          - MiG-25 Foxbat at high altitude (high-SNR track)
          - F-117 stealth infiltrator (intentionally invisible — challenge target)
        All positions chosen to be within the AN/FPS-20 detection envelope.
        """
        for _ in range(2):
            self.weather.spawn_random_storm()
        self.tm.spawn_at_position("tu95", 150, 45, 35000, 225, 420)
        self.tm.spawn_at_position("mig21", 70, 120, 28000, 300, 480)
        self.tm.spawn_at_position("mig25", 100, 270, 45000, 90, 550)
        self.tm.spawn_at_position("f117", 85, 200, 25000, 20, 450)

    def update(self, real_dt: float):
        dt = real_dt * self.time_scale
        self.sim_time += dt
        self.weather.update(dt)
        self.ew.update(dt)
        self.damage.update(dt)
        self._update_targets(dt)
        self._update_weapons(dt)
        if self.damage.emitting:
            self.radar.update_sweep(dt)
        self.ppi.set_sweep_angle(self.radar.current_azimuth_deg)
        if self.damage.emitting:
            self._run_ew_detections()
        self._update_fcr(dt)

    def _update_targets(self, dt: float):
        for t in list(self.tm.get_all_targets()):
            t.update(dt)
            if t.should_deploy_chaff():
                self.ew.deploy_chaff(t.x_m, t.y_m, t.z_m, count=3)
                self.tui.add_message(
                    f"TGT {t.id} ({t.aircraft_type.upper()}) DEPLOYS CHAFF"
                )
            if self.damage.emitting and t.should_fire_arm(self.damage.emitting):
                dx = -t.x_m
                dy = -t.y_m
                hdg = math.degrees(math.atan2(dx, dy)) % 360.0
                aid = self.weapons.spawn_arm((t.x_m, t.y_m, t.z_m), hdg)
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
                pk = max(0.0, 1.0 - dist / m.PK_RADIUS_M)
                self.tui.add_message(
                    f"MSL-{mid} DETONATED {dist:.1f}m from TGT {m.target_id}"
                    f"  Pk={pk:.2f}"
                )
                if random.random() < pk:
                    self.tui.add_message(f"TARGET {m.target_id} DESTROYED")
                    self.tm.remove_target(m.target_id)
                    if self.fcr.tracking_target_id == m.target_id:
                        self.fcr.break_lock()
                else:
                    self.tui.add_message(f"TGT {m.target_id} SURVIVED (Pk={pk:.2f})")
            elif m.state == "MISSED":
                self.tui.add_message(f"MSL-{mid} MISSED")
            elif m.state == "BLIND":
                self.tui.add_message(f"MSL-{mid} BLIND (jammed/chaff/FCR loss)")

        completed_arms = self.weapons.update_arms(
            dt, self.damage.emitting, (0.0, 0.0, 0.0)
        )
        for aid in completed_arms:
            arm = self.weapons.arms.get(aid)
            if arm is None:
                continue
            if arm.state == "DETONATED":
                self.damage.take_hit()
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

    def _run_ew_detections(self):
        jammer_penalty_db = 0.0
        for t in self.tm.get_all_targets():
            if t.has_jammer and t.jammer_active:
                rng = max(1.0, math.sqrt(t.x_m**2 + t.y_m**2))
                jm = NoiseJammer(power_w=t.jammer_power_w)
                jm.active = True
                jn = jm.jamming_noise_watts(
                    rng,
                    self.radar.receiver.bandwidth_hz,
                    self.radar.transmitter.frequency_hz,
                )
                if jn > 0 and self.radar.receiver.noise_power_w > 0:
                    jammer_penalty_db += 10 * math.log10(
                        1 + jn / self.radar.receiver.noise_power_w
                    )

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
            # Gate 4: azimuth beam gate — half-beamwidth either side of boresight
            az_diff = abs(
                (rel["bearing_deg"] - self.radar.current_azimuth_deg + 180) % 360 - 180
            )
            if az_diff > self.radar.antenna.beamwidth_az_deg / 2.0:
                continue

            rcs = target.get_rcs_m2(0, 0, with_scintillation=True)
            # Pass the real azimuth offset so beam gain is computed correctly.
            detected, snr, _, _ = self.radar.can_detect(
                rcs,
                rel["range_m"],
                az_diff,
                rel["elevation_deg"],
                self.det_threshold_db,
            )

            tx = rel["range_m"] * math.cos(math.radians(rel["bearing_deg"]))
            ty = rel["range_m"] * math.sin(math.radians(rel["bearing_deg"]))
            att = self.weather.calculate_attenuation_db(
                0, 0, 0, tx, ty, target.z_m, self.radar.transmitter.frequency_hz
            )
            snr -= att + jammer_penalty_db

            if self.ppi.mti_enabled:
                rv = target.get_radial_velocity(0, 0)
                resp = self.mti_proc.get_response_at_velocity(abs(rv))
                if resp < 0.1:
                    continue
                snr += 10 * math.log10(max(resp, 0.01))

            snr += 10 * math.log10(max((self.ppi.gain_pct / 100.0) ** 2, 1e-9))

            if self._detection_roll(snr):
                self.ppi.add_hit(rel["range_m"], rel["bearing_deg"], snr, target.id)
                self.detected_targets[target.id] = {
                    "target_id": target.id,
                    "aircraft_type": target.aircraft_type,
                    "range_nm": rel["range_m"] / 1852.0,
                    "bearing_deg": rel["bearing_deg"],
                    "elevation_deg": rel["elevation_deg"],
                    "altitude_ft": target.z_m * 3.28084,
                    "speed_ktas": target.speed_ms / 0.514444,
                    "heading_deg": target.heading_deg,
                    "snr_db": snr,
                    "detected": True,
                    "is_stealth": target.is_stealth(),
                    "jamming": target.jammer_active,
                    "chaff": target.chaff_count < 15,
                }

        self._inject_false_alarms()

    def _detection_roll(self, snr_db: float) -> bool:
        margin_db = snr_db - self.det_threshold_db
        probability = 1.0 / (1.0 + math.exp(-margin_db / 2.5))
        return random.random() < probability

    def _inject_false_alarms(self):
        gain_factor = max(self.ppi.gain_pct, 1) / 100.0
        expected = self.false_alarm_rate_per_scan * gain_factor**2
        if random.random() >= expected:
            return
        beam_half_width = self.radar.antenna.beamwidth_az_deg / 2.0
        bearing = (self.radar.current_azimuth_deg + random.uniform(-beam_half_width, beam_half_width)) % 360.0
        range_m = random.uniform(5.0, self.ppi.range_scale_nm) * 1852.0
        snr_db = random.uniform(6.0, self.det_threshold_db + 3.0)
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
        now = time.time()
        active = {
            h["target_id"]
            for h in self.ppi.hits
            if (now - h["timestamp"]) < self.ppi.phosphor_persistence_sec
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

    def _dispatch(self, cmd: str, args: List[str]):
        if cmd in ("help", "h", "?", "/"):
            self.tui.add_message("ENGAGEMENT : lock <id>  unlock  fire [missile]  salvo [missile]")
            self.tui.add_message("MISSILES   : missile list  missile select <hawk|hawk-pip3|erint>")
            self.tui.add_message(
                "RADAR      : freq <GHz>  pwr <MW>  mti  gain <n>  +  -"
            )
            self.tui.add_message(
                "SPAWN      : spawn <type> <rng> <brg> <alt> <hdg> <spd>"
            )
            self.tui.add_message(
                "SCENARIOS  : scenario sead|stealth-raid|package|wild-weasel|soviet-raid"
            )
            self.tui.add_message("OTHER      : weather  status  clear  list  quit")

        elif cmd == "lock" and args:
            tid = int(args[0])
            t = self.tm.get_target(tid)
            if t:
                rel = t.get_relative_position(0, 0, 0)
                rcs = t.get_rcs_m2(0, 0, with_scintillation=False)
                can_acquire, reason, snr_db = self.fcr.acquisition_status(
                    rel, rcs, self.weather
                )
                if not can_acquire:
                    self.tui.add_message(f"FCR: cannot lock TGT {tid} — {reason}")
                    return
                self.fcr.attempt_lock(tid, rel["bearing_deg"], rel["elevation_deg"])
                self.fcr.lock_snr_db = snr_db
                self.tui.add_message(f"FCR: slewing to TGT {tid}  SNR={snr_db:.1f}dB")
            else:
                self.tui.add_message(f"Target {tid} not found")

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
            ghz = float(args[0])
            self.radar.set_frequency(ghz * 1e9)
            self.mti_proc.wavelength_m = self.radar.wavelength_m
            self.mti_proc.blind_velocity = (
                self.radar.wavelength_m * self.mti_proc.prf_hz / 2.0
            )
            self.tui.add_message(f"EW radar: {ghz:.2f} GHz")

        elif cmd == "pwr" and args:
            mw = float(args[0])
            self.radar.set_peak_power(mw * 1e6)
            self.tui.add_message(f"TX power: {mw:.1f} MW")

        elif cmd == "mti":
            self.ppi.mti_enabled = not self.ppi.mti_enabled
            self.tui.add_message(f"MTI: {'ON' if self.ppi.mti_enabled else 'OFF'}")

        elif cmd == "gain" and args:
            self.ppi.set_gain(int(args[0]))
            self.tui.add_message(f"Gain: {self.ppi.gain_pct}%")

        elif cmd in ("+", "zoomin"):
            self.ppi.set_range(max(50, self.ppi.range_scale_nm - 50))
            self.tui.add_message(f"Range: {self.ppi.range_scale_nm:.0f} NM")

        elif cmd in ("-", "zoomout"):
            self.ppi.set_range(min(400, self.ppi.range_scale_nm + 50))
            self.tui.add_message(f"Range: {self.ppi.range_scale_nm:.0f} NM")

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
                "Scenarios: soviet-raid sead stealth-raid package wild-weasel"
            )

        elif cmd == "weather":
            s = self.weather.spawn_random_storm()
            rng = math.sqrt(s.x_m**2 + s.y_m**2) / 1852.0
            self.tui.add_message(
                f"Storm at {rng:.0f}NM  R={s.radius_m / 1852:.0f}NM  {s.rain_rate_mm_hr:.0f}mm/hr"
            )

        elif cmd == "status":
            self.tui.add_message(
                f"Targets:{self.tm.count()}  "
                f"Missiles:{len(self.weapons.missiles)}  "
                f"ARMs:{len(self.weapons.arms)}  "
                f"Chaff:{len(self.ew.chaff_bundles)}  "
                f"Radar:{self.damage.state}  "
                f"SAM:{self.weapons.selected_variant.name}"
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
        for _ in range(count):
            mid = self.weapons.launch(tid, (0.0, 0.0, 0.0), variant_name)
            variant = self.weapons.missiles[mid].variant
            self.tui.add_message(
                f"FOX! {variant.display_name} MSL-{mid} -> TGT {tid}  "
                f"PITBULL@{variant.pitbull_range_m / 1000.0:.0f}km"
            )

    def _run_scenario(self, name: str):
        tbl = {
            "soviet-raid": (self.scenario.soviet_strike_package, (8,)),
            "sead": (self.scenario.sead_attack, ()),
            "stealth-raid": (self.scenario.stealth_raid, ()),
            "package": (self.scenario.strike_package, ()),
            "wild-weasel": (self.scenario.wild_weasel, ()),
        }
        if name not in tbl:
            self.tui.add_message("Scenarios: " + "  ".join(tbl.keys()))
            return
        fn, fn_args = tbl[name]
        ts = fn(*fn_args)
        self.tui.add_message(f"SCENARIO [{name.upper()}] — {len(ts)} aircraft inbound")

    def run_curses(self, stdscr):
        import traceback

        try:
            self.tui.init_curses(stdscr)
            self.running = True
            self.tui.add_message("AN/FPS-20 + AN/MPQ-46 SAM Battery online")
            self.tui.add_message("Type 'help' for commands")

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

                self.tui.render(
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
                )
                time.sleep(0.02)

        except Exception:
            with open("crash.log", "w") as f:
                f.write(traceback.format_exc())
            raise
