from typing import Optional
import math

from .transmitter import Transmitter
from .receiver import Receiver
from .antenna import Antenna
from physics.weather import WeatherManager

# FCR slew rate (degrees per second) — realistic for a phased array / servo
FCR_SLEW_RATE_DEG_S = 120.0

# How many consecutive frames below threshold before quality starts dropping
GRACE_FRAMES = 5
FCR_MIN_ELEVATION_DEG = -2.0
FCR_MAX_ELEVATION_DEG = 65.0
FCR_ACQUISITION_THRESHOLD_DB = 8.0


class TrackingRadar:
    def __init__(
        self, name: str, transmitter: Transmitter, receiver: Receiver, antenna: Antenna
    ):
        self.name = name
        self.transmitter = transmitter
        self.receiver = receiver
        self.antenna = antenna
        self.wavelength_m = transmitter.wavelength_m

        self.losses_db = 5.0
        self.current_azimuth_deg = 0.0
        self.current_elevation_deg = 0.0
        self.tracking_target_id: Optional[int] = None
        self.lock_quality: float = 0.0  # 0.0 – 1.0
        self.lock_snr_db: float = 0.0

        # α–β tracking filter state
        self._az_filtered: float = 0.0
        self._el_filtered: float = 0.0
        self._az_rate: float = 0.0  # deg/s
        self._el_rate: float = 0.0
        self._poor_snr_frames: int = 0  # grace counter before quality decays
        # Note: FCR is a CW illuminator — no MTI pulse cancellation processor needed

    # ── Slewing ───────────────────────────────────────────────
    def _slew_toward(self, az_deg: float, el_deg: float, dt: float):
        """Move antenna toward (az, el) at finite slew rate."""
        max_step = FCR_SLEW_RATE_DEG_S * dt

        az_err = ((az_deg - self.current_azimuth_deg + 180) % 360) - 180
        el_err = el_deg - self.current_elevation_deg

        self.current_azimuth_deg = (
            self.current_azimuth_deg + math.copysign(min(abs(az_err), max_step), az_err)
        ) % 360.0
        self.current_elevation_deg += math.copysign(min(abs(el_err), max_step), el_err)

    def slew_to(self, azimuth_deg: float, elevation_deg: float):
        """Instant slew — used only for initial acquisition."""
        self.current_azimuth_deg = azimuth_deg % 360.0
        self.current_elevation_deg = elevation_deg

    def attempt_lock(self, target_id: int, az: float, el: float):
        self.slew_to(az, el)
        self.tracking_target_id = target_id
        self.lock_quality = 0.3  # start in acquisition phase
        self._az_filtered = az
        self._el_filtered = el
        self._az_rate = 0.0
        self._el_rate = 0.0
        self._poor_snr_frames = 0

    def break_lock(self):
        self.tracking_target_id = None
        self.lock_quality = 0.0
        self.lock_snr_db = 0.0
        self._poor_snr_frames = 0

    def tracker_state(self) -> dict:
        """Return α-β filter internals for diagnostics / display."""
        return {
            "az_filtered_deg": self._az_filtered,
            "el_filtered_deg": self._el_filtered,
            "az_rate_deg_s": self._az_rate,
            "el_rate_deg_s": self._el_rate,
            "poor_snr_frames": self._poor_snr_frames,
        }

    def acquisition_status(
        self,
        target_pos: dict,
        target_rcs_m2: float,
        weather: WeatherManager,
    ) -> tuple[bool, str, float]:
        rng_m = target_pos["range_m"]
        az_deg = target_pos["bearing_deg"]
        el_deg = target_pos["elevation_deg"]

        if not FCR_MIN_ELEVATION_DEG <= el_deg <= FCR_MAX_ELEVATION_DEG:
            return False, f"outside elevation limits ({el_deg:.1f} deg)", -99.0

        max_range_m = self.max_track_range_m(target_rcs_m2, FCR_ACQUISITION_THRESHOLD_DB)
        if rng_m > max_range_m:
            return False, f"outside FCR range ({rng_m / 1852.0:.0f} NM)", -99.0

        snr_db = self.estimate_snr_db(target_pos, target_rcs_m2)
        target_x = rng_m * math.sin(math.radians(az_deg))
        target_y = rng_m * math.cos(math.radians(az_deg))
        att_db = weather.calculate_attenuation_db(
            0, 0, 0, target_x, target_y, target_pos["altitude_m"], self.transmitter.frequency_hz
        )
        snr_db -= att_db

        if snr_db < FCR_ACQUISITION_THRESHOLD_DB:
            return False, f"insufficient FCR SNR ({snr_db:.1f} dB)", snr_db

        return True, "FCR acquisition gate clear", snr_db

    def estimate_snr_db(self, target_pos: dict, target_rcs_m2: float) -> float:
        rng_m = max(target_pos["range_m"], 1.0)
        gain_linear = self.antenna.gain_linear
        losses_linear = 10 ** (self.losses_db / 10.0)
        numerator = (
            self.transmitter.peak_power_w
            * (gain_linear**2)
            * (self.wavelength_m**2)
            * target_rcs_m2
        )
        denominator = ((4 * math.pi) ** 3) * (rng_m**4) * losses_linear
        received_power_w = numerator / denominator
        noise_power_w = self.receiver.noise_power_w
        if received_power_w <= 0 or noise_power_w <= 0:
            return -99.0
        return 10 * math.log10(received_power_w / noise_power_w)

    # ── Main tracking update ──────────────────────────────────
    def update_track(
        self,
        dt_sec: float,
        target_pos: dict,
        target_rcs_m2: float,
        target_radial_vel_ms: float,
        weather: WeatherManager,
    ):
        if self.tracking_target_id is None:
            return

        rng_m = target_pos["range_m"]
        az_true = target_pos["bearing_deg"]
        el_true = target_pos["elevation_deg"]

        # ── α–β filter: predict then correct ─────────────────
        alpha = 0.7  # position gain
        beta = 0.15  # velocity gain
        dt = max(dt_sec, 1e-6)

        az_pred = self._az_filtered + self._az_rate * dt
        el_pred = self._el_filtered + self._el_rate * dt

        az_resid = ((az_true - az_pred + 180) % 360) - 180
        el_resid = el_true - el_pred

        self._az_filtered = az_pred + alpha * az_resid
        self._el_filtered = el_pred + alpha * el_resid
        self._az_rate += (beta / dt) * az_resid
        self._el_rate += (beta / dt) * el_resid

        # Slew antenna toward filtered estimate
        self._slew_toward(self._az_filtered, self._el_filtered, dt)

        # Angular error between antenna boresight and target
        az_err = abs(((az_true - self.current_azimuth_deg + 180) % 360) - 180)
        el_err = abs(el_true - self.current_elevation_deg)

        snr_db = self.estimate_snr_db(target_pos, target_rcs_m2)
        target_x = rng_m * math.sin(math.radians(az_true))
        target_y = rng_m * math.cos(math.radians(az_true))
        target_z = target_pos["altitude_m"]
        att_db = weather.calculate_attenuation_db(
            0, 0, 0, target_x, target_y, target_z, self.transmitter.frequency_hz
        )
        snr_db -= att_db

        # ── Doppler notch (FCR-specific) ──────────────────────
        # The FCR is a CW illuminator — it does NOT use pulse MTI cancellation.
        # Instead, it tracks via Doppler. The notch vulnerability applies when
        # target radial velocity is near zero (target beaming / notching).
        # Penalty is gentler than the search radar's full MTI notch.
        if abs(target_radial_vel_ms) < 15.0:
            # Target is nearly beam-on — very low Doppler, hard to separate from clutter
            snr_db -= 15.0
        elif abs(target_radial_vel_ms) < 30.0:
            snr_db -= 6.0  # partial notch

        # Off-boresight antenna gain reduction
        az_gain_db = -12.0 * (az_err / self.antenna.beamwidth_az_deg) ** 2
        el_gain_db = -12.0 * (el_err / self.antenna.beamwidth_el_deg) ** 2
        snr_db += az_gain_db + el_gain_db

        self.lock_snr_db = snr_db

        # ── Lock quality update ────────────────────────────────
        # Only start decaying after GRACE_FRAMES consecutive poor frames,
        # which prevents single-pulse scintillation dips breaking the track.
        if snr_db > 10.0:
            self._poor_snr_frames = 0
            rate = 0.4 if snr_db > 18.0 else 0.25
            self.lock_quality = min(1.0, self.lock_quality + rate * dt)
            # Keep antenna perfectly on target while SNR is healthy
            self.slew_to(az_true, el_true)
        elif snr_db > 4.0:
            # Marginal — hold quality but don't improve
            self._poor_snr_frames += 1
            if self._poor_snr_frames > GRACE_FRAMES:
                self.lock_quality -= 0.04 * dt
        else:
            # Very poor SNR
            self._poor_snr_frames += 1
            if self._poor_snr_frames > GRACE_FRAMES:
                self.lock_quality -= 0.12 * dt

        # Hard limit
        self.lock_quality = max(0.0, min(1.0, self.lock_quality))

        if self.lock_quality <= 0.0:
            self.break_lock()

    def max_track_range_m(
        self, target_rcs_m2: float, snr_threshold_db: float = 10.0
    ) -> float:
        """Return the maximum tracking range for a given RCS and SNR threshold."""
        gain_linear = self.antenna.gain_linear
        losses_linear = 10 ** (self.losses_db / 10.0)
        snr_thresh_linear = 10 ** (snr_threshold_db / 10.0)
        numerator = (
            self.transmitter.peak_power_w
            * gain_linear**2
            * self.wavelength_m**2
            * target_rcs_m2
        )
        denominator = (
            (4 * math.pi) ** 3
            * self.receiver.noise_power_w
            * snr_thresh_linear
            * losses_linear
        )
        return (numerator / denominator) ** 0.25

    @classmethod
    def hawk_fcr(cls) -> "TrackingRadar":
        # AN/MPQ-46 HPIR — X-Band CW illuminator.
        # 4 MW peak power gives ~100 NM on a 1 m² target at 10 dB SNR threshold.
        return cls(
            name="AN/MPQ-46 HPIR",
            transmitter=Transmitter(
                peak_power_w=4_000e3,
                pulse_width_us=10.0,
                prf_hz=2000.0,
                frequency_hz=10e9,  # X-band, λ = 3 cm
            ),
            receiver=Receiver.high_performance(bandwidth_hz=1e6),
            antenna=Antenna(
                gain_db=42.0,  # high-gain pencil beam
                beamwidth_az_deg=1.5,
                beamwidth_el_deg=1.5,
                tilt_deg=0.0,
                rotation_rpm=0.0,
            ),
        )
