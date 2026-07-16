from typing import Optional
import math
import random

from .transmitter import Transmitter
from .receiver import Receiver
from .antenna import Antenna
from .constants import bearing_to_xy
from physics.weather import WeatherManager

# FCR slew rate (degrees per second) — realistic for a phased array / servo
FCR_SLEW_RATE_DEG_S = 120.0

# How many consecutive frames below threshold before quality starts dropping
GRACE_FRAMES = 5
FCR_MIN_ELEVATION_DEG = -2.0
FCR_MAX_ELEVATION_DEG = 65.0
FCR_ACQUISITION_THRESHOLD_DB = 6.0  # slightly more forgiving acquisition

# CW processing: narrow Doppler/IF bandwidth (Hz) vs search-radar pulse IF
FCR_CW_BANDWIDTH_HZ = 100e3

# Low-elevation multipath: full penalty at/below LO, none above HI
FCR_MULTIPATH_EL_LO_DEG = 1.0
FCR_MULTIPATH_EL_HI_DEG = 8.0
FCR_MULTIPATH_MAX_DB = 6.0  # was 10 — low-alt locks were near-impossible

# Smooth Doppler notch (zero-radial / beaming vulnerability)
FCR_NOTCH_DEPTH_DB = 15.0
FCR_NOTCH_V0_MS = 12.0  # characteristic half-width (m/s)

# Angle glint: σ_deg ≈ scale / SNR_linear (clipped)
FCR_GLINT_SCALE_DEG = 0.35
FCR_GLINT_MAX_DEG = 0.6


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

    @staticmethod
    def multipath_penalty_db(elevation_deg: float) -> float:
        """Ground multipath SNR loss at low elevation (smooth taper)."""
        el = elevation_deg
        if el >= FCR_MULTIPATH_EL_HI_DEG:
            return 0.0
        if el <= FCR_MULTIPATH_EL_LO_DEG:
            return FCR_MULTIPATH_MAX_DB
        # Quadratic fade from LO→HI so the floor is soft, not a cliff
        t = (FCR_MULTIPATH_EL_HI_DEG - el) / (
            FCR_MULTIPATH_EL_HI_DEG - FCR_MULTIPATH_EL_LO_DEG
        )
        return FCR_MULTIPATH_MAX_DB * (t * t)

    @staticmethod
    def doppler_notch_penalty_db(radial_vel_ms: float) -> float:
        """
        Smooth CW Doppler notch vs zero-radial (beaming) targets.

        Lorentzian profile: full depth at v=0, falling as 1/(1+(v/v0)^2).
        Gentler than search-radar MTI; continuous (no step edges).
        """
        v = abs(radial_vel_ms)
        return FCR_NOTCH_DEPTH_DB / (1.0 + (v / FCR_NOTCH_V0_MS) ** 2)

    @staticmethod
    def glint_sigma_deg(snr_db: float) -> float:
        """Angle-glint RMS (deg) ≈ scale / SNR_linear, clipped."""
        snr_lin = 10 ** (snr_db / 10.0)
        return min(FCR_GLINT_MAX_DEG, FCR_GLINT_SCALE_DEG / max(snr_lin, 1.0))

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
        target_x, target_y = bearing_to_xy(rng_m, az_deg)
        att_db = weather.calculate_attenuation_db(
            0, 0, 0, target_x, target_y, target_pos["altitude_m"], self.transmitter.frequency_hz
        )
        snr_db -= att_db
        snr_db -= self.multipath_penalty_db(el_deg)

        if snr_db < FCR_ACQUISITION_THRESHOLD_DB:
            return False, f"insufficient FCR SNR ({snr_db:.1f} dB)", snr_db

        return True, "FCR acquisition gate clear", snr_db

    def estimate_snr_db(self, target_pos: dict, target_rcs_m2: float) -> float:
        """
        CW illuminator radar equation.

        Noise uses the receiver's CW processing bandwidth (narrow Doppler/IF
        channel), not a search-radar pulse IF width.
        """
        rng_m = max(target_pos["range_m"], 1.0)
        gain_linear = self.antenna.gain_linear
        losses_linear = 10 ** (self.losses_db / 10.0)
        # Continuous-wave: peak_power_w is treated as steady illuminator power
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

    def _lock_quality_rate(self, snr_db: float) -> float:
        """
        Continuous lock-quality rate (1/s) vs SNR.

        Positive = build lock, negative = decay. Marginal band uses grace
        before decay is applied by the caller.
        """
        if snr_db >= 18.0:
            return 0.40
        if snr_db >= 10.0:
            # Linear ramp 0.20 → 0.40 between 10 and 18 dB
            return 0.20 + 0.20 * (snr_db - 10.0) / 8.0
        if snr_db >= 4.0:
            # Marginal: hold near zero; slight decay after grace
            return -0.04 * (1.0 - (snr_db - 4.0) / 6.0)
        # Poor: decay scales with how far below 4 dB
        return -0.12 - 0.06 * min(4.0 - snr_db, 8.0) / 8.0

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

        # ── α–β filter: predict ───────────────────────────────
        alpha = 0.7  # position gain
        beta = 0.15  # velocity gain
        dt = max(dt_sec, 1e-6)

        az_pred = self._az_filtered + self._az_rate * dt
        el_pred = self._el_filtered + self._el_rate * dt

        # ── SNR chain ─────────────────────────────────────────
        snr_db = self.estimate_snr_db(target_pos, target_rcs_m2)
        target_x, target_y = bearing_to_xy(rng_m, az_true)
        target_z = target_pos["altitude_m"]
        att_db = weather.calculate_attenuation_db(
            0, 0, 0, target_x, target_y, target_z, self.transmitter.frequency_hz
        )
        snr_db -= att_db

        # Low-el multipath (before notch / boresight so lock_snr includes it)
        snr_db -= self.multipath_penalty_db(el_true)

        # Smooth CW Doppler notch (beaming / near-zero radial)
        snr_db -= self.doppler_notch_penalty_db(target_radial_vel_ms)

        # Off-boresight antenna gain reduction (use current boresight)
        az_err = abs(((az_true - self.current_azimuth_deg + 180) % 360) - 180)
        el_err = abs(el_true - self.current_elevation_deg)
        az_gain_db = -12.0 * (az_err / self.antenna.beamwidth_az_deg) ** 2
        el_gain_db = -12.0 * (el_err / self.antenna.beamwidth_el_deg) ** 2
        snr_db += az_gain_db + el_gain_db

        self.lock_snr_db = snr_db

        # ── Angle glint (σ ∝ 1/SNR) on measured angles ───────
        sig = self.glint_sigma_deg(snr_db)
        az_meas = az_true + random.gauss(0.0, sig)
        el_meas = el_true + random.gauss(0.0, sig)

        # ── α–β correct with glinted measurements ─────────────
        az_resid = ((az_meas - az_pred + 180) % 360) - 180
        el_resid = el_meas - el_pred

        self._az_filtered = az_pred + alpha * az_resid
        self._el_filtered = el_pred + alpha * el_resid
        self._az_rate += (beta / dt) * az_resid
        self._el_rate += (beta / dt) * el_resid

        # Slew antenna toward filtered estimate
        self._slew_toward(self._az_filtered, self._el_filtered, dt)

        # ── Lock quality update (continuous vs SNR) ───────────
        # Only start decaying after GRACE_FRAMES consecutive poor frames,
        # which prevents single-pulse scintillation dips breaking the track.
        rate = self._lock_quality_rate(snr_db)
        if rate >= 0.0:
            self._poor_snr_frames = 0
            self.lock_quality = min(1.0, self.lock_quality + rate * dt)
            # Keep antenna on target while SNR is healthy
            if snr_db > 10.0:
                self.slew_to(az_true, el_true)
        else:
            self._poor_snr_frames += 1
            if self._poor_snr_frames > GRACE_FRAMES:
                self.lock_quality += rate * dt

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
        # Narrow CW processing BW (100 kHz) vs ~1 MHz search IF; ~180–210 NM
        # on a 1 m² target at 10 dB SNR (free-space, no multipath/notch).
        return cls(
            name="AN/MPQ-46 HPIR",
            transmitter=Transmitter(
                peak_power_w=4_000e3,
                pulse_width_us=10.0,
                prf_hz=2000.0,
                frequency_hz=10e9,  # X-band, λ = 3 cm
            ),
            receiver=Receiver.high_performance(bandwidth_hz=FCR_CW_BANDWIDTH_HZ),
            antenna=Antenna(
                gain_db=42.0,  # high-gain pencil beam
                beamwidth_az_deg=1.5,
                beamwidth_el_deg=1.5,
                tilt_deg=0.0,
                rotation_rpm=0.0,
            ),
        )
