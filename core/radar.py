from dataclasses import dataclass
from typing import Optional, List, Dict
import numpy as np

from .transmitter import Transmitter
from .receiver import Receiver
from .antenna import Antenna


@dataclass
class RadarHit:
    range_m: float
    azimuth_deg: float
    elevation_deg: float
    snr_db: float
    timestamp: float
    target_id: Optional[int] = None
    amplitude: float = 0.0


@dataclass
class Radar:
    name: str
    transmitter: Transmitter
    receiver: Receiver
    antenna: Antenna
    location_lat: float = 0.0
    location_lon: float = 0.0
    location_alt_m: float = 0.0
    losses_db: float = 3.0
    current_azimuth_deg: float = 0.0
    current_time: float = 0.0

    def __post_init__(self):
        self.wavelength_m = self.transmitter.wavelength_m
        self.hits: List[RadarHit] = []
        self.tracks: Dict[int, List[RadarHit]] = {}

    def update_sweep(self, dt_sec: float):
        rotation_amount = self.antenna.rotation_rate_deg_per_sec * dt_sec
        self.current_azimuth_deg = (self.current_azimuth_deg + rotation_amount) % 360.0
        self.current_time += dt_sec

    def set_frequency(self, freq_hz: float):
        self.transmitter.frequency_hz = freq_hz
        self.transmitter.wavelength_m = 299792458.0 / freq_hz
        self.wavelength_m = self.transmitter.wavelength_m

    def set_peak_power(self, power_w: float):
        self.transmitter.peak_power_w = power_w
        self.transmitter.average_power_w = power_w * self.transmitter.duty_cycle

    def radar_equation_received_power(
        self, target_rcs_m2: float, range_m: float, antenna_gain_linear: float = None
    ) -> float:
        if antenna_gain_linear is None:
            antenna_gain_linear = self.antenna.gain_linear

        # Guard R→0 so R^4 does not explode; 1 m is far below any instrumented bin
        range_m = max(float(range_m), 1.0)
        losses_linear = 10 ** (self.losses_db / 10.0)

        numerator = (
            self.transmitter.peak_power_w
            * (antenna_gain_linear**2)
            * (self.wavelength_m**2)
            * max(float(target_rcs_m2), 0.0)
        )

        denominator = ((4 * np.pi) ** 3) * (range_m**4) * losses_linear

        return numerator / denominator

    def calculate_snr(self, received_power_w: float) -> float:
        noise_power = self.receiver.noise_power_w
        if noise_power <= 0.0 or received_power_w <= 0.0:
            return -100.0
        return 10 * np.log10(received_power_w / noise_power)

    def max_detection_range(
        self, target_rcs_m2: float, required_snr_db: float = 13.0
    ) -> float:
        required_snr_linear = 10 ** (required_snr_db / 10.0)
        losses_linear = 10 ** (self.losses_db / 10.0)

        numerator = (
            self.transmitter.peak_power_w
            * (self.antenna.gain_linear**2)
            * (self.wavelength_m**2)
            * target_rcs_m2
        )

        denominator = (
            ((4 * np.pi) ** 3)
            * self.receiver.noise_power_w
            * required_snr_linear
            * losses_linear
        )

        range_m = (numerator / denominator) ** 0.25
        return range_m

    def can_detect(
        self,
        target_rcs_m2: float,
        range_m: float,
        azimuth_offset_deg: float,
        elevation_deg: float = 0.0,
        detection_threshold_db: float = 13.0,
    ) -> tuple:
        in_beam, gain = self.antenna.beam_intersects_target(
            self.current_azimuth_deg,
            self.current_azimuth_deg + azimuth_offset_deg,
            elevation_deg,
        )

        if not in_beam:
            return False, 0.0, 0.0, 0.0

        received_power = self.radar_equation_received_power(
            target_rcs_m2, range_m, gain
        )
        snr_db = self.calculate_snr(received_power)

        detected = snr_db >= detection_threshold_db
        return detected, snr_db, received_power, gain

    def horizon_range_m(self, target_alt_m: float) -> float:
        """4/3-Earth geometric radio horizon (meters); delegates to physics."""
        from physics.propagation import horizon_range_m as _horizon_range_m

        return _horizon_range_m(self.location_alt_m, target_alt_m)

    @classmethod
    def fps20_gci(cls) -> "Radar":
        return cls(
            name="AN/FPS-20 Search Radar",
            transmitter=Transmitter.fps20_search(),
            receiver=Receiver.typical_search_radar(bandwidth_hz=1e6),
            antenna=Antenna.fps20_parabolic(),
            losses_db=4.0,
        )

    @classmethod
    def type84_uk(cls) -> "Radar":
        return cls(
            name="Type 84 Search Radar",
            transmitter=Transmitter.type84_search(),
            receiver=Receiver.typical_search_radar(bandwidth_hz=800e3),
            antenna=Antenna.type84_search(),
            losses_db=4.5,
        )

    @classmethod
    def fps6_height_finder(cls) -> "Radar":
        return cls(
            name="AN/FPS-6 Height Finder",
            transmitter=Transmitter.fps6_height_finder(),
            receiver=Receiver.high_performance(bandwidth_hz=500e3),
            antenna=Antenna.fps6_height_finder(),
            losses_db=3.0,
        )
