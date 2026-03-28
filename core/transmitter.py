from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Transmitter:
    peak_power_w: float
    pulse_width_us: float
    prf_hz: float
    frequency_hz: float
    duty_cycle: float = 0.0
    average_power_w: float = 0.0

    def __post_init__(self):
        self.duty_cycle = (self.pulse_width_us * 1e-6) * self.prf_hz
        self.average_power_w = self.peak_power_w * self.duty_cycle
        self.wavelength_m = 299792458.0 / self.frequency_hz
        self.pulse_width_s = self.pulse_width_us * 1e-6

    @property
    def pulse_repetition_interval_s(self) -> float:
        return 1.0 / self.prf_hz

    @property
    def unambiguous_range_m(self) -> float:
        return (299792458.0 * self.pulse_repetition_interval_s) / 2.0

    @property
    def unambiguous_velocity_ms(self) -> float:
        return (299792458.0 * self.prf_hz) / (4.0 * self.frequency_hz)

    @classmethod
    def fps20_search(cls) -> "Transmitter":
        return cls(
            peak_power_w=2e6, pulse_width_us=500.0, prf_hz=360.0, frequency_hz=1.3e9
        )

    @classmethod
    def type84_search(cls) -> "Transmitter":
        return cls(
            peak_power_w=2.5e6, pulse_width_us=400.0, prf_hz=400.0, frequency_hz=1.3e9
        )

    @classmethod
    def fps6_height_finder(cls) -> "Transmitter":
        return cls(
            peak_power_w=1.5e6, pulse_width_us=200.0, prf_hz=500.0, frequency_hz=2.8e9
        )

    @classmethod
    def sps49_shipboard(cls) -> "Transmitter":
        return cls(
            peak_power_w=1.0e6, pulse_width_us=100.0, prf_hz=1000.0, frequency_hz=0.9e9
        )
