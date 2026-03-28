from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Receiver:
    noise_figure_db: float
    bandwidth_hz: float
    if_gain_db: float
    noise_temp_k: float = 290.0

    def __post_init__(self):
        self.noise_figure_linear = 10 ** (self.noise_figure_db / 10.0)
        self.noise_power_w = (
            1.380649e-23
            * self.noise_temp_k
            * self.bandwidth_hz
            * self.noise_figure_linear
        )
        self.noise_power_dbm = 10 * np.log10(self.noise_power_w * 1000)

    def noise_power_at_range(
        self, range_m: float, stc_db: float = 0.0, agc_db: float = 0.0
    ) -> float:
        return self.noise_power_w

    @classmethod
    def typical_search_radar(cls, bandwidth_hz: float = 1e6) -> "Receiver":
        return cls(noise_figure_db=4.0, bandwidth_hz=bandwidth_hz, if_gain_db=80.0)

    @classmethod
    def high_performance(cls, bandwidth_hz: float = 500e3) -> "Receiver":
        return cls(noise_figure_db=2.0, bandwidth_hz=bandwidth_hz, if_gain_db=90.0)
