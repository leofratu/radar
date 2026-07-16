from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class Antenna:
    gain_db: float
    beamwidth_az_deg: float
    beamwidth_el_deg: float
    tilt_deg: float = 0.0
    rotation_rpm: float = 6.0

    def __post_init__(self):
        self.gain_linear = 10 ** (self.gain_db / 10.0)
        self.rotation_rate_deg_per_sec = self.rotation_rpm * 6.0
        self.sweep_period_sec = (
            60.0 / self.rotation_rpm if self.rotation_rpm > 0 else 0.0
        )
    def gain_at_angle(
        self, angle_off_boresight_deg: float, elevation_angle_deg: float = 0.0
    ) -> float:
        azimuth_factor = np.exp(
            -2.776 * (angle_off_boresight_deg / self.beamwidth_az_deg) ** 2
        )
        el_factor = np.exp(
            -2.776
            * ((elevation_angle_deg - self.tilt_deg) / self.beamwidth_el_deg) ** 2
        )
        return self.gain_linear * azimuth_factor * el_factor

    def gain_at_angle_db(
        self, angle_off_boresight_deg: float, elevation_angle_deg: float = 0.0
    ) -> float:
        return 10 * np.log10(
            self.gain_at_angle(angle_off_boresight_deg, elevation_angle_deg)
        )

    def side_lobe_level_db(self, angle_deg: float) -> float:
        if abs(angle_deg) < self.beamwidth_az_deg:
            return 0.0
        return -13.0 - 20 * np.log10(abs(angle_deg) / self.beamwidth_az_deg)

    def pattern(self, angles_deg: np.ndarray) -> np.ndarray:
        return np.array([self.gain_at_angle(a) for a in angles_deg])

    def beam_intersects_target(
        self, antenna_az_deg: float, target_az_deg: float, target_el_deg: float = 0.0
    ) -> Tuple[bool, float]:
        """Half-power beam gate + Gaussian mainlobe gain (consistent pattern).

        gain_at_angle expects absolute elevation (applies tilt internally);
        do not pre-subtract tilt or the pattern peaks off-boresight.
        """
        az_diff = self._angle_difference(antenna_az_deg, target_az_deg)
        el_off = abs(target_el_deg - self.tilt_deg)
        az_in_beam = az_diff <= self.beamwidth_az_deg / 2.0
        el_in_beam = el_off <= self.beamwidth_el_deg / 2.0

        if az_in_beam and el_in_beam:
            # Pass absolute elevation so gain_at_angle applies tilt once
            gain = self.gain_at_angle(az_diff, target_el_deg)
            return True, gain
        return False, 0.0

    def _angle_difference(self, angle1_deg: float, angle2_deg: float) -> float:
        diff = (angle1_deg - angle2_deg) % 360.0
        if diff > 180.0:
            diff = 360.0 - diff
        return abs(diff)

    @classmethod
    def fps20_parabolic(cls) -> "Antenna":
        # AN/FPS-20 is a 2D search radar with a cosecant-squared fan beam.
        # Azimuth beamwidth ~3°; elevation fan covers ~30° (0°–30°) to
        # illuminate all threat altitudes out to max instrumented range.
        # Tilt of 7° centres the fan on 0°–14° which covers low to high targets.
        return cls(
            gain_db=34.0,
            beamwidth_az_deg=3.0,
            beamwidth_el_deg=30.0,
            tilt_deg=7.0,
            rotation_rpm=6.0,
        )

    @classmethod
    def type84_search(cls) -> "Antenna":
        # UK Type 84 — also a 2D search radar with a fan beam
        return cls(
            gain_db=33.0,
            beamwidth_az_deg=3.5,
            beamwidth_el_deg=25.0,
            tilt_deg=6.0,
            rotation_rpm=5.0,
        )

    @classmethod
    def fps6_height_finder(cls) -> "Antenna":
        return cls(
            gain_db=37.0,
            beamwidth_az_deg=1.0,
            beamwidth_el_deg=0.5,
            rotation_rpm=0.0,
            tilt_deg=0.0,
        )

    @classmethod
    def sps49_shipboard(cls) -> "Antenna":
        return cls(
            gain_db=29.0, beamwidth_az_deg=5.0, beamwidth_el_deg=10.0, rotation_rpm=15.0
        )
