"""
Electronic Warfare module.
Handles chaff decoys, noise jammers, and anti-radiation missile (ARM) seekers.
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional

SPEED_OF_LIGHT = 299792458.0
BOLTZMANN_K = 1.380649e-23


@dataclass
class ChaffBundle:
    """A single chaff deployment – large ephemeral RCS blob, zero radial velocity."""

    id: int
    x_m: float
    y_m: float
    z_m: float
    rcs_m2: float = 800.0  # peak RCS immediately after deployment
    age_sec: float = 0.0
    lifetime_sec: float = 45.0  # fades to 0 over this period
    # chaff drifts with wind (slow)
    vx_ms: float = field(default_factory=lambda: random.uniform(-5, 5))
    vy_ms: float = field(default_factory=lambda: random.uniform(-5, 5))
    vz_ms: float = -0.5  # slowly descends

    def update(self, dt: float):
        self.age_sec += dt
        self.x_m += self.vx_ms * dt
        self.y_m += self.vy_ms * dt
        self.z_m = max(0, self.z_m + self.vz_ms * dt)

    @property
    def current_rcs_m2(self) -> float:
        """RCS decays linearly to zero over its lifetime."""
        fade = max(0.0, 1.0 - self.age_sec / self.lifetime_sec)
        return self.rcs_m2 * fade

    @property
    def is_expired(self) -> bool:
        return self.age_sec >= self.lifetime_sec


@dataclass
class NoiseJammer:
    """
    A noise jammer carried by a target aircraft.
    Raises the effective noise floor seen at any radar within its beam.
    """

    power_w: float = 5000.0  # Effective Radiated Power (ERP)
    gain_db: float = 30.0  # Jammer antenna gain
    bandwidth_hz: float = 500e6  # Jamming bandwidth (covers whole band)
    active: bool = False

    @property
    def erp_w(self) -> float:
        return self.power_w * (10 ** (self.gain_db / 10.0))

    def jamming_noise_watts(
        self, range_m: float, radar_bandwidth_hz: float, freq_hz: float
    ) -> float:
        """
        Compute the jamming power delivered to a victim radar receiver.
        Uses one-way path loss (jammer → radar).
        """
        if not self.active or range_m < 1.0:
            return 0.0
        wavelength_m = SPEED_OF_LIGHT / freq_hz
        path_loss = (4 * math.pi * range_m / wavelength_m) ** 2
        # Receive antenna gain assumed isotropic (~0 dBi) for simplicity
        received_j_w = self.erp_w / path_loss
        # Scale by bandwidth overlap ratio
        bw_ratio = min(1.0, radar_bandwidth_hz / self.bandwidth_hz)
        return received_j_w * bw_ratio

    def jsn_ratio_db(
        self,
        range_m: float,
        radar_noise_w: float,
        radar_bandwidth_hz: float,
        freq_hz: float,
    ) -> float:
        """Jamming-to-noise ratio at victim radar, in dB."""
        j_w = self.jamming_noise_watts(range_m, radar_bandwidth_hz, freq_hz)
        if j_w <= 0 or radar_noise_w <= 0:
            return -99.0
        return 10 * math.log10(j_w / radar_noise_w)


class EWManager:
    """Manages all active chaff bundles and computes aggregate jamming."""

    def __init__(self):
        self.chaff_bundles: Dict[int, ChaffBundle] = {}
        self._next_chaff_id = 1

    def deploy_chaff(self, x: float, y: float, z: float, count: int = 3):
        for _ in range(count):
            # Each bundle slightly offset
            cb = ChaffBundle(
                id=self._next_chaff_id,
                x_m=x + random.uniform(-200, 200),
                y_m=y + random.uniform(-200, 200),
                z_m=z + random.uniform(-100, 100),
            )
            self.chaff_bundles[self._next_chaff_id] = cb
            self._next_chaff_id += 1

    def update(self, dt: float):
        to_remove = [cid for cid, cb in self.chaff_bundles.items() if cb.is_expired]
        for cid in to_remove:
            del self.chaff_bundles[cid]
        for cb in self.chaff_bundles.values():
            cb.update(dt)

    def get_chaff_for_ppi(self) -> List[Dict]:
        """Return chaff positions for PPI scope rendering."""
        out = []
        for cb in self.chaff_bundles.values():
            rng = math.sqrt(cb.x_m**2 + cb.y_m**2)
            brg = math.degrees(math.atan2(cb.x_m, cb.y_m)) % 360
            out.append(
                {
                    "range_m": rng,
                    "bearing_deg": brg,
                    "altitude_m": cb.z_m,
                    "rcs_m2": cb.current_rcs_m2,
                    "id": cb.id,
                }
            )
        return out

    def total_jamming_snr_penalty_db(
        self,
        jammers: List[NoiseJammer],
        jammer_positions: List[tuple],
        radar_x: float,
        radar_y: float,
        radar_noise_w: float,
        radar_bandwidth_hz: float,
        freq_hz: float,
    ) -> float:
        """
        Sum jamming from all active jammers.
        Returns additional dB of noise that should be SUBTRACTED from target SNR.
        """
        total_j_w = 0.0
        for jammer, (jx, jy, jz) in zip(jammers, jammer_positions):
            rng = math.sqrt((jx - radar_x) ** 2 + (jy - radar_y) ** 2)
            total_j_w += jammer.jamming_noise_watts(rng, radar_bandwidth_hz, freq_hz)
        if total_j_w <= 0 or radar_noise_w <= 0:
            return 0.0
        jnr = total_j_w / radar_noise_w
        return 10 * math.log10(1.0 + jnr)  # effective SNR degradation
