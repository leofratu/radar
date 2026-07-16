"""
Electronic Warfare module.
Handles chaff decoys, noise jammers, and anti-radiation missile (ARM) seekers.
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Dict

SPEED_OF_LIGHT = 299792458.0
BOLTZMANN_K = 1.380649e-23


@dataclass
class ChaffBundle:
    """A single chaff deployment – large ephemeral RCS blob, zero radial velocity."""

    id: int
    x_m: float
    y_m: float
    z_m: float
    rcs_m2: float = 800.0  # peak RCS after bloom
    age_sec: float = 0.0
    lifetime_sec: float = 45.0  # total life; bloom then decay to 0
    bloom_sec: float = 2.5  # time to reach peak RCS after deployment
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
        """
        RCS bloom then decay.

        Real chaff clouds expand after burst: RCS rises over ~bloom_sec to peak,
        then falls roughly linearly as dipoles disperse and fall out of band.
        """
        if self.age_sec >= self.lifetime_sec or self.lifetime_sec <= 0:
            return 0.0
        bloom = max(0.05, min(self.bloom_sec, self.lifetime_sec * 0.4))
        if self.age_sec < bloom:
            # Smooth rise (ease-out): starts low, reaches peak at bloom
            t = self.age_sec / bloom
            scale = t * t * (3.0 - 2.0 * t)  # smoothstep 0→1
            return self.rcs_m2 * scale
        # Linear decay from peak to zero over remaining life
        remain = self.lifetime_sec - bloom
        if remain <= 0:
            return 0.0
        fade = max(0.0, 1.0 - (self.age_sec - bloom) / remain)
        return self.rcs_m2 * fade

    @property
    def is_expired(self) -> bool:
        return self.age_sec >= self.lifetime_sec


@dataclass
class NoiseJammer:
    """
    Airborne noise jammer (self-protect / escort).

    power_w is treated as *transmitter* power; gain_db is the jammer antenna.
    Defaults are self-protect class (~kW ERP), not multi-MW stand-off pods —
    the old 30 dB gain on 5 kW made ~5 MW ERP and blanked the whole PPI.
    """

    power_w: float = 5000.0  # Transmitter power (W)
    gain_db: float = 10.0  # Jammer antenna gain (self-protect / escort)
    bandwidth_hz: float = 500e6  # Jamming bandwidth (covers whole band)
    active: bool = False

    @property
    def erp_w(self) -> float:
        return self.power_w * (10 ** (self.gain_db / 10.0))

    def jamming_noise_watts(
        self, range_m: float, radar_bandwidth_hz: float, freq_hz: float
    ) -> float:
        """
        Jamming power into a victim radar receiver (one-way R⁻² Friis).

        Victim receive aperture is modest (not full search-radar mainlobe gain)
        so a single aircraft cannot raise the global noise floor by 40+ dB.
        """
        if not self.active or range_m < 1.0:
            return 0.0
        wavelength_m = SPEED_OF_LIGHT / max(freq_hz, 1.0)
        # One-way free-space path loss ∝ R² (Friis)
        path_loss = (4 * math.pi * range_m / wavelength_m) ** 2
        # Victim antenna: ~0 dBi effective for noise-floor estimate (sidelobe /
        # omni assumption). Mainlobe coupling is applied by the caller via
        # sector weighting.
        received_j_w = self.erp_w / max(path_loss, 1.0)
        # Scale by bandwidth overlap ratio
        bw_ratio = min(1.0, radar_bandwidth_hz / max(self.bandwidth_hz, 1.0))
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

    def burn_through_range(
        self,
        target_rcs_m2: float,
        radar_power_w: float,
        radar_gain_db: float,
        freq_hz: float,
        radar_bandwidth_hz: float,
        required_sj_db: float = 0.0,
    ) -> float:
        """
        Self-screening noise jammer burn-through range.

        Echo ∝ R⁻⁴ (two-way); jamming ∝ R⁻² (one-way) → S/J ∝ R².
        With monostatic Gr cancelling and λ cancelling:

          R_bt = sqrt( (P_t G σ B_j) / (4π (S/J)_req P_j G_j B_r) )

        Returns range in metres (0 if inactive / invalid).
        freq_hz is accepted for API symmetry with jamming_noise_watts.
        """
        if not self.active or target_rcs_m2 <= 0 or radar_power_w <= 0:
            return 0.0
        _ = freq_hz  # λ cancels in the monostatic self-protect derivation
        g_r = 10 ** (radar_gain_db / 10.0)
        sj_req = 10 ** (required_sj_db / 10.0)
        b_r = max(radar_bandwidth_hz, 1.0)
        b_j = max(self.bandwidth_hz, 1.0)
        # R_bt² = P_t G σ B_j / (4π (S/J) P_j G_j B_r)
        numerator = radar_power_w * g_r * target_rcs_m2 * b_j
        denominator = 4.0 * math.pi * sj_req * self.erp_w * b_r
        if denominator <= 0 or numerator <= 0:
            return 0.0
        return math.sqrt(numerator / denominator)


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
