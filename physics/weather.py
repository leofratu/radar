import math
import random
from typing import List
from dataclasses import dataclass


# ITU-R P.838-3 style k, α for specific rain attenuation γ = k R^α (dB/km),
# horizontal polarization, one-way. Band midpoints used for lookup.
# Values approximate Table 1 (k_H, α_H) at representative band centres.
_RAIN_KA_BY_BAND = (
    # (freq_ghz_max, k, alpha)
    (1.5, 0.0000387, 0.912),   # L
    (3.0, 0.000138, 0.963),    # S low
    (4.0, 0.000650, 1.121),    # S / C low
    (6.0, 0.00175, 1.308),     # C
    (10.0, 0.0101, 1.276),     # X
    (15.0, 0.0367, 1.154),     # Ku
    (20.0, 0.0751, 1.099),     # K low
    (30.0, 0.187, 1.021),      # Ka
    (40.0, 0.350, 0.939),      # Q/V edge
)


def _rain_k_alpha(freq_ghz: float):
    """Return (k, alpha) for γ = k R^α [dB/km] at the given frequency."""
    f = max(0.5, freq_ghz)
    prev_f, prev_k, prev_a = 0.5, 0.00001, 0.9
    for f_hi, k, alpha in _RAIN_KA_BY_BAND:
        if f <= f_hi:
            if f_hi <= prev_f:
                return k, alpha
            # Log-frequency lerp between table points for smoother bands
            t = (math.log(f) - math.log(prev_f)) / (math.log(f_hi) - math.log(prev_f))
            t = max(0.0, min(1.0, t))
            k_i = prev_k * (k / prev_k) ** t if prev_k > 0 and k > 0 else k
            a_i = prev_a + t * (alpha - prev_a)
            return k_i, a_i
        prev_f, prev_k, prev_a = f_hi, k, alpha
    return prev_k, prev_a


@dataclass
class StormCell:
    id: int
    x_m: float
    y_m: float
    radius_m: float
    top_alt_m: float
    rain_rate_mm_hr: float
    vx_ms: float
    vy_ms: float

    def update(self, dt_sec: float):
        self.x_m += self.vx_ms * dt_sec
        self.y_m += self.vy_ms * dt_sec

    def is_point_inside(self, x: float, y: float, z: float) -> bool:
        if z < 0.0 or z > self.top_alt_m:
            return False
        dist_sq = (x - self.x_m) ** 2 + (y - self.y_m) ** 2
        return dist_sq <= self.radius_m**2

    def get_intersection_length(
        self, x1: float, y1: float, z1: float, x2: float, y2: float, z2: float
    ) -> float:
        """
        Length (m) of the 3D line segment inside this storm cylinder
        (circular footprint, flat top at top_alt_m, floor at z=0).
        Clips the path against the altitude slab, then against the circle.
        """
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1

        # Clip parametric t∈[0,1] to altitude slab 0 ≤ z ≤ top_alt_m
        t_lo, t_hi = 0.0, 1.0
        for z_plane, keep_below in ((self.top_alt_m, True), (0.0, False)):
            if abs(dz) < 1e-9:
                z_here = z1
                if keep_below and z_here > z_plane + 1e-9:
                    return 0.0
                if not keep_below and z_here < z_plane - 1e-9:
                    return 0.0
                continue
            t_hit = (z_plane - z1) / dz
            if keep_below:
                # need z(t) ≤ plane
                if dz > 0:
                    t_hi = min(t_hi, t_hit)
                else:
                    t_lo = max(t_lo, t_hit)
            else:
                # need z(t) ≥ plane
                if dz > 0:
                    t_lo = max(t_lo, t_hit)
                else:
                    t_hi = min(t_hi, t_hit)
            if t_lo >= t_hi:
                return 0.0

        # Sub-segment inside altitude slab, now intersect with cylinder in XY
        px1 = x1 + t_lo * dx
        py1 = y1 + t_lo * dy
        sdx = (t_hi - t_lo) * dx
        sdy = (t_hi - t_lo) * dy
        a = sdx * sdx + sdy * sdy
        seg_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        if a < 1e-6:
            # Near-vertical path: whole altitude-clipped segment is either in or out
            z_mid = z1 + 0.5 * (t_lo + t_hi) * dz
            if self.is_point_inside(px1, py1, z_mid):
                return abs(t_hi - t_lo) * seg_3d
            return 0.0

        b = 2.0 * (sdx * (px1 - self.x_m) + sdy * (py1 - self.y_m))
        c = (px1 - self.x_m) ** 2 + (py1 - self.y_m) ** 2 - self.radius_m**2
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return 0.0

        sqrt_d = math.sqrt(disc)
        u1 = (-b - sqrt_d) / (2.0 * a)
        u2 = (-b + sqrt_d) / (2.0 * a)
        u_enter = max(0.0, min(1.0, u1))
        u_exit = max(0.0, min(1.0, u2))
        if u_enter >= u_exit:
            return 0.0

        # u is param along altitude-clipped sub-segment; map to full-segment Δt
        dt = (u_exit - u_enter) * (t_hi - t_lo)
        if dt <= 0.0:
            return 0.0
        return dt * seg_3d


class WeatherManager:
    def __init__(self):
        self.storms: List[StormCell] = []
        self.next_id = 1

    def spawn_random_storm(self, max_range_m: float = 200 * 1852.0):
        # Spawn outside the immediate center, drifting generally east
        # North-referenced bearing (0=N, 90=E) — matches aircraft/FCR frame
        bearing_deg = random.uniform(0.0, 360.0)
        dist = random.uniform(50 * 1852.0, max_range_m)
        rad = math.radians(bearing_deg)
        x = dist * math.sin(rad)
        y = dist * math.cos(rad)

        radius = random.uniform(10, 40) * 1852.0
        top_alt = random.uniform(20000, 40000) * 0.3048
        rain_rate = random.uniform(5.0, 50.0)  # mm/hr

        # Drift speed 10-30 kts, mostly east (+x)
        speed = random.uniform(10, 30) * 0.514444
        drift_angle = random.uniform(-math.pi / 4, math.pi / 4)
        vx = speed * math.cos(drift_angle)
        vy = speed * math.sin(drift_angle)

        storm = StormCell(self.next_id, x, y, radius, top_alt, rain_rate, vx, vy)
        self.storms.append(storm)
        self.next_id += 1
        return storm

    def update(self, dt_sec: float, max_range_m: float = 300 * 1852.0):
        for storm in self.storms:
            storm.update(dt_sec)

        # Remove storms that drifted too far
        self.storms = [
            s
            for s in self.storms
            if math.sqrt(s.x_m**2 + s.y_m**2) < max_range_m + s.radius_m
        ]

    def calculate_attenuation_db(
        self,
        x1: float,
        y1: float,
        z1: float,
        x2: float,
        y2: float,
        z2: float,
        freq_hz: float,
    ) -> float:
        """Calculate total two-way attenuation in dB for a path through all storms."""
        total_attenuation = 0.0

        freq_ghz = freq_hz / 1e9
        k, alpha = _rain_k_alpha(freq_ghz)

        for storm in self.storms:
            length_m = storm.get_intersection_length(x1, y1, z1, x2, y2, z2)
            if length_m > 0:
                length_km = length_m / 1000.0
                # ITU-R P.838: γ_R = k R^α  (dB/km, one-way)
                specific_att_db_per_km = k * (max(0.0, storm.rain_rate_mm_hr) ** alpha)
                # Two-way attenuation
                total_attenuation += specific_att_db_per_km * length_km * 2.0

        return total_attenuation

    def get_clutter_at(
        self, x: float, y: float, z: float, freq_hz: float, pulse_volume_m3: float
    ) -> float:
        """Returns the volume clutter RCS (m^2) at a specific point in space."""
        for storm in self.storms:
            if storm.is_point_inside(x, y, z):
                # Reflectivity factor Z = 200 * R^1.6 (Marshall-Palmer)
                z_factor = 200 * (storm.rain_rate_mm_hr**1.6)
                wavelength_m = 299792458.0 / freq_hz

                # Volume reflectivity eta (m^2 / m^3)
                eta = (math.pi**5) * z_factor * 1e-18 / (wavelength_m**4)

                return eta * pulse_volume_m3
        return 0.0
