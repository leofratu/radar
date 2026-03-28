import math
import random
from typing import List, Tuple
from dataclasses import dataclass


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
        if z > self.top_alt_m:
            return False
        dist_sq = (x - self.x_m) ** 2 + (y - self.y_m) ** 2
        return dist_sq <= self.radius_m**2

    def get_intersection_length(
        self, x1: float, y1: float, z1: float, x2: float, y2: float, z2: float
    ) -> float:
        """Calculate how much of a 3D line segment passes through this storm cylinder."""
        # Check altitude first (simplified: if both points above storm, no intersection)
        if z1 > self.top_alt_m and z2 > self.top_alt_m:
            return 0.0

        dx = x2 - x1
        dy = y2 - y1

        # 2D line segment intersection with circle
        # Line: P(t) = P1 + t * D, where 0 <= t <= 1
        # Circle: (x - cx)^2 + (y - cy)^2 = r^2

        a = dx**2 + dy**2
        if a < 1e-6:  # Line is basically a point vertically
            if self.is_point_inside(x1, y1, min(z1, z2)):
                # Return vertical distance through storm
                min_z = min(z1, z2)
                max_z = min(max(z1, z2), self.top_alt_m)
                return max(0.0, max_z - min_z)
            return 0.0

        b = 2 * (dx * (x1 - self.x_m) + dy * (y1 - self.y_m))
        c = (x1 - self.x_m) ** 2 + (y1 - self.y_m) ** 2 - self.radius_m**2

        discriminant = b**2 - 4 * a * c

        if discriminant < 0:
            return 0.0  # No intersection

        t1 = (-b - math.sqrt(discriminant)) / (2 * a)
        t2 = (-b + math.sqrt(discriminant)) / (2 * a)

        # Clamp t to segment [0, 1]
        t_enter = max(0.0, min(1.0, t1))
        t_exit = max(0.0, min(1.0, t2))

        if t_enter >= t_exit:
            return 0.0

        # Altitude check along the segment
        z_enter = z1 + t_enter * (z2 - z1)
        z_exit = z1 + t_exit * (z2 - z1)

        # If the entire intersecting segment is above the storm
        if min(z_enter, z_exit) > self.top_alt_m:
            return 0.0

        # Simplified: just return the 2D length. For a more accurate 3D length
        # we'd need to clip the segment against the top plane.
        segment_length = math.sqrt(
            (dx * (t_exit - t_enter)) ** 2 + (dy * (t_exit - t_enter)) ** 2
        )
        return segment_length


class WeatherManager:
    def __init__(self):
        self.storms: List[StormCell] = []
        self.next_id = 1

    def spawn_random_storm(self, max_range_m: float = 200 * 1852.0):
        # Spawn outside the immediate center, drifting generally east
        angle = random.uniform(0, 2 * math.pi)
        dist = random.uniform(50 * 1852.0, max_range_m)

        x = dist * math.cos(angle)
        y = dist * math.sin(angle)

        radius = random.uniform(10, 40) * 1852.0
        top_alt = random.uniform(20000, 40000) * 0.3048
        rain_rate = random.uniform(5.0, 50.0)  # mm/hr

        # Drift speed 10-30 kts
        speed = random.uniform(10, 30) * 0.514444
        drift_angle = random.uniform(-math.pi / 4, math.pi / 4)  # Mostly east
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

        for storm in self.storms:
            length_m = storm.get_intersection_length(x1, y1, z1, x2, y2, z2)
            if length_m > 0:
                length_km = length_m / 1000.0

                # Simplified specific attenuation (dB/km) based on frequency and rain rate
                # ITU-R P.838 model simplified
                if freq_ghz < 2:
                    k = 0.0001
                    alpha = 1.0
                elif freq_ghz < 4:  # S-band
                    k = 0.0005
                    alpha = 1.1
                elif freq_ghz < 10:  # X-band
                    k = 0.012
                    alpha = 1.18
                else:  # Ku-band
                    k = 0.035
                    alpha = 1.15

                specific_att_db_per_km = k * (storm.rain_rate_mm_hr**alpha)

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
