"""Procedural terrain for SAM search-radar masking, clutter, and PPI display.

Coordinate frame matches the rest of the sim (north-referenced):
  x = R * sin(bearing), y = R * cos(bearing)  —  east, north.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

NM_M = 1852.0

# Clearance above terrain before a ray is considered blocked (m).
_LOS_MARGIN_M = 15.0
# Height AGL below which ground-clutter / nap-of-earth penalties apply (m).
_LOW_AGL_M = 300.0
_NOE_AGL_M = 80.0


@dataclass
class TerrainFeature:
    """A simple radial hill / ridge blob used for height and PPI."""

    x_m: float
    y_m: float
    height_m: float
    radius_m: float
    kind: str = "hill"  # ridge | hill | valley
    # For ridges: elongate along this bearing (deg); 0 = isotropic hill.
    aspect_ratio: float = 1.0
    ridge_bearing_deg: float = 0.0

    def height_at(self, x: float, y: float) -> float:
        """Gaussian (or elongated gaussian) height contribution at (x, y)."""
        dx = x - self.x_m
        dy = y - self.y_m
        if self.aspect_ratio != 1.0:
            # Rotate into ridge frame: long axis along ridge_bearing.
            br = math.radians(self.ridge_bearing_deg)
            # along-ridge, cross-ridge
            along = dx * math.sin(br) + dy * math.cos(br)
            cross = dx * math.cos(br) - dy * math.sin(br)
            # radius is half-width across ridge; stretch along ridge
            r_along = self.radius_m * self.aspect_ratio
            r_cross = self.radius_m
            if r_along <= 0 or r_cross <= 0:
                return 0.0
            n2 = (along / r_along) ** 2 + (cross / r_cross) ** 2
        else:
            r = self.radius_m
            if r <= 0:
                return 0.0
            n2 = (dx * dx + dy * dy) / (r * r)

        if n2 > 9.0:
            return 0.0
        h = self.height_m * math.exp(-0.5 * n2)
        if self.kind == "valley":
            return -h
        return h


class TerrainManager:
    """Height field, LOS masking, detection penalties, and PPI feature export."""

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)
        self.features: List[TerrainFeature] = []
        # Flat-floor offset (m MSL). Features sit on top of this.
        self.base_height_m: float = 0.0

    def add_feature(
        self,
        x_m: float,
        y_m: float,
        height_m: float,
        radius_m: float,
        kind: str = "hill",
        aspect_ratio: float = 1.0,
        ridge_bearing_deg: float = 0.0,
    ) -> TerrainFeature:
        feat = TerrainFeature(
            x_m=x_m,
            y_m=y_m,
            height_m=height_m,
            radius_m=radius_m,
            kind=kind,
            aspect_ratio=aspect_ratio,
            ridge_bearing_deg=ridge_bearing_deg,
        )
        self.features.append(feat)
        return feat

    def spawn_default_battlefield(self) -> None:
        """Place 4–8 hills/ridges at ~20–60 NM so players can use terrain tactics."""
        self.features.clear()
        n = self._rng.randint(5, 8)

        # Guaranteed interesting ridge sectors (spread around origin).
        base_sectors = [25.0, 95.0, 160.0, 230.0, 300.0]
        sectors: List[float] = []
        for s in base_sectors[: min(n, len(base_sectors))]:
            sectors.append(s + self._rng.uniform(-18.0, 18.0))
        while len(sectors) < n:
            sectors.append(self._rng.uniform(0.0, 360.0))

        for i, brg in enumerate(sectors):
            dist_nm = self._rng.uniform(20.0, 60.0)
            dist_m = dist_nm * NM_M
            rad = math.radians(brg)
            x = dist_m * math.sin(rad)
            y = dist_m * math.cos(rad)

            # Mix ridges (elongated) and round hills.
            if i % 3 == 0:
                kind = "ridge"
                height = self._rng.uniform(350.0, 900.0)
                radius = self._rng.uniform(4.0, 12.0) * NM_M
                aspect = self._rng.uniform(2.5, 5.0)
                ridge_brg = (brg + 90.0 + self._rng.uniform(-20.0, 20.0)) % 360.0
            elif i % 5 == 4:
                kind = "valley"
                height = self._rng.uniform(80.0, 200.0)
                radius = self._rng.uniform(3.0, 8.0) * NM_M
                aspect = 1.0
                ridge_brg = 0.0
            else:
                kind = "hill"
                height = self._rng.uniform(200.0, 700.0)
                radius = self._rng.uniform(3.0, 10.0) * NM_M
                aspect = 1.0
                ridge_brg = 0.0

            self.add_feature(
                x_m=x,
                y_m=y,
                height_m=height,
                radius_m=radius,
                kind=kind,
                aspect_ratio=aspect,
                ridge_bearing_deg=ridge_brg,
            )

        # Small secondary hill near one ridge for compound masking.
        if self.features:
            primary = self.features[0]
            offset_nm = self._rng.uniform(3.0, 8.0)
            obrg = self._rng.uniform(0.0, 360.0)
            orad = math.radians(obrg)
            self.add_feature(
                x_m=primary.x_m + offset_nm * NM_M * math.sin(orad),
                y_m=primary.y_m + offset_nm * NM_M * math.cos(orad),
                height_m=self._rng.uniform(150.0, 400.0),
                radius_m=self._rng.uniform(2.0, 5.0) * NM_M,
                kind="hill",
            )

    def height_m(self, x_m: float, y_m: float) -> float:
        """Terrain height (m MSL) at ground position. Never negative of base."""
        h = self.base_height_m
        for f in self.features:
            h += f.height_at(x_m, y_m)
        return max(self.base_height_m, h)

    def line_of_sight_clear(
        self,
        x1: float,
        y1: float,
        z1: float,
        x2: float,
        y2: float,
        z2: float,
        samples: int = 32,
    ) -> bool:
        """True if the straight ray stays above terrain + margin at all samples.

        Endpoints themselves are not required to clear local terrain (radar on a
        pad, aircraft in a valley) — intermediate path samples are checked.
        """
        n = max(2, int(samples))
        # Skip exact endpoints; check interior fraction of the path.
        for i in range(1, n):
            t = i / n
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            z = z1 + t * (z2 - z1)
            terrain = self.height_m(x, y)
            if z < terrain + _LOS_MARGIN_M:
                return False
        return True

    def _agl_m(self, x: float, y: float, z: float) -> float:
        return z - self.height_m(x, y)

    def _roughness_factor(self, x: float, y: float) -> float:
        """0 (flat) .. 1 (on/near a significant feature) for clutter scaling."""
        if not self.features:
            return 0.0
        best = 0.0
        for f in self.features:
            if f.kind == "valley":
                continue
            abs_h = abs(f.height_at(x, y))
            if f.height_m > 0:
                best = max(best, abs_h / f.height_m)
        return min(1.0, best)

    def detection_penalty_db(
        self,
        radar_xyz: Sequence[float],
        target_xyz: Sequence[float],
    ) -> float:
        """Extra search-radar loss (dB) due to terrain mask / low-altitude clutter.

        Returns 0 when the path is clear and the target is high AGL.
        Partial (~8–15) for nap-of-earth / rough-terrain clutter with LOS.
        Large (~40+) when LOS is blocked by terrain.
        """
        rx, ry, rz = float(radar_xyz[0]), float(radar_xyz[1]), float(radar_xyz[2])
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])

        # Fully masked — ridge/hill blocks geometric LOS.
        if not self.line_of_sight_clear(rx, ry, rz, tx, ty, tz):
            # How badly: sample mid-path clearance deficit for a graded mask.
            mid_x = 0.5 * (rx + tx)
            mid_y = 0.5 * (ry + ty)
            mid_z = 0.5 * (rz + tz)
            deficit = self.height_m(mid_x, mid_y) + _LOS_MARGIN_M - mid_z
            if deficit > 200.0:
                return 55.0
            if deficit > 50.0:
                return 45.0
            return 40.0

        # LOS clear: ground clutter / NOE penalty from target AGL + local roughness.
        agl = self._agl_m(tx, ty, tz)
        if agl >= _LOW_AGL_M:
            return 0.0

        rough = self._roughness_factor(tx, ty)
        # Base low-altitude clutter: scales up as AGL drops.
        if agl <= _NOE_AGL_M:
            # Nap-of-earth over anything: substantial but still detectable-ish.
            base = 12.0 + 3.0 * (1.0 - max(0.0, agl) / _NOE_AGL_M)
        else:
            # Between NOE and low-AGL band: partial penalty.
            t = 1.0 - (agl - _NOE_AGL_M) / (_LOW_AGL_M - _NOE_AGL_M)
            base = 8.0 * t

        # Rough terrain (near hills) adds more clutter.
        penalty = base + 5.0 * rough * max(0.0, 1.0 - agl / _LOW_AGL_M)
        return float(min(18.0, max(0.0, penalty)))

    def get_features_for_ppi(self, max_range_m: float) -> List[dict]:
        """Export terrain blobs for PPI: range_m, bearing_deg, radius_m, height_m, kind."""
        out: List[dict] = []
        for f in self.features:
            rng = math.hypot(f.x_m, f.y_m)
            # Include if any part of the feature could fall inside the display range.
            if rng - f.radius_m > max_range_m:
                continue
            bearing = math.degrees(math.atan2(f.x_m, f.y_m)) % 360.0
            # Effective display radius: use cross-ridge width for elongated ridges.
            display_radius = f.radius_m
            if f.aspect_ratio > 1.0:
                display_radius = f.radius_m * min(f.aspect_ratio, 2.5)

            out.append(
                {
                    "range_m": rng,
                    "bearing_deg": bearing,
                    "radius_m": display_radius,
                    "height_m": abs(f.height_m),
                    "kind": f.kind,
                    "x_m": f.x_m,
                    "y_m": f.y_m,
                }
            )
        return out


def bearing_range_to_xy(range_m: float, bearing_deg: float) -> Tuple[float, float]:
    """North-referenced polar → (x east, y north). Small helper for callers."""
    rad = math.radians(bearing_deg)
    return range_m * math.sin(rad), range_m * math.cos(rad)
