import math

SPEED_OF_LIGHT = 299792458.0
BOLTZMANN_CONSTANT = 1.380649e-23
EARTH_RADIUS_M = 6371000.0
EARTH_RADIUS_EFFECTIVE = EARTH_RADIUS_M * 1.33

S_BAND_MIN_HZ = 2e9
S_BAND_MAX_HZ = 4e9
L_BAND_MIN_HZ = 1e9
L_BAND_MAX_HZ = 2e9
X_BAND_MIN_HZ = 8e9
X_BAND_MAX_HZ = 12e9

NAUTICAL_MILE_M = 1852.0
FEET_PER_MILE = 6076.12


def bearing_to_xy(range_m: float, bearing_deg: float) -> tuple[float, float]:
    """North-referenced polar → ENU-like XY: x east, y north."""
    rad = math.radians(bearing_deg)
    return range_m * math.sin(rad), range_m * math.cos(rad)


def xy_to_bearing(x_m: float, y_m: float) -> float:
    return math.degrees(math.atan2(x_m, y_m)) % 360.0


def shortest_angle_deg(a: float, b: float) -> float:
    """Signed shortest turn from a to b in degrees (−180, 180]."""
    return (b - a + 180.0) % 360.0 - 180.0


def angle_in_sector(start_deg: float, end_deg: float, angle_deg: float) -> bool:
    """True if angle lies on the clockwise arc from start to end (sweep direction)."""
    swept = (end_deg - start_deg) % 360.0
    if swept == 0.0:
        return abs(shortest_angle_deg(start_deg, angle_deg)) < 1e-9
    offset = (angle_deg - start_deg) % 360.0
    return offset <= swept + 1e-9
