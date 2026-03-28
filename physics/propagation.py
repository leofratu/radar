from typing import Tuple
import numpy as np

SPEED_OF_LIGHT = 299792458.0
BOLTZMANN_K = 1.380649e-23
EARTH_RADIUS_M = 6371000.0
EARTH_EFFECTIVE_RADIUS_M = EARTH_RADIUS_M * 4.0 / 3.0
NAUTICAL_MILE_M = 1852.0


def freespace_path_loss_db(range_m: float, frequency_hz: float) -> float:
    wavelength_m = SPEED_OF_LIGHT / frequency_hz
    fspl = (4 * np.pi * range_m / wavelength_m) ** 2
    return 10 * np.log10(fspl)


def two_way_path_loss_db(range_m: float, frequency_hz: float) -> float:
    return 2 * freespace_path_loss_db(range_m, frequency_hz)


def radar_equation_db(
    peak_power_w: float,
    gain_db: float,
    frequency_hz: float,
    rcs_m2: float,
    range_m: float,
    losses_db: float = 0.0,
) -> dict:
    wavelength_m = SPEED_OF_LIGHT / frequency_hz
    wavelength_m2 = wavelength_m**2

    peak_power_dbw = 10 * np.log10(peak_power_w)
    rcs_dbsm = 10 * np.log10(rcs_m2) if rcs_m2 > 0 else -999.0

    two_way_loss_db = two_way_path_loss_db(range_m, frequency_hz)

    received_power_dbw = (
        peak_power_dbw
        + 2 * gain_db
        + wavelength_m2
        + rcs_dbsm
        - two_way_loss_db
        - losses_db
    )

    received_power_dbm = received_power_dbw + 30

    return {
        "received_power_dbw": received_power_dbw,
        "received_power_dbm": received_power_dbm,
        "two_way_loss_db": two_way_loss_db,
        "wavelength_m": wavelength_m,
    }


def atmospheric_attenuation_db(
    range_m: float,
    frequency_hz: float,
    temperature_c: float = 15.0,
    humidity_pct: float = 50.0,
    pressure_hpa: float = 1013.25,
) -> float:
    range_km = range_m / 1000.0

    if frequency_hz < 1e9:
        rate_db_per_km = 0.01
    elif frequency_hz < 3e9:
        rate_db_per_km = 0.015
    elif frequency_hz < 10e9:
        rate_db_per_km = 0.02
    else:
        rate_db_per_km = 0.03

    return rate_db_per_km * range_km * 2


def horizon_range_nm(antenna_height_ft: float, target_height_ft: float) -> float:
    d1 = 1.17 * np.sqrt(antenna_height_ft)
    d2 = 1.17 * np.sqrt(target_height_ft)
    return d1 + d2


def horizon_range_m(antenna_height_m: float, target_height_m: float) -> float:
    antenna_ft = antenna_height_m * 3.28084
    target_ft = target_height_m * 3.28084
    return horizon_range_nm(antenna_ft, target_ft) * NAUTICAL_MILE_M


def refraction_correction(angle_deg: float, range_m: float) -> float:
    correction = range_m / (4 * EARTH_EFFECTIVE_RADIUS_M)
    return angle_deg + np.degrees(correction)


def is_target_over_horizon(
    antenna_height_m: float, target_altitude_m: float, range_m: float
) -> bool:
    max_range = horizon_range_m(antenna_height_m, target_altitude_m)
    return range_m > max_range


def ducting_probability(
    temperature_c: float, humidity_pct: float, inversion_strength_c: float = 0.0
) -> float:
    base_prob = 0.1
    if humidity_pct > 70:
        base_prob += 0.15
    if inversion_strength_c > 5:
        base_prob += 0.25
    return min(base_prob, 0.8)


def compute_detected_snr(
    target_rcs_m2: float,
    range_nm: float,
    peak_power_w: float,
    gain_db: float,
    frequency_hz: float,
    noise_figure_db: float = 4.0,
    bandwidth_hz: float = 1e6,
    losses_db: float = 4.0,
) -> float:
    range_m = range_nm * NAUTICAL_MILE_M

    result = radar_equation_db(
        peak_power_w, gain_db, frequency_hz, target_rcs_m2, range_m, losses_db
    )

    noise_power_w = (
        BOLTZMANN_K * 290.0 * bandwidth_hz * (10 ** (noise_figure_db / 10.0))
    )
    noise_power_dbw = 10 * np.log10(noise_power_w)

    snr_db = result["received_power_dbw"] - noise_power_dbw
    return snr_db
