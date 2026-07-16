from typing import Tuple
import numpy as np

SPEED_OF_LIGHT = 299792458.0
NAUTICAL_MILE_M = 1852.0


def doppler_shift_hz(frequency_hz: float, radial_velocity_ms: float) -> float:
    return 2.0 * frequency_hz * radial_velocity_ms / SPEED_OF_LIGHT


def radial_velocity_from_doppler(frequency_hz: float, doppler_shift_hz: float) -> float:
    return doppler_shift_hz * SPEED_OF_LIGHT / (2.0 * frequency_hz)


def mti_response_factor(
    radial_velocity_ms: float,
    wavelength_m: float,
    prf_hz: float,
    num_cancellers: int = 1,
) -> float:
    """Power response of an n-pulse MTI canceller vs radial speed.

    Classic shape: |sin(π v / v_blind)|^{2n} with v_blind = λ·PRF/2.
    Continuous and smooth through blind speeds; finite null floor (~40 dB)
    models imperfect cancellation so the response never hard-zeros.
    """
    if wavelength_m <= 0.0 or prf_hz <= 0.0:
        return 1.0

    blind_velocity = wavelength_m * prf_hz / 2.0
    if blind_velocity <= 0.0:
        return 1.0

    n = max(1, int(num_cancellers))
    # sin(π v/v_b) is already periodic; no need for modular fold
    single_cancel = np.sin(np.pi * (radial_velocity_ms / blind_velocity)) ** 2
    resp = float(single_cancel**n)

    # ~40 dB null floor — real MTI never reaches exact zero
    null_floor = 1e-4
    return null_floor + (1.0 - null_floor) * resp


def blind_velocities(wavelength_m: float, prf_hz: float, max_order: int = 5) -> list:
    blind = wavelength_m * prf_hz / 2.0
    return [n * blind for n in range(max_order + 1)]


def velocity_to_mach(velocity_ms: float, altitude_m: float = 0.0) -> float:
    temp_k = 288.15 - 0.0065 * min(altitude_m, 11000)
    speed_of_sound = 20.0467 * np.sqrt(temp_k)
    return velocity_ms / speed_of_sound


def ktas_to_ms(ktas: float) -> float:
    return ktas * 0.514444


def ms_to_ktas(ms: float) -> float:
    return ms / 0.514444


class MTIProcessor:
    def __init__(self, prf_hz: float, wavelength_m: float, num_cancellers: int = 1):
        self.prf_hz = prf_hz
        self.wavelength_m = wavelength_m
        self.num_cancellers = num_cancellers
        self.blind_velocity = wavelength_m * prf_hz / 2.0
        self.previous_frames = []
        self.max_frames = num_cancellers + 1

    def process(
        self, current_frame: np.ndarray, target_velocities_ms: list = None
    ) -> np.ndarray:
        if len(self.previous_frames) < self.max_frames - 1:
            self.previous_frames.append(current_frame.copy())
            return current_frame

        result = None
        frames_to_use = self.previous_frames[-self.num_cancellers :] + [current_frame]

        for i in range(len(frames_to_use) - 1):
            if result is None:
                result = np.abs(frames_to_use[i + 1] - frames_to_use[i])
            else:
                result = np.abs(frames_to_use[i + 1] - result)

        self.previous_frames.append(current_frame.copy())
        if len(self.previous_frames) > self.max_frames:
            self.previous_frames.pop(0)

        return result if result is not None else current_frame

    def get_response_at_velocity(self, velocity_ms: float) -> float:
        return mti_response_factor(
            velocity_ms, self.wavelength_m, self.prf_hz, self.num_cancellers
        )

    def is_blind_velocity(self, velocity_ms: float, tolerance_ms: float = 5.0) -> bool:
        if self.blind_velocity <= 0.0:
            return False
        nearest_blind = round(velocity_ms / self.blind_velocity) * self.blind_velocity
        return abs(velocity_ms - nearest_blind) < tolerance_ms


class DopplerFilter:
    def __init__(self, prf_hz: float, wavelength_m: float, num_filters: int = 8):
        self.prf_hz = prf_hz
        self.wavelength_m = wavelength_m
        self.num_filters = num_filters
        self.filter_bandwidth = prf_hz / num_filters

    def get_velocity_bin(self, radial_velocity_ms: float) -> int:
        max_doppler = self.prf_hz / 2.0

        doppler = doppler_shift_hz(
            1.0 / self.wavelength_m * SPEED_OF_LIGHT, radial_velocity_ms
        )
        doppler = ((doppler + max_doppler) % self.prf_hz) - max_doppler

        normalized = (doppler + max_doppler) / self.prf_hz
        bin_index = int(normalized * self.num_filters) % self.num_filters
        return bin_index

    def get_velocity_range_for_bin(self, bin_index: int) -> Tuple[float, float]:
        blind_vel = self.wavelength_m * self.prf_hz / 2.0
        vel_per_bin = 2 * blind_vel / self.num_filters

        vmin = bin_index * vel_per_bin - blind_vel
        vmax = vmin + vel_per_bin
        return vmin, vmax
