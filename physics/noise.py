from typing import Tuple, Optional, List, Dict
import numpy as np

SPEED_OF_LIGHT = 299792458.0
BOLTZMANN_K = 1.380649e-23
NAUTICAL_MILE_M = 1852.0


class NoiseGenerator:
    def __init__(
        self,
        noise_figure_db: float = 4.0,
        bandwidth_hz: float = 1e6,
        temperature_k: float = 290.0,
    ):
        self.noise_figure_db = noise_figure_db
        self.noise_figure_linear = 10 ** (noise_figure_db / 10.0)
        self.bandwidth_hz = bandwidth_hz
        self.temperature_k = temperature_k
        self.noise_power_w = (
            BOLTZMANN_K * temperature_k * bandwidth_hz * self.noise_figure_linear
        )
        self.noise_power_dbw = 10 * np.log10(self.noise_power_w)

    def generate_noise(self, num_samples: int) -> np.ndarray:
        noise_linear = np.random.rayleigh(scale=1.0, size=num_samples)
        noise_power_linear = np.sqrt(self.noise_power_w)
        return noise_linear * noise_power_linear

    def add_noise_to_signal(self, signal_w: np.ndarray) -> np.ndarray:
        noise = self.generate_noise(len(signal_w))
        return signal_w + noise

    def get_noise_power_dbw(self) -> float:
        return self.noise_power_dbw


class GroundClutter:
    def __init__(self, radar_height_m: float, range_max_m: float, beamwidth_deg: float):
        self.radar_height_m = radar_height_m
        self.range_max_m = range_max_m
        self.beamwidth_deg = beamwidth_deg
        self.sigma0_sea = -23.0
        self.sigma0_desert = -25.0
        self.sigma0_land = -10.0
        self.sigma0_mountains = -5.0

    def clutter_rcs(self, range_m: float, terrain_type: str = "land") -> float:
        sigma0_db = getattr(self, f"sigma0_{terrain_type}", self.sigma0_land)

        range_km = range_m / 1000.0
        pulse_length_m = 150.0

        azimuth_extent = range_m * np.tan(np.radians(self.beamwidth_deg))
        area_m2 = azimuth_extent * pulse_length_m

        sigma0_linear = 10 ** (sigma0_db / 10.0)

        clutter_rcs_m2 = area_m2 * sigma0_linear

        grazing_angle = np.arctan(self.radar_height_m / range_m) if range_m > 0 else 0
        grazing_factor = np.sin(grazing_angle) ** 0.5

        return clutter_rcs_m2 * grazing_factor

    def is_clutter_visible(
        self,
        range_m: float,
        mti_enabled: bool = False,
        target_radial_velocity_ms: float = 0.0,
    ) -> bool:
        if not mti_enabled:
            return range_m < 50000.0

        clutter_velocity = 0.0
        if abs(target_radial_velocity_ms - clutter_velocity) < 5.0:
            return True

        return False

    def generate_clutter_map(
        self,
        num_range_bins: int,
        num_azimuth_bins: int,
        terrain_types: List[str] = None,
    ) -> np.ndarray:
        if terrain_types is None:
            terrain_types = ["land"]

        clutter_map = np.zeros((num_range_bins, num_azimuth_bins))

        for az_bin in range(num_azimuth_bins):
            terrain = np.random.choice(terrain_types)
            for range_bin in range(num_range_bins):
                range_m = (range_bin / num_range_bins) * self.range_max_m
                clutter_rcs = self.clutter_rcs(range_m, terrain)
                noise_factor = np.random.lognormal(mean=0, sigma=0.5)
                clutter_map[range_bin, az_bin] = clutter_rcs * noise_factor

        return clutter_map


class SeaClutter(GroundClutter):
    def __init__(
        self,
        radar_height_m: float,
        range_max_m: float,
        beamwidth_deg: float,
        sea_state: int = 3,
    ):
        super().__init__(radar_height_m, range_max_m, beamwidth_deg)
        self.sea_state = sea_state
        self.sea_state_sigma0 = {
            0: -35.0,
            1: -30.0,
            2: -27.0,
            3: -23.0,
            4: -20.0,
            5: -17.0,
            6: -15.0,
            7: -12.0,
            8: -10.0,
        }

    def get_sea_clutter_rcs(
        self, range_m: float, grazing_angle_deg: float = None
    ) -> float:
        if grazing_angle_deg is None:
            grazing_angle_deg = np.degrees(np.arctan(self.radar_height_m / range_m))

        sigma0_db = self.sea_state_sigma0.get(self.sea_state, -23.0)

        grazing_rad = np.radians(grazing_angle_deg)

        if grazing_rad < 0.01:
            grazing_rad = 0.01

        sigma0_linear = 10 ** (sigma0_db / 10.0)

        pulse_length_m = 150.0
        azimuth_extent = range_m * np.tan(np.radians(self.beamwidth_deg))
        area_m2 = azimuth_extent * pulse_length_m

        return area_m2 * sigma0_linear


class WeatherClutter:
    def __init__(self, rain_rate_mm_hr: float = 0.0):
        self.rain_rate = rain_rate_mm_hr

    def reflectivity_factor_z(self) -> float:
        return 200 * (self.rain_rate**1.6)

    def volume_reflectivity_eta(self, frequency_hz: float) -> float:
        z = self.reflectivity_factor_z()
        wavelength_m = SPEED_OF_LIGHT / frequency_hz

        eta = (np.pi**5) * z / (wavelength_m**4)

        eta_linear = eta * 1e-18

        return eta_linear

    def weather_clutter_rcs(
        self,
        range_m: float,
        beamwidth_az_deg: float,
        beamwidth_el_deg: float,
        pulse_width_m: float,
        frequency_hz: float,
    ) -> float:
        eta = self.volume_reflectivity(frequency_hz)

        azimuth_extent = range_m * np.tan(np.radians(beamwidth_az_deg))
        elevation_extent = range_m * np.tan(np.radians(beamwidth_el_deg))

        volume_m3 = azimuth_extent * elevation_extent * pulse_width_m

        return eta * volume_m3

    def attenuation_db_per_km(self, frequency_hz: float) -> float:
        freq_ghz = frequency_hz / 1e9

        if freq_ghz < 3:
            return 0.0002 * (self.rain_rate**1.0)
        elif freq_ghz < 10:
            return 0.001 * (self.rain_rate**1.2)
        else:
            return 0.01 * (self.rain_rate**1.3)


class Chaff:
    def __init__(self, num_dipoles: int, dipole_length_m: float):
        self.num_dipoles = num_dipoles
        self.dipole_length_m = dipole_length_m

    def total_rcs_m2(self, frequency_hz: float) -> float:
        wavelength_m = SPEED_OF_LIGHT / frequency_hz

        if (
            self.dipole_length_m < wavelength_m * 0.4
            or self.dipole_length_m > wavelength_m * 0.6
        ):
            resonance_factor = 0.5
        else:
            resonance_factor = 1.0

        dipole_rcs = 0.15 * (wavelength_m**2)

        return 0.5 * self.num_dipoles * dipole_rcs * resonance_factor

    def chaff_cloud_rcs(
        self, cloud_volume_m3: float, dipole_density_per_m3: float, frequency_hz: float
    ) -> float:
        total_dipoles = cloud_volume_m3 * dipole_density_per_m3

        wavelength_m = SPEED_OF_LIGHT / frequency_hz
        sigma_per_dipole = 0.15 * (wavelength_m**2)

        return 0.5 * total_dipoles * sigma_per_dipole


class Jammer:
    def __init__(
        self,
        jammer_power_w: float,
        jammer_gain_db: float,
        jammer_bandwidth_hz: float,
        frequency_hz: float,
    ):
        self.jammer_power_w = jammer_power_w
        self.jammer_gain_db = jammer_gain_db
        self.jammer_gain_linear = 10 ** (jammer_gain_db / 10.0)
        self.jammer_bandwidth_hz = jammer_bandwidth_hz
        self.frequency_hz = frequency_hz

    def jammer_power_at_radar(self, range_m: float, radar_gain_db: float) -> float:
        wavelength_m = SPEED_OF_LIGHT / self.frequency_hz

        path_loss = (4 * np.pi * range_m / wavelength_m) ** 2
        path_loss_db = 10 * np.log10(path_loss)

        received_power_dbm = (
            10 * np.log10(self.jammer_power_w * 1000)
            + self.jammer_gain_db
            + radar_gain_db
            - path_loss_db
        )

        return 10 ** ((received_power_dbm - 30) / 10)

    def jamming_to_noise_ratio(
        self, range_m: float, radar_gain_db: float, radar_bandwidth_hz: float
    ) -> float:
        jammer_power = self.jammer_power_at_radar(range_m, radar_gain_db)

        noise_power = BOLTZMANN_K * 290.0 * radar_bandwidth_hz

        return jammer_power / noise_power

    def burn_through_range(
        self,
        target_rcs_m2: float,
        radar_power_w: float,
        radar_gain_db: float,
        required_jnr_db: float = 0.0,
    ) -> float:
        jnr_linear = 10 ** (required_jnr_db / 10.0)

        wavelength_m = SPEED_OF_LIGHT / self.frequency_hz
        gain_linear = 10 ** (radar_gain_db / 10.0)

        numerator = (
            radar_power_w * gain_linear * target_rcs_m2 * self.jammer_bandwidth_hz
        )
        denominator = (
            self.jammer_power_w
            * self.jammer_gain_linear
            * jnr_linear
            * 4
            * np.pi
            * wavelength_m**2
        )

        range_m = (numerator / denominator) ** 0.5

        return range_m


class ThermalNoise:
    def __init__(
        self,
        noise_figure_db: float = 4.0,
        bandwidth_hz: float = 1e6,
        antenna_temp_k: float = 290.0,
    ):
        self.noise_figure_db = noise_figure_db
        self.noise_figure_linear = 10 ** (noise_figure_db / 10.0)
        self.bandwidth_hz = bandwidth_hz
        self.antenna_temp_k = antenna_temp_k
        self.effective_temp_k = antenna_temp_k * self.noise_figure_linear
        self.noise_power_w = BOLTZMANN_K * self.effective_temp_k * bandwidth_hz

    def noise_power_dbm(self) -> float:
        return 10 * np.log10(self.noise_power_w * 1000)

    def noise_power_dbw(self) -> float:
        return 10 * np.log10(self.noise_power_w)

    def generate(self, num_samples: int) -> np.ndarray:
        i_component = np.random.normal(0, 1, num_samples)
        q_component = np.random.normal(0, 1, num_samples)

        noise_linear = np.sqrt(i_component**2 + q_component**2)
        noise_linear = noise_linear / np.sqrt(2)

        noise_linear *= np.sqrt(self.noise_power_w)

        return noise_linear
