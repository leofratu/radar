from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np


@dataclass
class RCSProfile:
    name: str
    nose_on_m2: float
    tail_on_m2: float
    beam_m2: float
    quartering_m2: float
    description: str = ""

    def rcs_at_aspect(self, aspect_angle_deg: float) -> float:
        aspect = aspect_angle_deg % 360.0

        if aspect > 180.0:
            aspect = 360.0 - aspect

        if aspect <= 45.0:
            return self._interpolate(aspect, 0, self.nose_on_m2, 45, self.quartering_m2)
        elif aspect <= 90.0:
            return self._interpolate(aspect, 45, self.quartering_m2, 90, self.beam_m2)
        elif aspect <= 135.0:
            return self._interpolate(aspect, 90, self.beam_m2, 135, self.quartering_m2)
        else:
            return self._interpolate(
                aspect, 135, self.quartering_m2, 180, self.tail_on_m2
            )

    def _interpolate(
        self, x: float, x1: float, y1: float, x2: float, y2: float
    ) -> float:
        if y1 <= 0 or y2 <= 0:
            y1 = max(y1, 1e-6)
            y2 = max(y2, 1e-6)
        log_y1 = np.log10(y1)
        log_y2 = np.log10(y2)
        t = (x - x1) / (x2 - x1) if x2 != x1 else 0
        log_result = log_y1 + t * (log_y2 - log_y1)
        return 10**log_result

    def rcs_with_scintillation(
        self, aspect_angle_deg: float, fluctuation_model: str = "sw1"
    ) -> float:
        """
        Apply radar cross-section scintillation (amplitude fading).

        Swerling models:
          SW1 — slow fader, correlated scan-to-scan (log-normal ±4 dB, clipped ±8 dB)
          SW2 — fast fader, pulse-to-pulse decorrelated (log-normal ±3 dB)
          SW3 — slow fader, chi-squared degree-4 (log-normal ±1.5 dB)

        The original implementation used a one-sided exponential(5.8) which
        always *subtracted* 5.8 dB on average, making marginal detections
        impossible.  The corrected model preserves mean RCS.
        """
        base_rcs = self.rcs_at_aspect(aspect_angle_deg)

        if fluctuation_model == "sw1":
            # Symmetric log-normal, σ=4 dB, clipped to ±8 dB
            fluctuation_db = np.random.normal(0, 4.0)
            fluctuation_db = np.clip(fluctuation_db, -8.0, 8.0)
            return base_rcs * (10 ** (fluctuation_db / 10.0))
        elif fluctuation_model == "sw2":
            fluctuation_db = np.random.normal(0, 3.0)
            return base_rcs * (10 ** (fluctuation_db / 10.0))
        elif fluctuation_model == "sw3":
            fluctuation_db = np.random.normal(0, 1.5)
            return base_rcs * (10 ** (fluctuation_db / 10.0))
        else:
            noise = np.random.normal(0, 3)
            return base_rcs * (10 ** (noise / 10.0))

    def rcs_to_dbsm(self, rcs_m2: float) -> float:
        return 10 * np.log10(rcs_m2) if rcs_m2 > 0 else -999.0


CONVENTIONAL_AIRCRAFT: Dict[str, RCSProfile] = {
    "mig21": RCSProfile(
        name="MiG-21 Fishbed",
        nose_on_m2=0.8,
        tail_on_m2=1.5,
        beam_m2=5.0,
        quartering_m2=2.0,
        description="Small delta-wing fighter, modest RCS",
    ),
    "mig25": RCSProfile(
        name="MiG-25 Foxbat",
        nose_on_m2=8.0,
        tail_on_m2=12.0,
        beam_m2=25.0,
        quartering_m2=15.0,
        description="Large high-speed interceptor, significant RCS from size",
    ),
    "f4": RCSProfile(
        name="F-4 Phantom II",
        nose_on_m2=3.0,
        tail_on_m2=4.0,
        beam_m2=10.0,
        quartering_m2=6.0,
        description="Heavy naval fighter, moderate RCS",
    ),
    "tu95": RCSProfile(
        name="Tu-95 Bear",
        nose_on_m2=20.0,
        tail_on_m2=30.0,
        beam_m2=150.0,
        quartering_m2=80.0,
        description="Large turboprop bomber, very high RCS from contra-rotating props",
    ),
    "b52": RCSProfile(
        name="B-52 Stratofortress",
        nose_on_m2=50.0,
        tail_on_m2=70.0,
        beam_m2=200.0,
        quartering_m2=100.0,
        description="Large strategic bomber, extremely high RCS",
    ),
    "tu22": RCSProfile(
        name="Tu-22 Blinder",
        nose_on_m2=2.0,
        tail_on_m2=3.0,
        beam_m2=15.0,
        quartering_m2=8.0,
        description="Medium bomber, reduced RCS from area ruling",
    ),
    "su7": RCSProfile(
        name="Su-7 Fitter",
        nose_on_m2=1.5,
        tail_on_m2=2.0,
        beam_m2=6.0,
        quartering_m2=3.0,
        description="Swept-wing fighter-bomber",
    ),
    "su15": RCSProfile(
        name="Su-15 Flagon",
        nose_on_m2=1.8,
        tail_on_m2=2.5,
        beam_m2=7.0,
        quartering_m2=4.0,
        description="Twin-engined interceptor",
    ),
    "f104": RCSProfile(
        name="F-104 Starfighter",
        nose_on_m2=0.5,
        tail_on_m2=0.8,
        beam_m2=4.0,
        quartering_m2=2.0,
        description="Needle-nose fighter, small frontal RCS",
    ),
    "f111": RCSProfile(
        name="F-111 Aardvark",
        nose_on_m2=2.0,
        tail_on_m2=3.0,
        beam_m2=12.0,
        quartering_m2=6.0,
        description="Swing-wing strike aircraft",
    ),
    "a6": RCSProfile(
        name="A-6 Intruder",
        nose_on_m2=4.0,
        tail_on_m2=5.0,
        beam_m2=15.0,
        quartering_m2=8.0,
        description="Carrier-based attack aircraft",
    ),
    "s3": RCSProfile(
        name="S-3 Viking",
        nose_on_m2=1.5,
        tail_on_m2=2.0,
        beam_m2=8.0,
        quartering_m2=4.0,
        description="Carrier-based ASW aircraft, low-RCS design",
    ),
    "e3": RCSProfile(
        name="E-3 Sentry AWACS",
        nose_on_m2=400.0,
        tail_on_m2=500.0,
        beam_m2=800.0,
        quartering_m2=600.0,
        description="AWACS aircraft with enormous rotodome",
    ),
    "p3": RCSProfile(
        name="P-3 Orion",
        nose_on_m2=15.0,
        tail_on_m2=20.0,
        beam_m2=60.0,
        quartering_m2=35.0,
        description="Maritime patrol aircraft",
    ),
    "kc135": RCSProfile(
        name="KC-135 Stratotanker",
        nose_on_m2=25.0,
        tail_on_m2=35.0,
        beam_m2=120.0,
        quartering_m2=70.0,
        description="Aerial refueling tanker",
    ),
}

STEALTH_AIRCRAFT: Dict[str, RCSProfile] = {
    "f117": RCSProfile(
        name="F-117 Nighthawk",
        nose_on_m2=0.0001,
        tail_on_m2=0.0003,
        beam_m2=0.005,
        quartering_m2=0.001,
        description="First operational stealth fighter, extremely low RCS nose-on",
    ),
    "haveblue": RCSProfile(
        name="Have Blue",
        nose_on_m2=0.00005,
        tail_on_m2=0.0001,
        beam_m2=0.001,
        quartering_m2=0.0003,
        description="F-117 technology demonstrator",
    ),
}

TRANSPORT_AIRCRAFT: Dict[str, RCSProfile] = {
    "c130": RCSProfile(
        name="C-130 Hercules",
        nose_on_m2=8.0,
        tail_on_m2=10.0,
        beam_m2=40.0,
        quartering_m2=20.0,
        description="Tactical transport aircraft",
    ),
    "c141": RCSProfile(
        name="C-141 Starlifter",
        nose_on_m2=20.0,
        tail_on_m2=25.0,
        beam_m2=80.0,
        quartering_m2=45.0,
        description="Strategic airlifter",
    ),
    "an12": RCSProfile(
        name="An-12 Cub",
        nose_on_m2=12.0,
        tail_on_m2=15.0,
        beam_m2=50.0,
        quartering_m2=30.0,
        description="Soviet transport aircraft",
    ),
}

HELICOPTERS: Dict[str, RCSProfile] = {
    "mi24": RCSProfile(
        name="Mi-24 Hind",
        nose_on_m2=3.0,
        tail_on_m2=4.0,
        beam_m2=8.0,
        quartering_m2=5.0,
        description="Soviet attack helicopter, blade modulation",
    ),
    "uh1": RCSProfile(
        name="UH-1 Iroquois",
        nose_on_m2=1.5,
        tail_on_m2=2.0,
        beam_m2=4.0,
        quartering_m2=2.5,
        description="Utility helicopter",
    ),
}

ALL_AIRCRAFT = {}
ALL_AIRCRAFT.update(CONVENTIONAL_AIRCRAFT)
ALL_AIRCRAFT.update(STEALTH_AIRCRAFT)
ALL_AIRCRAFT.update(TRANSPORT_AIRCRAFT)
ALL_AIRCRAFT.update(HELICOPTERS)


def get_rcs(
    aircraft_type: str, aspect_angle_deg: float = 0.0, with_scintillation: bool = True
) -> float:
    if aircraft_type.lower() not in ALL_AIRCRAFT:
        raise ValueError(f"Unknown aircraft type: {aircraft_type}")

    profile = ALL_AIRCRAFT[aircraft_type.lower()]

    if with_scintillation:
        return profile.rcs_with_scintillation(aspect_angle_deg)
    else:
        return profile.rcs_at_aspect(aspect_angle_deg)


def list_aircraft() -> list:
    return list(ALL_AIRCRAFT.keys())


def get_aircraft_info(aircraft_type: str) -> Dict:
    if aircraft_type.lower() not in ALL_AIRCRAFT:
        raise ValueError(f"Unknown aircraft type: {aircraft_type}")

    profile = ALL_AIRCRAFT[aircraft_type.lower()]
    return {
        "name": profile.name,
        "nose_on_m2": profile.nose_on_m2,
        "tail_on_m2": profile.tail_on_m2,
        "beam_m2": profile.beam_m2,
        "quartering_m2": profile.quartering_m2,
        "description": profile.description,
        "is_stealth": aircraft_type.lower() in STEALTH_AIRCRAFT,
    }
