from typing import List, Dict, Tuple, Optional
import numpy as np
import math
import time


class PPIDisplay:
    def __init__(self, range_nm: float = 200.0, num_range_rings: int = 4):
        self.range_nm = range_nm
        self.range_scale_nm = range_nm
        self.num_range_rings = num_range_rings
        self.sweep_angle_deg = 0.0
        self.phosphor_persistence_sec = 8.0
        self.hits: List[Dict] = []
        self.gain_pct = 80
        self.mti_enabled = False

    def add_hit(
        self, range_m: float, bearing_deg: float, snr_db: float, target_id: int = None
    ):
        now = time.time()
        brightness_char = self._snr_to_char(snr_db)
        self.hits.append(
            {
                "range_m": range_m,
                "bearing_deg": bearing_deg,
                "snr_db": snr_db,
                "brightness": brightness_char,
                "timestamp": now,
                "target_id": target_id,
            }
        )

    def _snr_to_char(self, snr_db: float) -> str:
        if snr_db < 6:
            return " "
        elif snr_db < 10:
            return "·"
        elif snr_db < 15:
            return "+"
        elif snr_db < 20:
            return "*"
        elif snr_db < 25:
            return "#"
        else:
            return "█"

    def _clear_old_hits(self):
        now = time.time()
        self.hits = [
            h
            for h in self.hits
            if (now - h["timestamp"]) < self.phosphor_persistence_sec
        ]

    def set_range(self, range_nm: float):
        self.range_scale_nm = range_nm

    def set_gain(self, gain_pct: int):
        self.gain_pct = max(0, min(100, gain_pct))

    def set_sweep_angle(self, angle_deg: float):
        self.sweep_angle_deg = angle_deg % 360

    def clear_screen(self):
        self.hits.clear()
