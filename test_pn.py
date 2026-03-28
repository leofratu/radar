from typing import Tuple, Dict, List
import math
from targets.aircraft import Target
from weapons.missile import WeaponsManager


def test_pn_loop():
    wm = WeaponsManager()
    t = Target(1, "mig21", (15000, 15000, 5000), (-300, -300, 0), 225)
    targets = {1: t}
    mid = wm.launch(1, (0, 0, 0))

    print(f"Time 0s: Target at {t.x_m:.0f}, {t.y_m:.0f}, {t.z_m:.0f}")
    for i in range(40):
        t.update(1.0)
        wm.update(1.0, targets)
        m = wm.missiles[mid]
        print(
            f"Time {i + 1}s: Msl Pos: ({m.x_m:.0f}, {m.y_m:.0f}, {m.z_m:.0f}) Vel: {m.get_velocity():.0f}m/s Dist: {m.distance_to_target_m:.0f}m State: {m.state}"
        )
        if m.state in ["DETONATED", "MISSED"]:
            break


if __name__ == "__main__":
    test_pn_loop()
