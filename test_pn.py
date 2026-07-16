from targets.aircraft import Target
from weapons.missile import WeaponsManager


def zero_weather_attenuation(*args: float) -> float:
    return 0.0


class EmptyEWManager:
    def __init__(self) -> None:
        self.chaff_bundles = {}


def test_pn_loop() -> None:
    wm = WeaponsManager()
    target = Target(1, "mig21", (15000, 15000, 5000), (-300, -300, 0), 225)
    targets = {1: target}
    mid = wm.launch(1, (0, 0, 0))

    initial_distance = wm.missiles[mid].dist_to_tgt_m

    for _ in range(30):
        target.update(0.5)
        wm.update_missiles(
            0.5,
            targets,
            fcr_locked_id=1,
            weather_fn=zero_weather_attenuation,
            ew_manager=EmptyEWManager(),
            active_jammers=[],
        )
        missile = wm.missiles.get(mid)
        if missile is None or missile.state in ("DETONATED", "MISSED", "BLIND"):
            break

    missile = wm.missiles[mid]
    assert missile.flight_time_s > 0.0
    assert missile.speed() > 0.0
    assert missile.dist_to_tgt_m < initial_distance
    assert missile.state in ("SARH", "PITBULL", "DETONATED")


def test_launch_envelope_rejects_out_of_range_target() -> None:
    wm = WeaponsManager()
    target_pos = (120_000.0, 0.0, 5_000.0)

    can_launch, reason = wm.launch_envelope_status(target_pos, (0.0, 0.0, 0.0))

    assert not can_launch
    assert "out of range" in reason


def test_missile_variant_changes_envelope() -> None:
    wm = WeaponsManager()
    target_pos = (60_000.0, 0.0, 5_000.0)

    can_hawk, _ = wm.launch_envelope_status(target_pos, (0.0, 0.0, 0.0), "hawk")
    can_erint, reason = wm.launch_envelope_status(target_pos, (0.0, 0.0, 0.0), "erint")

    assert can_hawk
    assert not can_erint
    assert "out of range" in reason


def test_select_variant_applies_to_new_launches() -> None:
    wm = WeaponsManager()

    assert wm.select_variant("hawk-pip3")
    mid = wm.launch(1, (0.0, 0.0, 0.0))

    assert wm.missiles[mid].variant.name == "hawk-pip3"


if __name__ == "__main__":
    test_pn_loop()
    test_launch_envelope_rejects_out_of_range_target()
    test_missile_variant_changes_envelope()
    test_select_variant_applies_to_new_launches()
    print("test_pn: all passed")
