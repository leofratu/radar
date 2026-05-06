from core.simulation import RadarSimulation


class CapturingTUI:
    def __init__(self) -> None:
        self.messages = []

    def add_message(self, message: str) -> None:
        self.messages.append(message)


def test_seeded_simulation_startup_is_deterministic() -> None:
    sim_a = RadarSimulation(seed=123)
    sim_b = RadarSimulation(seed=123)

    storms_a = [(round(s.x_m), round(s.y_m), round(s.radius_m)) for s in sim_a.weather.storms]
    storms_b = [(round(s.x_m), round(s.y_m), round(s.radius_m)) for s in sim_b.weather.storms]

    assert storms_a == storms_b
    assert sim_a.tm.count() == sim_b.tm.count() == 4


def test_fcr_rejects_out_of_range_lock_command() -> None:
    sim = RadarSimulation(seed=123)
    sim.tui = CapturingTUI()
    sim.tm.clear_all()
    target = sim.tm.spawn_at_position("f117", 220, 0, 25000, 180, 450)

    sim.process_command(f"lock {target.id}")

    assert sim.fcr.tracking_target_id is None
    assert any("cannot lock" in message for message in sim.tui.messages)


def test_slash_help_and_missile_command_messages() -> None:
    sim = RadarSimulation(seed=123)
    sim.tui = CapturingTUI()

    sim.process_command("/")
    sim.process_command("/ missile select erint")

    assert any("missile select" in message for message in sim.tui.messages)
    assert sim.weapons.selected_variant.name == "erint"
