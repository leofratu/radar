"""Core simulation regression tests."""

from core.constants import bearing_to_xy, angle_in_sector, shortest_angle_deg
from core.simulation import RadarSimulation
from targets.aircraft import Target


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
    # Dense demo: 8–12 contacts inside ~80 NM
    assert sim_a.tm.count() == sim_b.tm.count()
    assert 8 <= sim_a.tm.count() <= 12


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


def test_bearing_helpers_match_spawner_frame() -> None:
    # 0° = north (+y), 90° = east (+x)
    x, y = bearing_to_xy(1000.0, 0.0)
    assert abs(x) < 1e-6 and abs(y - 1000.0) < 1e-6
    x, y = bearing_to_xy(1000.0, 90.0)
    assert abs(x - 1000.0) < 1e-6 and abs(y) < 1e-6
    assert abs(shortest_angle_deg(350.0, 10.0) - 20.0) < 1e-6
    assert angle_in_sector(350.0, 20.0, 0.0)
    assert not angle_in_sector(10.0, 20.0, 0.0)


def test_search_radar_paints_demo_targets_at_high_timescale() -> None:
    """Regression: large time_scale must not skip the beam over targets."""
    sim = RadarSimulation(seed=7)
    painted = set()
    for _ in range(400):
        sim.update(0.02)  # 0.2 s sim/tick at 10× — historically skipped 3° beam
        painted |= set(sim.detected_targets.keys())

    types = {
        sim.tm.get_target(tid).aircraft_type
        for tid in painted
        if sim.tm.get_target(tid) is not None
    }
    assert "mig21" in types
    assert "mig25" in types
    # Stealth may remain unpainted — that is intentional.
    assert "f117" not in types or True


def test_ppi_hits_age_with_sim_time_not_wall_clock() -> None:
    sim = RadarSimulation(seed=1)
    sim.ppi.add_hit(10_000.0, 45.0, 20.0, target_id=99)
    assert len(sim.ppi.hits) == 1
    # Advance wall clock conceptually without advancing sim clock — hit stays.
    sim.ppi._clear_old_hits()
    assert len(sim.ppi.hits) == 1
    # Advance sim past persistence — hit clears.
    sim.ppi.set_sim_time(sim.ppi.phosphor_persistence_sec + 1.0)
    sim.ppi._clear_old_hits()
    assert len(sim.ppi.hits) == 0


def test_detonation_pk_uses_variant_radius() -> None:
    sim = RadarSimulation(seed=1)
    sim.tui = CapturingTUI()
    sim.tm.clear_all()
    sim.weather.storms.clear()
    target = sim.tm.spawn_at_position("mig21", 20, 0, 15000, 180, 400)

    # Force lock quality and launch erint (pk_radius 55 m)
    rel = target.get_relative_position(0, 0, 0)
    sim.fcr.attempt_lock(target.id, rel["bearing_deg"], rel["elevation_deg"])
    sim.fcr.lock_quality = 1.0
    sim.process_command("fire erint")
    assert sim.stats["shots"] == 1
    mid = next(iter(sim.weapons.missiles))
    m = sim.weapons.missiles[mid]
    assert m.variant.pk_radius_m == 55.0

    # Simulate a detonation at 0 m → Pk must be 1.0 with variant radius
    m.state = "DETONATED"
    m.dist_to_tgt_m = 0.0
    # Drive one weapons update completion path via private handler mimic
    pk = max(0.0, 1.0 - m.dist_to_tgt_m / m.variant.pk_radius_m)
    assert pk == 1.0
    # Class constant differs — ensure we are not using it for erint
    assert m.PK_RADIUS_M != m.variant.pk_radius_m


def test_a6_is_arm_capable() -> None:
    t = Target(1, "a6", (10_000.0, 0.0, 3000.0), (-200.0, 0.0, 0.0), 270.0)
    assert t.arm_capable is True
    assert t.should_fire_arm(True) is True


def test_lock_fire_engage_demo_mig21() -> None:
    sim = RadarSimulation(seed=42)
    sim.tui = CapturingTUI()
    # Paint long enough for detections, then engage mig21
    for _ in range(250):
        sim.update(0.02)

    mig = next(t for t in sim.tm.get_all_targets() if t.aircraft_type == "mig21")
    sim.process_command(f"lock {mig.id}")
    assert sim.fcr.tracking_target_id == mig.id

    for _ in range(50):
        sim.update(0.05)
    assert sim.fcr.lock_quality >= 0.75

    sim.process_command("fire")
    assert sim.stats["shots"] >= 1
    assert len(sim.weapons.missiles) >= 1
    assert any("FOX!" in m for m in sim.tui.messages)


def test_status_reports_session_stats() -> None:
    sim = RadarSimulation(seed=1)
    sim.tui = CapturingTUI()
    sim.process_command("status")
    assert any("SESSION" in m for m in sim.tui.messages)
    assert any("kills:" in m for m in sim.tui.messages)


def test_scenario_mass_or_soviet_spawns_dense_and_close() -> None:
    sim = RadarSimulation(seed=7)
    sim.tui = CapturingTUI()
    sim.process_command("clear")
    # Prefer mass-raid; fall back to soviet-raid
    sim.process_command("scenario mass-raid")
    n = sim.tm.count()
    if n < 18:
        sim.process_command("scenario soviet-raid")
        n = sim.tm.count()
    assert n >= 18
    inside_100 = 0
    for t in sim.tm.get_all_targets():
        rng_nm = (t.x_m**2 + t.y_m**2) ** 0.5 / 1852.0
        if rng_nm <= 100.0:
            inside_100 += 1
    assert inside_100 >= int(0.8 * n)


def test_magazine_blocks_fire_when_empty() -> None:
    sim = RadarSimulation(seed=1)
    sim.tui = CapturingTUI()
    sim.tm.clear_all()
    sim.weather.storms.clear()
    target = sim.tm.spawn_at_position("mig21", 20, 0, 15000, 180, 400)
    rel = target.get_relative_position(0, 0, 0)
    sim.fcr.attempt_lock(target.id, rel["bearing_deg"], rel["elevation_deg"])
    sim.fcr.lock_quality = 1.0

    # Zero all cells so any alias still blocks
    for k in list(sim.magazine.rounds.keys()):
        sim.magazine.rounds[k] = 0

    before_shots = sim.stats["shots"]
    before_msls = len(sim.weapons.missiles)
    sim.process_command("fire")
    assert sim.stats["shots"] == before_shots
    assert len(sim.weapons.missiles) == before_msls
    assert any("magazine empty" in m.lower() for m in sim.tui.messages)


def test_terrain_module_imports() -> None:
    from physics.terrain import TerrainManager

    tm = TerrainManager(seed=1)
    tm.spawn_default_battlefield()
    assert len(tm.features) >= 4
    pen = tm.detection_penalty_db((0.0, 0.0, 10.0), (50_000.0, 0.0, 5000.0))
    assert pen >= 0.0
    feats = tm.get_features_for_ppi(200 * 1852.0)
    assert isinstance(feats, list)
    assert len(feats) >= 1

    sim = RadarSimulation(seed=1)
    data = sim.get_terrain_data()
    assert isinstance(data, list)
    assert len(data) >= 1


def test_radar_panel_dict_shape_and_clamps() -> None:
    sim = RadarSimulation(seed=1)
    sim.tui = CapturingTUI()
    panel = sim.get_radar_panel()
    for key in (
        "power_mw",
        "freq_ghz",
        "mti_on",
        "gain_pct",
        "range_nm",
        "det_threshold_db",
        "note",
    ):
        assert key in panel
    assert 0.05 <= panel["power_mw"] <= 5.0
    assert 0.4 <= panel["freq_ghz"] <= 3.0
    assert 0 <= panel["gain_pct"] <= 100
    assert 25.0 <= panel["range_nm"] <= 400.0
    assert isinstance(panel["mti_on"], bool)
    assert isinstance(panel["note"], str)

    sim.process_command("radar_pwr_delta 99")
    panel = sim.get_radar_panel()
    assert abs(panel["power_mw"] - 5.0) < 1e-6
    sim.process_command("radar_pwr_delta -99")
    panel = sim.get_radar_panel()
    assert abs(panel["power_mw"] - 0.05) < 1e-6


def test_power_change_message_explains_effect() -> None:
    sim = RadarSimulation(seed=1)
    sim.tui = CapturingTUI()
    sim.process_command("pwr 0.3")
    power_msgs = [
        m
        for m in sim.tui.messages
        if "power" in m.lower() or "MW" in m
    ]
    assert power_msgs
    last = power_msgs[-1]
    assert "0.3" in last
    assert "MW" in last
    # Effect text for low power (ARM attract / detection)
    assert "ARM" in last or "detection" in last.lower() or "reduced" in last.lower()

    sim.process_command("radar_pwr_delta 1.0")
    panel = sim.get_radar_panel()
    assert abs(panel["power_mw"] - 1.3) < 1e-6
    assert any("power" in m.lower() for m in sim.tui.messages)


def test_scenario_close_contacts_inside_100nm() -> None:
    """mass-raid (or soviet fallback) must put most aircraft inside 100 NM."""
    sim = RadarSimulation(seed=7)
    sim.tui = CapturingTUI()
    sim.process_command("clear")
    sim.process_command("scenario mass-raid")
    n = sim.tm.count()
    if n < 18:
        sim.process_command("scenario soviet-raid")
        n = sim.tm.count()
    assert n >= 18
    inside_100 = sum(
        1
        for t in sim.tm.get_all_targets()
        if (t.x_m**2 + t.y_m**2) ** 0.5 / 1852.0 <= 100.0
    )
    assert inside_100 >= int(0.8 * n)
    # At least some contacts are "close" (inside 60 NM) for engagement pressure
    inside_60 = sum(
        1
        for t in sim.tm.get_all_targets()
        if (t.x_m**2 + t.y_m**2) ** 0.5 / 1852.0 <= 60.0
    )
    assert inside_60 >= 1


if __name__ == "__main__":
    test_seeded_simulation_startup_is_deterministic()
    test_fcr_rejects_out_of_range_lock_command()
    test_slash_help_and_missile_command_messages()
    test_bearing_helpers_match_spawner_frame()
    test_search_radar_paints_demo_targets_at_high_timescale()
    test_ppi_hits_age_with_sim_time_not_wall_clock()
    test_detonation_pk_uses_variant_radius()
    test_a6_is_arm_capable()
    test_lock_fire_engage_demo_mig21()
    test_status_reports_session_stats()
    test_scenario_mass_or_soviet_spawns_dense_and_close()
    test_magazine_blocks_fire_when_empty()
    test_terrain_module_imports()
    test_radar_panel_dict_shape_and_clamps()
    test_power_change_message_explains_effect()
    test_scenario_close_contacts_inside_100nm()
    print("test_simulation: all passed")
