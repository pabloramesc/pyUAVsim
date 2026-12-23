from pathlib import Path

import numpy as np
import pytest

from pyuavsim import FixedWing, Simulator, WaypointMission
from pyuavsim.actuators import ActuatorState, ActuatorSystem
from pyuavsim.autopilot import Autopilot
from pyuavsim.environment import Environment
from pyuavsim.estimation import FullStateEKF, ModelInversionFilter
from pyuavsim.sensors.sensor_system import StandardSensorSystem


@pytest.fixture
def mission():
    path = Path(__file__).resolve().parents[2] / "config/go_waypoint.wp"
    return WaypointMission.from_file(path)


def test_high_level_mission_runs_with_default_components(mission, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sim = Simulator(FixedWing(model="aerosonde"), command_source=mission)
    assert isinstance(sim.estimator, FullStateEKF)
    assert isinstance(sim.controller, Autopilot)
    assert sim.state.airspeed == pytest.approx(25.0)
    assert isinstance(sim.actuator_state, ActuatorState)
    assert sim.actuator_state.propeller_speed > 0.0
    np.testing.assert_allclose(sim.actuator_state.controls.values, sim.trim_control.values)

    sim.step()
    assert sim.status.mode == "direct"
    np.testing.assert_allclose(sim.control.values, sim.trim_control.values)

    state = sim.run(duration=5.1)
    assert sim.clock.step == 511
    assert sim.status.mode == "navigation"
    assert np.isfinite(state.x).all()
    assert np.isfinite(sim.actuator_state.propeller_speed)
    assert sim.guidance.t == pytest.approx(sim.clock.time)


def test_configurable_simulator_uses_supplied_components(mission):
    vehicle = FixedWing(altitude=50.0)
    environment = Environment(atmosphere="isa")
    dynamics = vehicle.create_dynamics()
    sensors = StandardSensorSystem()
    estimator = ModelInversionFilter()
    actuators = ActuatorSystem()
    state, trim_control = vehicle.trim(dynamics, environment)
    config = vehicle.create_control_config(state, trim_control)
    controller = vehicle.create_controller(config, state, trim_control)
    guidance = vehicle.create_guidance(mission, config)

    sim = Simulator(
        vehicle, mission,
        environment=environment, dynamics=dynamics, sensors=sensors,
        estimator=estimator, guidance=guidance, controller=controller,
        actuators=actuators, dt=0.02, warmup=0.0,
    )
    assert sim.environment is environment
    assert sim.dynamics is dynamics
    assert sim.sensors is sensors
    assert sim.estimator is estimator
    assert sim.guidance is guidance
    assert sim.controller is controller
    assert sim.actuators is actuators
    assert sim.state.altitude == pytest.approx(50.0)

    sim.run(duration=0.1)
    assert sim.clock.step == 5
    assert sim.status.mode == "navigation"
    assert np.isfinite(sim.state.x).all()
    sim.run(duration=0.1)
    assert sim.clock.step == 10
