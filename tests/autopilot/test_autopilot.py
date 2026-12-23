from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.autopilot import (
    Autopilot, AutopilotConfig, FlightCommand, FlightControl,
)
from pyuavsim.estimation.estimation_filter import EstimatedState


def configured_gains():
    config = AutopilotConfig()
    config.kp_course_roll = 0.8
    config.ki_course_roll = 0.2
    config.kp_roll_aileron = 1.0
    config.kp_altitude_pitch = 0.01
    config.ki_altitude_pitch = 0.001
    config.kp_pitch_elevator = 1.5
    config.kp_airspeed_throttle = 0.03
    config.ki_airspeed_throttle = 0.01
    return config


def test_actuator_commands_are_frozen_and_copy_input():
    values = np.array([2.0, -2.0, 0.1, 1.5])
    control = ActuatorCommands(values=values)
    values[0] = 0.0
    assert control.aileron == pytest.approx(2.0)
    assert control.elevator == pytest.approx(-2.0)
    assert control.throttle == pytest.approx(1.5)
    with pytest.raises(FrozenInstanceError):
        control.values = np.zeros(4)


def test_actuator_commands_named_channels():
    commands = ActuatorCommands(aileron=0.1, elevator=-0.2, rudder=0.3, throttle=0.4)
    assert commands.aileron == pytest.approx(0.1)
    assert commands.elevator == pytest.approx(-0.2)
    assert commands.rudder == pytest.approx(0.3)
    assert commands.throttle == pytest.approx(0.4)
    np.testing.assert_allclose(commands.values, [0.1, -0.2, 0.3, 0.4])


def estimated_state():
    return EstimatedState(
        roll=0.1,
        pitch=0.02,
        yaw=0.0,
        p=0.01,
        q=0.02,
        r=0.03,
        airspeed=25.0,
        altitude=50.0,
        pn=0.0,
        pe=0.0,
        pd=-50.0,
        groundspeed=25.0,
        course_angle=0.0,
    )


def test_estimated_state_feedback_matches_existing_control_laws():
    config = configured_gains()
    autopilot = Autopilot(config)
    reference = FlightControl(config)
    state = estimated_state()
    commands = FlightCommand(course=0.3, altitude=55.0, airspeed=27.0)

    for dt in (0.01, 0.02, 0.01):
        control, status = autopilot.update(state, commands, dt)
        roll = reference.course_hold_with_roll(commands.course, state.course_angle, dt)
        pitch = reference.altitude_hold_with_pitch(
            commands.altitude, state.altitude, dt
        )
        delta_a = reference.roll_hold_with_aileron(roll, state.roll, state.p)
        delta_e = reference.pitch_hold_with_elevator(
            pitch, state.pitch, state.q
        )
        delta_r = reference.yaw_damper_with_rudder(state.r, dt)
        delta_r += reference.turn_coordination_with_rudder(
            state.yaw_rate, state.groundspeed, state.roll, dt
        )
        delta_t = reference.airspeed_hold_with_throttle(
            commands.airspeed, state.airspeed, dt
        )
        np.testing.assert_allclose(control.values, [delta_a, delta_e, delta_r, delta_t])
        assert status.target_roll == pytest.approx(roll)
        assert status.target_pitch == pytest.approx(pitch)
        assert status.target_course == pytest.approx(commands.course)
        assert status.target_altitude == pytest.approx(commands.altitude)
        assert status.target_airspeed == pytest.approx(commands.airspeed)
        assert commands.roll is None and commands.pitch is None

    assert status.roll == pytest.approx(state.roll)
    assert status.altitude == pytest.approx(state.altitude)
    assert np.isnan(status.beta)


def test_modes_require_complete_references_and_reset_control_history():
    autopilot = Autopilot(configured_gains())
    state = estimated_state()
    commands = FlightCommand(course=0.3, altitude=55.0, airspeed=25.0)
    autopilot.update(state, commands, dt=0.01)
    assert autopilot.flight_control.pid_course_roll.prev_intg != 0.0

    with pytest.raises(ValueError, match="course"):
        autopilot.update(state, FlightCommand(), dt=0.01)

    autopilot.set_mode("stabilized")
    assert autopilot.flight_control.pid_course_roll.prev_intg == 0.0
    attitude = FlightCommand(roll=0.15, pitch=0.05, airspeed=30.0)
    control, status = autopilot.update(state, attitude, dt=0.01)
    reference = Autopilot(configured_gains(), mode="stabilized")
    np.testing.assert_allclose(control.values, reference.update(state, attitude, 0.01)[0].values)
    assert status.target_roll == pytest.approx(0.15)
    assert status.target_pitch == pytest.approx(0.05)
    assert status.target_airspeed == pytest.approx(30.0)
    assert np.isnan(status.target_course)
    assert np.isnan(status.target_altitude)
    with pytest.raises(ValueError, match="airspeed"):
        autopilot.update(state, FlightCommand(roll=0.15, pitch=0.05), dt=0.01)

    autopilot.set_mode("direct")
    commands = ActuatorCommands(aileron=0.1, elevator=-0.05, rudder=0.03, throttle=0.5)
    direct_control, direct_status = autopilot.update(state, FlightCommand(actuators=commands), 0.01)
    np.testing.assert_allclose(direct_control.values, commands.values)
    assert direct_status.mode == "direct"
    assert np.isnan(direct_status.target_roll)
    assert status.target_roll == pytest.approx(0.15)
    assert status.mode == "stabilized"
    with pytest.raises(ValueError, match="ActuatorCommands"):
        autopilot.update(state, attitude, 0.01)
    with pytest.raises(ValueError, match="Unsupported"):
        autopilot.set_mode("auto")


@pytest.mark.parametrize(
    ("mode", "missing_field"),
    [
        ("direct", "actuators"),
        ("stabilized", "roll"),
        ("stabilized", "pitch"),
        ("stabilized", "airspeed"),
        ("navigation", "course"),
        ("navigation", "altitude"),
        ("navigation", "airspeed"),
    ],
)
def test_missing_required_command_does_not_update_controller(mode, missing_field):
    autopilot = Autopilot(configured_gains(), mode=mode)
    reference = Autopilot(configured_gains(), mode=mode)
    state = estimated_state()
    command = FlightCommand(
        roll=0.15, pitch=0.05, course=0.3, altitude=55.0, airspeed=27.0,
        actuators=ActuatorCommands(throttle=0.5),
    )
    value = getattr(command, missing_field)
    setattr(command, missing_field, None)

    with pytest.raises(ValueError, match=missing_field):
        autopilot.update(state, command, 0.01)

    setattr(command, missing_field, value)
    actual, _ = autopilot.update(state, command, 0.01)
    expected, _ = reference.update(state, command, 0.01)
    np.testing.assert_allclose(actual.values, expected.values)


def test_reset_clears_all_controller_history():
    autopilot = Autopilot(configured_gains())
    state = estimated_state()
    commands = FlightCommand(course=0.3, altitude=55.0, airspeed=27.0)
    initial_output = autopilot.update(state, commands, dt=0.01)[0].values.copy()
    autopilot.update(state, commands, dt=0.02)
    assert autopilot.flight_control.pid_course_roll.prev_intg != 0.0

    autopilot.reset()
    assert not hasattr(autopilot, "control_deltas")
    assert not hasattr(autopilot, "status")
    assert autopilot.flight_control.xi_damper == 0.0
    assert autopilot.flight_control.pid_course_roll.prev_intg == 0.0
    np.testing.assert_allclose(
        autopilot.update(state, commands, dt=0.01)[0].values, initial_output
    )


def test_trim_initialization_sets_control_offsets_and_survives_mode_changes():
    autopilot = Autopilot(configured_gains(), mode="direct")
    x = np.zeros(12)
    x[3] = 25.0
    x[7] = 0.05
    state = AircraftState(x)
    trim = ActuatorCommands(aileron=0.01, elevator=-0.1, rudder=0.02, throttle=0.65)
    autopilot.initialize(state, trim)
    autopilot.set_mode("navigation")
    commands = FlightCommand(course=state.course_angle, altitude=state.altitude, airspeed=state.airspeed)

    for _ in range(2):
        control, status = autopilot.update(state, commands, dt=0.01)
        np.testing.assert_allclose(control.values, trim.values)
        assert status.target_pitch == pytest.approx(state.pitch)
        autopilot.reset()

    commands.airspeed -= 1.0
    control, _ = autopilot.update(state, commands, dt=0.01)
    assert 0.0 < control.throttle < trim.throttle


def test_control_outputs_use_configured_limits():
    config = configured_gains()
    config.min_aileron, config.max_aileron = -0.2, 1.0
    config.min_elevator, config.max_elevator = -0.3, 0.4
    config.min_rudder, config.max_rudder = -0.1, 0.15
    config.min_throttle, config.max_throttle = 0.2, 0.8
    initial = ActuatorCommands(np.array([1.2, -0.5, 0.3, 0.9]))
    autopilot = Autopilot(config, mode="direct")
    control, status = autopilot.update(estimated_state(), FlightCommand(actuators=initial), 0.01)
    np.testing.assert_allclose(control.values, [1.0, -0.3, 0.15, 0.8])
    autopilot.set_mode("stabilized")
    autopilot.flight_control.yaw_damper_with_rudder = lambda r, dt: 0.15
    autopilot.flight_control.turn_coordination_with_rudder = lambda *args: 0.15
    control, status = autopilot.update(estimated_state(), FlightCommand(roll=2.0, pitch=0.0, airspeed=25.0), 0.01)
    assert control.aileron == pytest.approx(1.0)
    assert control.rudder == pytest.approx(0.15)
    assert control.throttle >= 0.2


def test_true_state_feedback_and_zero_groundspeed():
    autopilot = Autopilot(configured_gains(), mode="stabilized")
    state = AircraftState()
    control, status = autopilot.update(state, FlightCommand(roll=0.1, pitch=0.0, airspeed=0.0), dt=0.01)
    assert np.isfinite(control.values).all()
    assert status.beta == pytest.approx(state.beta)
    x = state.x.copy()
    x[0] = 100.0
    new_state = AircraftState(x=x, x_dot=state.x_dot, use_quat=state.use_quat, env=state.env)
    assert new_state.pn == 100.0
    assert status.pos_ned[0] == 0.0
