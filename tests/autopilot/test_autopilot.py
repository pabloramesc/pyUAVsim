from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.autopilot import (
    Autopilot, AutopilotConfig, FixedWingMixer, FlightCommand, FlightControl,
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


def test_fixed_wing_mixer_maps_named_channels():
    commands = FixedWingMixer().mix(0.1, -0.2, 0.3, 0.4)
    assert commands.aileron == pytest.approx(0.1)
    assert commands.elevator == pytest.approx(-0.2)
    assert commands.rudder == pytest.approx(0.3)
    assert commands.throttle == pytest.approx(0.4)
    np.testing.assert_allclose(commands.values, [0.1, -0.2, 0.3, 0.4])


def test_autopilot_uses_supplied_mixer():
    class CustomMixer(FixedWingMixer):
        def mix(self, roll, pitch, yaw, throttle):
            return ActuatorCommands(aileron=0.1, elevator=-0.2, rudder=0.05, throttle=0.5)

    autopilot = Autopilot(configured_gains(), mixer=CustomMixer())
    commands = autopilot.update(estimated_state(), FlightCommand(), 0.01)
    np.testing.assert_allclose(commands.values, [0.1, -0.2, 0.05, 0.5])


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
        control = autopilot.update(state, commands, dt)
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

    assert autopilot.status.roll == pytest.approx(state.roll)
    assert autopilot.status.altitude == pytest.approx(state.altitude)
    assert np.isnan(autopilot.status.beta)


def test_partial_commands_retain_targets_and_direct_attitude_is_supported():
    autopilot = Autopilot(configured_gains())
    state = estimated_state()
    first = autopilot.update(state, FlightCommand(course=0.3, altitude=55.0), dt=0.01)
    first_delta = first.values.copy()
    initial_roll_target = autopilot.status.target_roll

    new_state = replace(state, course_angle=0.2)
    autopilot.update(new_state, FlightCommand(), dt=0.01)
    assert autopilot.status.target_course == pytest.approx(0.3)
    assert autopilot.status.target_altitude == pytest.approx(55.0)
    assert autopilot.status.target_airspeed == pytest.approx(25.0)
    assert autopilot.status.target_roll < initial_roll_target
    np.testing.assert_array_equal(first.values, first_delta)

    autopilot.update(
        new_state, FlightCommand(roll=0.15, pitch=0.05, airspeed=30.0), dt=0.01
    )
    autopilot.update(new_state, FlightCommand(), dt=0.01)
    assert autopilot.status.target_roll == pytest.approx(0.15)
    assert autopilot.status.target_pitch == pytest.approx(0.05)
    assert autopilot.status.target_airspeed == pytest.approx(30.0)


def test_reset_clears_all_controller_history():
    initial_control = ActuatorCommands(np.array([0.0, -0.1, 0.0, 0.6]))
    autopilot = Autopilot(configured_gains(), initial_control)
    state = estimated_state()
    commands = FlightCommand(course=0.3, altitude=55.0, airspeed=27.0)
    initial_output = autopilot.update(state, commands, dt=0.01).values.copy()
    autopilot.update(state, commands, dt=0.02)
    assert autopilot.flight_control.pid_course_roll.prev_intg != 0.0

    autopilot.reset()
    np.testing.assert_allclose(autopilot.control_deltas.values, initial_control.values)
    assert autopilot.status.pos_ned is None
    assert autopilot.flight_control.xi_damper == 0.0
    assert autopilot.flight_control.pid_course_roll.prev_intg == 0.0
    np.testing.assert_allclose(
        autopilot.update(state, commands, dt=0.01).values, initial_output
    )


def test_control_outputs_use_configured_limits():
    config = configured_gains()
    config.min_aileron, config.max_aileron = -0.2, 1.0
    config.min_elevator, config.max_elevator = -0.3, 0.4
    config.min_rudder, config.max_rudder = -0.1, 0.15
    config.min_throttle, config.max_throttle = 0.2, 0.8
    initial = ActuatorCommands(np.array([1.2, -0.5, 0.3, 0.9]))
    autopilot = Autopilot(config, initial_control=initial)
    np.testing.assert_allclose(autopilot.control_deltas.values, [1.0, -0.3, 0.15, 0.8])
    assert autopilot.control_deltas.aileron == pytest.approx(1.0)
    autopilot.flight_control.yaw_damper_with_rudder = lambda r, dt: 0.15
    autopilot.flight_control.turn_coordination_with_rudder = lambda *args: 0.15
    control = autopilot.update(estimated_state(), FlightCommand(roll=2.0), 0.01)
    assert control.aileron == pytest.approx(1.0)
    assert control.rudder == pytest.approx(0.15)
    assert control.throttle >= 0.2
    autopilot.reset()
    np.testing.assert_allclose(autopilot.control_deltas.values, [1.0, -0.3, 0.15, 0.8])


def test_true_state_feedback_and_zero_groundspeed():
    autopilot = Autopilot(configured_gains())
    state = AircraftState()
    control = autopilot.update(state, FlightCommand(roll=0.1, pitch=0.0), dt=0.01)
    assert np.isfinite(control.values).all()
    assert autopilot.status.beta == pytest.approx(state.beta)
    x = state.x.copy()
    x[0] = 100.0
    new_state = AircraftState(x=x, x_dot=state.x_dot, wind=state.wind, use_quat=state.use_quat)
    assert new_state.pn == 100.0
    assert autopilot.status.pos_ned[0] == 0.0
