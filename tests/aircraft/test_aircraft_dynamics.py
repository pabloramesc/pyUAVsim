"""Test independent aircraft state propagation."""

import pickle
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from pyuavsim.aircraft import (
    AircraftDynamics,
    AircraftState,
    ActuatorCommands,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.environment import EnvironmentConditions, ISAAtmosphere
from pyuavsim.estimation import IdealFilter
from pyuavsim.math.rotation import rot_matrix_zyx
from pyuavsim.sensors.gps import GPS, GPSParams


@pytest.mark.parametrize("use_quat", [False, True])
def test_independent_states(use_quat):
    params_file = Path(__file__).resolve().parents[2] / "config/aerosonde_parameters.yaml"
    params = load_airframe_parameters_from_yaml(params_file)
    aircraft = AircraftDynamics(params, use_quat=use_quat)
    state, control = aircraft.trim(25.0, verbose=False)
    initial_x = state.x.copy()
    np.testing.assert_allclose(state.x_dot[:3], state.ned_velocity)
    np.testing.assert_array_equal(state.x_dot[3:], np.zeros_like(state.x_dot[3:]))
    np.testing.assert_allclose(
        state.x_dot,
        aircraft.state_derivatives(state.x, aircraft.forces_moments(state, control)),
        atol=1e-5,
    )

    other_x = initial_x.copy()
    other_x[2] = -1500.0
    other_state = AircraftState(
        other_x, use_quat=use_quat,
        env=EnvironmentConditions(
            ISAAtmosphere().sample(1500.0), np.array([2.0, 1.0, 0.0])
        ),
    )
    other_control = ActuatorCommands(np.array([0.0, 0.0, 0.0, 0.5]))

    first = aircraft.update(state, control, 0.01)
    other = aircraft.update(other_state, other_control, 0.02)
    repeated = aircraft.update(state, control, 0.01)

    assert first is not state
    assert aircraft.use_quat == use_quat
    np.testing.assert_array_equal(state.x, initial_x)
    np.testing.assert_array_equal(other_state.x, other_x)
    np.testing.assert_allclose(first.x, repeated.x)
    np.testing.assert_allclose(first.x_dot, repeated.x_dot)
    np.testing.assert_array_equal(other.wind, other_state.wind)
    assert other.rho < first.rho
    assert not np.shares_memory(first.x, state.x)


@pytest.mark.parametrize("use_quat", [False, True])
def test_update_uses_supplied_environment_conditions(use_quat):
    params_file = Path(__file__).resolve().parents[2] / "config/aerosonde_parameters.yaml"
    aircraft = AircraftDynamics(load_airframe_parameters_from_yaml(params_file), use_quat)
    state, control = aircraft.trim(25.0, verbose=False)
    conditions = EnvironmentConditions(
        ISAAtmosphere().sample(1500.0), np.array([3.0, 2.0, 1.0])
    )
    local_state = AircraftState(state.x, state.x_dot, use_quat=use_quat, env=conditions)
    expected = aircraft.update(local_state, control, 0.01)
    actual = aircraft.update(state, control, 0.01, env=conditions)

    np.testing.assert_allclose(actual.x, expected.x)
    np.testing.assert_allclose(actual.x_dot, expected.x_dot)
    assert actual.env is conditions
    assert actual.rho < state.rho
    np.testing.assert_array_equal(state.wind, np.zeros(3))


@pytest.mark.parametrize("use_quat", [False, True])
@pytest.mark.parametrize(
    "gamma,R_orb",
    [(0.0, np.inf), (0.17, np.inf), (0.0, 100.0), (0.17, 100.0), (-0.17, -100.0)],
)
def test_trim_initial_position_yaw_and_derivative(use_quat, gamma, R_orb):
    params_file = Path(__file__).resolve().parents[2] / "config/aerosonde_parameters.yaml"
    params = load_airframe_parameters_from_yaml(params_file)
    aircraft = AircraftDynamics(params, use_quat=use_quat)
    pos_ned = np.array([100.0, 200.0, -1500.0])
    yaw = 1.2

    state, control = aircraft.trim(
        25.0, gamma, R_orb, verbose=False, pos_ned=pos_ned, yaw=yaw
    )

    np.testing.assert_array_equal(state.ned_position, pos_ned)
    assert state.yaw == pytest.approx(yaw)
    assert state.airspeed == pytest.approx(25.0)
    assert state.path_angle == pytest.approx(gamma, abs=1e-8)
    assert state.beta == pytest.approx(0.0)
    assert state.roll_rate == pytest.approx(0.0, abs=1e-12)
    assert state.pitch_rate == pytest.approx(0.0, abs=1e-12)
    assert state.yaw_rate == pytest.approx(25.0 * np.cos(gamma) / R_orb)
    assert 0.0 <= control.throttle <= 1.0
    np.testing.assert_allclose(state.x_dot[:3], state.ned_velocity)
    np.testing.assert_array_equal(state.x_dot[3:6], np.zeros(3))
    np.testing.assert_array_equal(state.x_dot[-3:], np.zeros(3))
    np.testing.assert_allclose(
        state.x_dot,
        aircraft.state_derivatives(state.x, aircraft.forces_moments(state, control)),
        atol=1e-5,
    )


def test_trim_warns_when_equilibrium_is_unreachable():
    params_file = Path(__file__).resolve().parents[2] / "config/aerosonde_parameters.yaml"
    params = load_airframe_parameters_from_yaml(params_file)
    aircraft = AircraftDynamics(params)

    # This descending turn requires more drag than the propeller can provide.
    with pytest.warns(RuntimeWarning, match="did not reach equilibrium"):
        state, control = aircraft.trim(
            20.0, np.deg2rad(-10.0), -100.0, verbose=False,
            pos_ned=[0.0, 0.0, -100.0],
        )

    derivative = aircraft.state_derivatives(state.x, aircraft.forces_moments(state, control))
    assert np.linalg.norm(derivative[3:6]) > 0.1


def test_state_snapshot_is_frozen_and_independent():
    x = np.zeros(13)
    x[6] = 1.0
    x_dot = np.zeros(13)
    wind = np.zeros(3)
    state = AircraftState(
        x=x, x_dot=x_dot, use_quat=True, env=EnvironmentConditions(wind=wind)
    )

    x[0] = 100.0
    x_dot[0] = 5.0
    wind[0] = 10.0
    assert state.pn == 0.0
    assert state.x_dot[0] == 0.0
    assert state.wind[0] == 0.0
    assert state.R_vb is state.R_vb
    assert state.R_wb is state.R_wb
    assert state.R_sb is state.R_sb

    restored = pickle.loads(pickle.dumps(state))
    np.testing.assert_array_equal(restored.x, state.x)
    np.testing.assert_array_equal(restored.x_dot, state.x_dot)
    np.testing.assert_array_equal(restored.wind, state.wind)
    with pytest.raises(FrozenInstanceError):
        state.x_dot = x_dot
    assert not np.shares_memory(restored.x, state.x)

    new_state = AircraftState(
        x=x, x_dot=x_dot, use_quat=state.use_quat, env=EnvironmentConditions(wind=wind)
    )
    assert new_state.pn == 100.0
    assert new_state.x_dot[0] == 5.0
    assert new_state.wind[0] == 10.0
    assert new_state.R_vb is not state.R_vb


def test_state_constructor_defaults_and_validation():
    state = AircraftState(use_quat=True)
    np.testing.assert_array_equal(state.quaternions, [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(state.x_dot, np.zeros(13))
    np.testing.assert_array_equal(state.wind, np.zeros(3))

    with pytest.raises(ValueError, match="shape"):
        AircraftState(np.zeros(12), use_quat=True)
    with pytest.raises(ValueError, match="shape"):
        AircraftState(x_dot=np.zeros(13))
    with pytest.raises(ValueError, match="shape"):
        EnvironmentConditions(wind=np.zeros(2))

    constructed = AircraftState(state.x, state.x_dot, True, env=state.env)
    assert not np.shares_memory(constructed.x, state.x)


@pytest.mark.parametrize("vd", [-12.0, 0.0, 12.0])
def test_horizontal_groundspeed_matches_estimates_and_gps(vd):
    x = np.zeros(12)
    x[6:9] = [0.2, 0.3, 0.4]
    x[3:6] = rot_matrix_zyx(x[6:9]) @ np.array([3.0, 4.0, vd])
    state = AircraftState(x)

    assert state.groundspeed == pytest.approx(5.0)
    assert state.path_angle == pytest.approx(np.arctan2(-vd, 5.0))
    assert IdealFilter().update(state).groundspeed == state.groundspeed
    ideal, _ = GPS(GPSParams()).measure(state, t=0.0)
    assert ideal[3] == state.groundspeed


@pytest.mark.parametrize("vd", [-10.0, 0.0, 10.0])
def test_flight_path_angle_at_zero_groundspeed(vd):
    x = np.zeros(12)
    x[5] = vd
    state = AircraftState(x)
    assert state.groundspeed == 0.0
    assert state.path_angle == pytest.approx(np.arctan2(-vd, 0.0))
