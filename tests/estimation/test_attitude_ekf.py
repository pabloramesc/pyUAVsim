"""Validate the uavbook attitude model and its use during controlled flight."""

from pathlib import Path

import numpy as np
import pytest

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand, OrbitPathFollower
from pyuavsim.environment import Environment
from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT as g
from pyuavsim.estimation import ModelInversionFilter
from pyuavsim.estimation.attitude_ekf import AttitudeEKF
from pyuavsim.math.kinematics import euler_kinematics
from pyuavsim.math.numeric_differentiation import jacobian
from pyuavsim.math.rotation import rot_matrix_zyx
from pyuavsim.sensors.sensor_system import StandardSensorSystem


def test_attitude_process_model_matches_euler_kinematics():
    ekf = AttitudeEKF()
    x = np.deg2rad([25.0, -10.0])
    u = np.array([0.1, 0.12, 0.25, 25.0])
    expected = euler_kinematics(np.r_[x, 0.0]) @ u[:3]
    np.testing.assert_allclose(ekf.f(x, u), expected[:2])


def test_attitude_measurement_model_matches_specific_force():
    ekf = AttitudeEKF()
    roll, pitch = np.deg2rad([25.0, 10.0])
    x = np.array([roll, pitch])
    u = np.array([0.1, 0.12, 0.25, 25.0])
    # The book approximates alpha = pitch, beta = 0 and body acceleration = 0.
    body_velocity = u[3] * np.array([np.cos(pitch), 0.0, np.sin(pitch)])
    gravity = rot_matrix_zyx(np.r_[x, 0.0]) @ np.array([0.0, 0.0, g])
    expected = np.cross(u[:3], body_velocity) - gravity
    np.testing.assert_allclose(ekf.h(x, u), expected)


@pytest.mark.parametrize("roll_deg,pitch_deg", [(25.0, 10.0), (-35.0, -15.0), (0.0, 0.0)])
def test_attitude_jacobians_match_numerical_derivatives(roll_deg, pitch_deg):
    ekf = AttitudeEKF()
    x = np.deg2rad([roll_deg, pitch_deg])
    u = np.array([0.1, 0.12, 0.25, 25.0])
    numerical_F = jacobian(lambda state: ekf.f(state, u), x)
    numerical_H = jacobian(lambda state: ekf.h(state, u), x)
    np.testing.assert_allclose(ekf.F_jacobian(x, u), numerical_F, atol=1e-6)
    np.testing.assert_allclose(ekf.H_jacobian(x, u), numerical_H, atol=2e-5)


def test_attitude_initialization_variable_timestep_and_reset():
    x0 = np.deg2rad([10.0, 0.0])
    P0 = np.eye(2) * 0.01
    ekf = AttitudeEKF(x0=x0, P0=P0)
    u = np.array([0.2, 0.0, 0.0, 25.0])
    ekf.predict(u, 0.01)
    predicted = ekf.predict(u, 0.04)
    np.testing.assert_allclose(predicted, x0 + [0.2 * 0.05, 0.0])
    ekf.reset()
    np.testing.assert_allclose(ekf.ekf.x, x0)
    np.testing.assert_allclose(ekf.ekf.P, P0)


def test_attitude_ekf_recovers_bank_in_coordinated_turn():
    ekf = AttitudeEKF()
    roll = np.deg2rad(30.0)
    x = np.array([roll, 0.0])
    airspeed = 25.0
    yaw_rate = g * np.tan(roll) / airspeed
    u = np.array([0.0, yaw_rate * np.sin(roll), yaw_rate * np.cos(roll), airspeed])
    # Specific force is purely vertical in an ideal coordinated level turn.
    z = np.array([0.0, 0.0, -g / np.cos(roll)])
    for _ in range(100):
        ekf.predict(u, 0.01)
        estimate = ekf.update(z, u)
    np.testing.assert_allclose(estimate, x, atol=np.deg2rad(0.1))


def test_attitude_ekf_improves_roll_estimation_during_orbit_tracking():
    params_file = Path(__file__).resolve().parents[2] / "config/aerosonde_parameters.yaml"
    params = load_airframe_parameters_from_yaml(params_file)
    aircraft = AircraftDynamics(params, use_quat=True)
    dt = 0.01
    airspeed, altitude, radius = 25.0, 100.0, 200.0
    center = np.array([0.0, 0.0, -altitude])
    environment = Environment(atmosphere="isa")
    state, control = aircraft.trim(
        Va=airspeed, pos_ned=center + [radius, 0.0, 0.0], yaw=np.pi / 2, verbose=False,
        atmosphere=environment.atmosphere.sample(altitude),
    )
    config = AutopilotConfig()
    config.calculate_control_gains(params, state, control)
    autopilot = Autopilot(config)
    follower = OrbitPathFollower(config)
    follower.set_path(center, radius, direction=1)
    sensors = StandardSensorSystem()
    inversion = ModelInversionFilter()

    # Repeat the noisy orbit validation without feeding estimates to the autopilot.
    random_state = np.random.get_state()
    np.random.seed(0)
    try:
        readings = sensors.update(state, dt)
        baseline = inversion.update(readings, dt)
        attitude = AttitudeEKF(x0=baseline.attitude_angles[:2])
        previous_u = np.r_[baseline.angular_rates, baseline.airspeed]
        baseline_errors = []
        ekf_errors = []
        for _ in range(2000):
            course, height = follower.guidance(state.ned_position, state.course_angle)
            command = FlightCommand(course=course, altitude=height, airspeed=airspeed)
            control, _ = autopilot.update(state, command, dt)
            state = aircraft.update(state, control, dt, environment.update(state, dt))

            readings = sensors.update(state, dt)
            baseline = inversion.update(readings, dt)
            u = np.r_[baseline.angular_rates, baseline.airspeed]
            estimate = attitude.predict(previous_u, dt)
            if readings.accel.is_new:
                estimate = attitude.update(readings.accel.data * g, u)
            previous_u = u

            truth = state.attitude_angles[:2]
            baseline_errors.append(baseline.attitude_angles[:2] - truth)
            ekf_errors.append(estimate - truth)
    finally:
        np.random.set_state(random_state)

    baseline_rmse = np.rad2deg(np.sqrt(np.mean(np.array(baseline_errors)**2, axis=0)))
    ekf_rmse = np.rad2deg(np.sqrt(np.mean(np.array(ekf_errors)**2, axis=0)))
    assert ekf_rmse[0] < 0.3 * baseline_rmse[0]
    assert ekf_rmse[0] < 5.0
    assert ekf_rmse[1] < 3.0
