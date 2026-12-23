"""Validate the uavbook GPS smoother and its independent measurement updates."""

import numpy as np
import pytest

from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT as g
from pyuavsim.estimation.position_ekf import PositionEKF
from pyuavsim.math.angles import diff_angle_pi
from pyuavsim.math.numeric_differentiation import jacobian


def position_filter():
    return PositionEKF(np.array([10.0, 20.0, 25.0, 0.4]), yaw=0.5, airspeed=24.0)


def test_position_initialization_satisfies_wind_triangle():
    Va, yaw = 25.0, 0.6
    wind = np.array([3.0, -4.0])
    ground_velocity = Va * np.array([np.cos(yaw), np.sin(yaw)]) + wind
    Vg = np.linalg.norm(ground_velocity)
    course = np.arctan2(ground_velocity[1], ground_velocity[0])
    ekf = PositionEKF(np.array([10.0, 20.0, Vg, course]), yaw, Va)
    np.testing.assert_allclose(ekf.ekf.x[4:6], wind)
    np.testing.assert_allclose(ekf.h_wind(ekf.ekf.x, [Va, 0.0, 0.0, 0.0, 0.0]), 0.0, atol=1e-12)


def test_position_propagation_does_not_count_wind_twice():
    ekf = position_filter()
    x = np.array([12.0, 20.0, 24.0, 0.6, 2.0, -3.0, 0.8])
    u = np.array([25.0, 0.15, 0.2, 0.3, 0.1])
    derivative = ekf.f(x, u)
    Vg, course, wn, we, yaw = x[2:]
    Va, q, r, phi, theta = u
    yaw_rate = (q * np.sin(phi) + r * np.cos(phi)) / np.cos(theta)
    velocity = Va * np.array([np.cos(yaw), np.sin(yaw)]) + [wn, we]
    acceleration = Va * yaw_rate * np.array([-np.sin(yaw), np.cos(yaw)])
    np.testing.assert_allclose(derivative[:2], Vg * np.array([np.cos(course), np.sin(course)]))
    assert derivative[2] == pytest.approx(velocity @ acceleration / Vg)
    assert derivative[3] == pytest.approx(g * np.tan(phi) * np.cos(course - yaw) / Vg)
    assert derivative[6] == pytest.approx(yaw_rate)


@pytest.mark.parametrize("Vg,course,yaw", [(24.0, 0.6, 0.8), (19.0, -1.2, 0.4), (0.0, 0.6, 0.8)])
def test_position_jacobians_match_numerical_derivatives(Vg, course, yaw):
    ekf = position_filter()
    x = np.array([12.0, 20.0, Vg, course, 2.0, -3.0, yaw])
    u = np.array([25.0, 0.15, 0.2, 0.3, 0.1])
    for model, analytic in [(ekf.f, ekf.F_jacobian), (ekf.h_gps, ekf.H_gps), (ekf.h_wind, ekf.H_wind)]:
        numerical = jacobian(lambda state: model(state, u), x)
        np.testing.assert_allclose(analytic(x, u), numerical, atol=2e-5)


def test_position_gps_course_update_wraps_at_north():
    ekf = PositionEKF(np.array([0.0, 0.0, 25.0, np.deg2rad(359.0)]), np.deg2rad(359.0), 25.0)
    u = np.array([25.0, 0.0, 0.0, 0.0, 0.0])
    gps = np.array([0.0, 0.0, 25.0, np.deg2rad(1.0)])
    x = ekf.update_gps(gps, u)
    assert abs(np.rad2deg(diff_angle_pi(x[3], gps[3]))) < 0.1
    assert x[3] > np.deg2rad(359.0)
    assert gps[3] == pytest.approx(np.deg2rad(1.0))


def test_position_handles_low_groundspeed_and_undefined_course():
    ekf = PositionEKF(np.array([0.0, 0.0, 0.0, np.nan]), yaw=0.2, airspeed=0.0)
    u = np.zeros(5)
    assert np.isfinite(ekf.predict(u, 0.1)).all()
    ekf.update_wind(u)
    estimate = ekf.update_gps([0.0, 0.0, -0.02, np.nan], u)
    assert estimate[2] >= 0.0
    assert estimate[3] == pytest.approx(0.2)
    assert np.isfinite(ekf.ekf.P).all()

    moving = np.array([0.0, 0.0, 20.0, 0.5])
    ekf.update_gps(moving, np.array([20.0, 0.0, 0.0, 0.0, 0.0]))
    assert ekf.ekf.x[2] > ekf.min_groundspeed
    assert abs(diff_angle_pi(ekf.ekf.x[3], moving[3])) < 0.01


def test_position_reset_restores_initial_state_and_covariance():
    ekf = position_filter()
    initial_state = ekf.ekf.x.copy()
    initial_covariance = ekf.ekf.P.copy()
    ekf.predict(np.array([24.0, 0.0, 0.0, 0.0, 0.0]), 0.25)
    ekf.reset()
    np.testing.assert_allclose(ekf.ekf.x, initial_state)
    np.testing.assert_allclose(ekf.ekf.P, initial_covariance)


def test_position_smooths_gps_between_samples_on_circular_trajectory():
    Va, radius, dt = 25.0, 200.0, 0.01
    turn_rate = Va / radius
    roll = np.arctan(Va * turn_rate / g)
    course0 = np.deg2rad(350.0)
    u = np.array([Va, turn_rate * np.sin(roll), turn_rate * np.cos(roll), roll, 0.0])
    gps = np.array([0.0, 0.0, Va, course0])
    ekf = PositionEKF(gps, course0, Va)
    raw_errors, filtered_errors = [], []
    for k in range(1, 2001):
        course = course0 + turn_rate * k * dt
        truth = radius * np.array([np.sin(course) - np.sin(course0), np.cos(course0) - np.cos(course)])
        ekf.predict(u, dt)
        estimate = ekf.update_wind(u)
        if k % 100 == 0:
            gps = np.r_[truth, Va, course % (2 * np.pi)]
            estimate = ekf.update_gps(gps, u)
        raw_errors.append(np.linalg.norm(gps[:2] - truth))
        filtered_errors.append(np.linalg.norm(estimate[:2] - truth))
        assert abs(diff_angle_pi(estimate[3], course)) < 0.01
    assert np.sqrt(np.mean(np.square(raw_errors))) > 10.0
    assert np.sqrt(np.mean(np.square(filtered_errors))) < 0.1
