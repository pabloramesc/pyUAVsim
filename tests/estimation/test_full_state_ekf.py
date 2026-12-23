"""Tests for the coupled inertial navigation EKF."""

from dataclasses import replace

import numpy as np
import pytest

from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT as g
from pyuavsim.environment.isa import isa_density, isa_pressure
from pyuavsim.estimation import FullStateEKF
from pyuavsim.math.angles import diff_angle_pi
from pyuavsim.math.rotation import rot_matrix_zyx
from pyuavsim.sensors.sensor_reading import SensorReading, StandardSensorReadings


def readings(t=0.0, gyro_bias=0.0):
    def sample(data):
        data = np.array(data, dtype=float)
        return SensorReading(t, t, data, data.copy())

    return StandardSensorReadings(
        accel=sample([0.0, 0.0, -1.0]),
        gyro=sample([0.0, 0.0, gyro_bias]),
        baro=sample([isa_pressure(1000.0) / 1000.0]),
        airspeed=sample([0.5 * isa_density(1000.0) * 25.0**2 / 1000.0]),
        compass=sample([0.0]),
        gps=sample([10.0 + 25.0 * t, 20.0, 1000.0, 25.0, 0.0]),
    )


def test_full_state_process_and_measurement_models():
    estimator = FullStateEKF()
    angles = np.deg2rad([20.0, 5.0, 90.0])
    R = rot_matrix_zyx(angles)
    velocity = np.array([25.0, 0.0, 0.0])
    bias = np.deg2rad([0.1, 0.2, 0.3])
    wind = np.array([3.0, 4.0, 0.0])
    body_velocity = velocity + R @ wind
    x = np.r_[10.0, 20.0, -1000.0, body_velocity, angles, bias, wind[:2]]
    u = np.r_[bias, -R @ [0.0, 0.0, g]]

    np.testing.assert_allclose(estimator.f(x, u), np.r_[R.T @ body_velocity, np.zeros(11)])
    np.testing.assert_allclose(estimator.h_gps(x, u), np.r_[x[:3], (R.T @ body_velocity)[:2]])
    np.testing.assert_allclose(estimator.h_airspeed(x, u), [0.5 * isa_density(1000.0) * 25.0**2 / 1000.0])
    np.testing.assert_allclose(estimator.h_sideslip(x, u), 0.0, atol=1e-12)


def test_full_state_propagates_during_gps_hold_and_resets():
    estimator = FullStateEKF()
    initial = readings()
    state = estimator.update(initial, 0.01)
    assert estimator.ekf.x.shape == (14,)
    np.testing.assert_allclose(state.ned_position, [10.0, 20.0, -1000.0])
    assert state.airspeed == pytest.approx(25.0)
    state = estimator.update(initial, 0.5)
    np.testing.assert_allclose(state.ned_position, [22.5, 20.0, -1000.0])
    assert estimator.ekf.P[0, 3] != 0.0
    estimator.reset()
    with pytest.raises(RuntimeError, match="not been initialized"):
        _ = estimator.horizontal_wind
    restarted = estimator.update(initial, 0.01)
    np.testing.assert_allclose(restarted.ned_position, [10.0, 20.0, -1000.0])


def test_full_state_corrects_new_measurements_once(monkeypatch):
    estimator = FullStateEKF()
    initial = readings()
    estimator.update(initial, 0.01)
    corrections = []
    update = estimator.ekf.update

    def record(z, u, h, R):
        corrections.append(h.__name__)
        return update(z, u, h, R)

    monkeypatch.setattr(estimator.ekf, "update", record)
    estimator.update(initial, 0.01)
    assert corrections == []
    updated = readings(0.01)
    estimator.update(updated, 0.01)
    estimator.update(updated, 0.01)
    estimator.update(initial, 0.01)
    assert corrections == ["h_baro", "h_airspeed", "h_sideslip", "h_compass", "h_gps"]


def test_full_state_estimates_gyro_bias():
    estimator = FullStateEKF()
    dt = 0.02
    bias = 0.4
    held = readings(gyro_bias=bias)
    for k in range(1000):
        current = readings(k * dt, gyro_bias=bias)
        held = replace(held, gyro=current.gyro, accel=current.accel)
        if k % 5 == 0:
            held = replace(held, baro=current.baro, airspeed=current.airspeed, compass=current.compass)
        if k % 50 == 0:
            held = replace(held, gps=current.gps)
        state = estimator.update(held, dt)
    assert abs(np.rad2deg(diff_angle_pi(state.yaw, 0.0))) < 0.5
    assert np.rad2deg(estimator.ekf.x[11]) == pytest.approx(bias, abs=0.05)
    assert abs(np.rad2deg(state.r)) < 0.05
    assert np.linalg.eigvalsh(estimator.ekf.P).min() >= 0.0


def test_full_state_handles_undefined_course_when_stationary():
    initial = readings()
    gps_data = np.array([10.0, 20.0, 1000.0, 0.0, np.nan])
    initial = replace(initial, gps=replace(initial.gps, data=gps_data))
    estimator = FullStateEKF()
    for _ in range(2):
        state = estimator.update(initial, 0.01)
        assert np.isfinite(state.as_array()).all()
        assert state.groundspeed == pytest.approx(0.0)
