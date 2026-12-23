"""Validate complete state estimation from the simulator's standard readings."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pyuavsim.aircraft import AircraftDynamics, load_airframe_parameters_from_yaml
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand, OrbitPathFollower
from pyuavsim.environment import Environment
from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT as g
from pyuavsim.environment.isa import isa_density, isa_pressure
from pyuavsim.estimation import AttitudePositionEKF, FullStateEKF, ModelInversionFilter
from pyuavsim.math.angles import diff_angle_pi
from pyuavsim.sensors.sensor_reading import SensorReading, StandardSensorReadings
from pyuavsim.sensors.sensor_system import StandardSensorSystem


def reading(values, sample_time=0.0):
    data = np.array(values, dtype=float)
    return SensorReading(sample_time, sample_time, data, data.copy())


def straight_readings():
    altitude = 1000.0
    airspeed = 25.0
    return StandardSensorReadings(
        accel=reading([0.0, 0.0, -1.0]),
        gyro=reading([0.0, 0.0, 0.0]),
        baro=reading([isa_pressure(altitude) / 1000.0]),
        airspeed=reading([0.5 * isa_density(altitude) * airspeed**2 / 1000.0]),
        compass=reading([0.0]),
        gps=reading([10.0, 20.0, altitude, airspeed, 0.0]),
    )


def test_attitude_position_ekf_initializes_from_sensor_data():
    estimator = AttitudePositionEKF()
    state = estimator.update(straight_readings(), dt=0.01)
    np.testing.assert_allclose(state.ned_position, [10.0, 20.0, -1000.0])
    np.testing.assert_allclose(state.angular_rates, 0.0)
    assert state.altitude == pytest.approx(1000.0)
    assert state.airspeed == pytest.approx(25.0)
    assert state.groundspeed == pytest.approx(25.0)
    assert diff_angle_pi(state.yaw, 0.0) == pytest.approx(0.0)
    np.testing.assert_allclose(estimator.horizontal_wind, 0.0, atol=1e-6)
    assert state.as_array().shape == (13,)


def test_attitude_position_ekf_propagates_position_during_gps_hold():
    estimator = AttitudePositionEKF()
    readings = straight_readings()
    estimator.update(readings, dt=0.01)
    for dt in (0.2, 0.3):
        state = estimator.update(readings, dt=dt)
    assert state.pn == pytest.approx(22.5, abs=1e-6)
    assert state.pe == pytest.approx(20.0, abs=1e-6)


def test_attitude_position_ekf_corrects_each_delivered_sample_once(monkeypatch):
    estimator = AttitudePositionEKF()
    initial = straight_readings()
    estimator.update(initial, dt=0.01)
    accel_updates = []
    gps_updates = []
    update_attitude = estimator.attitude_ekf.update
    update_gps = estimator.position_ekf.update_gps

    def record_attitude(z, u):
        accel_updates.append(z.copy())
        return update_attitude(z, u)

    def record_gps(z, u):
        gps_updates.append(z.copy())
        return update_gps(z, u)

    monkeypatch.setattr(estimator.attitude_ekf, "update", record_attitude)
    monkeypatch.setattr(estimator.position_ekf, "update_gps", record_gps)
    for _ in range(3):
        estimator.update(initial, dt=0.01)
    assert not accel_updates and not gps_updates

    updated = replace(
        initial,
        accel=reading([0.0, 0.0, -1.0], 0.1),
        gps=reading([35.0, 20.0, 1000.0, 25.0, 1.0], 1.0),
    )
    estimator.update(updated, dt=0.01)
    estimator.update(updated, dt=0.01)
    estimator.update(initial, dt=0.01)  # Older samples must not be used again.
    assert len(accel_updates) == len(gps_updates) == 1
    np.testing.assert_allclose(accel_updates[0], [0.0, 0.0, -g])
    np.testing.assert_allclose(gps_updates[0], [35.0, 20.0, 25.0, np.deg2rad(1.0)])


def test_attitude_position_ekf_reset_reinitializes_from_next_readings():
    estimator = AttitudePositionEKF()
    initial = straight_readings()
    estimator.update(initial, dt=0.01)
    estimator.update(initial, dt=0.5)
    estimator.reset()
    with pytest.raises(RuntimeError, match="not been initialized"):
        _ = estimator.horizontal_wind
    next_readings = replace(initial, gps=reading([50.0, 60.0, 1000.0, 25.0, 0.0]))
    expected = AttitudePositionEKF().update(next_readings, dt=0.01)
    restarted = estimator.update(next_readings, dt=0.01)
    np.testing.assert_allclose(restarted.as_array(), expected.as_array())


def test_attitude_position_ekf_handles_gps_with_undefined_course_at_rest():
    estimator = AttitudePositionEKF()
    readings = replace(straight_readings(), gps=reading([0.0, 0.0, 1000.0, 0.0, np.nan]))
    state = estimator.update(readings, dt=0.01)
    assert np.isfinite(state.as_array()).all()
    state = estimator.update(readings, dt=0.01)
    assert np.isfinite(state.as_array()).all()
    assert state.groundspeed == pytest.approx(0.0)


@pytest.mark.parametrize("estimator_class", [AttitudePositionEKF, FullStateEKF])
def test_ekf_improves_estimation_during_orbit_tracking(estimator_class):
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
    ekf = estimator_class()
    direct_errors = []
    ekf_errors = []
    random_state = np.random.get_state()
    np.random.seed(0)
    try:
        for _ in range(2000):
            readings = sensors.update(state, dt)
            direct = inversion.update(readings, dt)
            estimate = ekf.update(readings, dt)
            truth = np.array([state.roll, state.pn, state.pe, state.course_angle])
            for result, errors in ((direct, direct_errors), (estimate, ekf_errors)):
                error = np.array([result.roll, result.pn, result.pe, result.course_angle]) - truth
                error[3] = diff_angle_pi(result.course_angle, state.course_angle)
                errors.append(error)
            course, height = follower.guidance(state.ned_position, state.course_angle)
            control, _ = autopilot.update(state, FlightCommand(course=course, altitude=height, airspeed=airspeed), dt)
            state = aircraft.update(state, control, dt, environment.update(state, dt))
    finally:
        np.random.set_state(random_state)

    direct_rmse = np.sqrt(np.mean(np.array(direct_errors)**2, axis=0))
    ekf_rmse = np.sqrt(np.mean(np.array(ekf_errors)**2, axis=0))
    assert np.all(ekf_rmse < direct_rmse)
    assert np.rad2deg(ekf_rmse[0]) < 5.0
    assert np.linalg.norm(ekf_rmse[1:3]) < 2.0
    assert np.rad2deg(ekf_rmse[3]) < 1.5
