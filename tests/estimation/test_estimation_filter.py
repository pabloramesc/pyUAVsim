from dataclasses import replace

import numpy as np
import pytest

from simulator.estimation.alpha_filter import AlphaFilter
from simulator.estimation.model_inversion import ModelInversionFilter
from simulator.sensors.sensor_reading import SensorReading, StandardSensorReadings


def reading(data, sample_time=0.0, delivery_time=0.0):
    data = np.array(data, dtype=float)
    return SensorReading(
        sample_time=sample_time,
        delivery_time=delivery_time,
        data=data,
        ideal_data=data.copy(),
    )


def standard_readings() -> StandardSensorReadings:
    return StandardSensorReadings(
        accel=reading([0.0, 0.0, -1.0]),
        gyro=reading([0.0, 0.0, 0.0]),
        baro=reading([101.325]),
        airspeed=reading([0.5 * 1.225 * 25.0**2 / 1e3]),
        compass=reading([0.0]),
        gps=reading([10.0, 20.0, 30.0, 24.0, 90.0]),
    )


def test_alpha_filter_variable_timestep_and_reset():
    lpf = AlphaFilter(tau=0.1)
    assert lpf.update(0.0, dt=0.01) == pytest.approx(0.0)
    first = lpf.update(1.0, dt=0.05)
    assert first == pytest.approx(1.0 - np.exp(-0.5))
    assert lpf.update(1.0, dt=0.15) == pytest.approx(1.0 - np.exp(-2.0))

    lpf.reset()
    assert lpf.update(5.0, dt=0.01) == pytest.approx(5.0)


def test_alpha_filter_zero_time_constant():
    passthrough = AlphaFilter(tau=0.0)
    passthrough.update(1.0, dt=0.01)
    assert passthrough.update(3.0, dt=0.01) == pytest.approx(3.0)


def test_estimated_state_interface():
    estimator = ModelInversionFilter()
    state = estimator.update(standard_readings(), dt=0.01)

    assert state.airspeed == pytest.approx(25.0)
    assert state.altitude == pytest.approx(0.0)
    assert state.groundspeed == pytest.approx(24.0)
    assert state.course_angle == pytest.approx(np.pi / 2)
    assert state.yaw_rate == pytest.approx(0.0)
    np.testing.assert_allclose(state.ned_position, [10.0, 20.0, -30.0])
    assert state.as_array().shape == (13,)


def test_model_inversion_filters_each_sample_once():
    estimator = ModelInversionFilter()
    readings = standard_readings()
    initial = estimator.update(readings, dt=0.01)
    assert initial.p == 0.0

    # Gyroscope sample arrives late. The sampling interval is 0.1 s.
    readings = replace(readings, gyro=reading([90.0, 0.0, 0.0], 0.1, 0.2))
    state = estimator.update(readings, dt=0.01)
    expected = np.deg2rad(90.0) * (1.0 - np.exp(-0.1 / 0.05))
    assert state.p == pytest.approx(expected)

    # Reading the same measurement repeatedly must not filter it again.
    held = replace(readings, gyro=replace(readings.gyro, is_new=False))
    for _ in range(10):
        assert estimator.update(held, dt=0.01).p == pytest.approx(expected)

    estimator.reset()
    assert estimator.update(held, dt=0.01).p == pytest.approx(np.pi / 2)
    assert estimator.update(held, dt=0.01).p == pytest.approx(np.pi / 2)


def test_model_inversion_compass_wraps_at_north():
    estimator = ModelInversionFilter()
    readings = replace(standard_readings(), compass=reading([359.0]))
    estimator.update(readings, dt=0.01)
    readings = replace(readings, compass=reading([1.0], 0.1, 0.1))
    state = estimator.update(readings, dt=0.01)
    assert abs(np.rad2deg(np.angle(np.exp(1j * state.yaw)))) < 1.0
