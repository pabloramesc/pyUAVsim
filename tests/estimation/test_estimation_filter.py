from dataclasses import replace

import numpy as np
import pytest

from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT as g
from pyuavsim.environment.isa import isa_density, isa_pressure
from pyuavsim.estimation.alpha_filter import AlphaFilter
from pyuavsim.estimation.model_inversion import ModelInversionFilter
from pyuavsim.sensors.sensor_reading import SensorReading, StandardSensorReadings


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


@pytest.mark.parametrize("roll_deg,pitch_deg", [(35.0, -15.0), (-35.0, 15.0)])
def test_model_inversion_unaccelerated_attitude(roll_deg, pitch_deg):
    roll, pitch = np.deg2rad([roll_deg, pitch_deg])
    # Ideal specific force in g for unaccelerated flight (uavbook §8.3.4).
    accel = [
        np.sin(pitch),
        -np.cos(pitch) * np.sin(roll),
        -np.cos(pitch) * np.cos(roll),
    ]
    readings = replace(standard_readings(), accel=reading(accel))

    estimate = ModelInversionFilter().update(readings, dt=0.01)

    np.testing.assert_allclose([estimate.roll, estimate.pitch], [roll, pitch], atol=1e-6)


def test_model_inversion_coordinated_turn_limitation():
    # An ideal coordinated level turn has zero lateral specific force, even
    # though the bank angle is nonzero. Gravity-only inversion cannot recover it.
    airspeed = 25.0
    radius = 100.0
    roll = np.arctan(airspeed**2 / (g * radius))
    yaw_rate = airspeed / radius
    rates = np.array([0.0, yaw_rate * np.sin(roll), yaw_rate * np.cos(roll)])
    gravity = np.array([0.0, g * np.sin(roll), g * np.cos(roll)])
    specific_force = (np.cross(rates, [airspeed, 0.0, 0.0]) - gravity) / g
    readings = replace(
        standard_readings(),
        accel=reading(specific_force),
        gyro=reading(np.rad2deg(rates)),
    )

    estimate = ModelInversionFilter().update(readings, dt=0.01)

    assert np.rad2deg(roll) > 30.0
    assert estimate.roll == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(estimate.angular_rates, rates)


def test_model_inversion_holds_gps_position_between_samples():
    readings = replace(standard_readings(), gps=reading([0.0, 0.0, 30.0, 25.0, 0.0]))
    estimator = ModelInversionFilter()
    estimator.update(readings, dt=0.01)

    held = replace(readings, gps=replace(readings.gps, is_new=False))
    for _ in range(99):
        estimate = estimator.update(held, dt=0.01)
        assert estimate.pn == pytest.approx(0.0)
        assert estimate.groundspeed == pytest.approx(25.0)

    updated = replace(readings, gps=reading([25.0, 0.0, 30.0, 25.0, 0.0], 1.0, 1.0))
    assert estimator.update(updated, dt=0.01).pn == pytest.approx(25.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Constant-density inversion does not match the ISA-based sensors.",
)
@pytest.mark.parametrize(
    "field,expected,tolerance", [("altitude", 1000.0, 0.1), ("airspeed", 25.0, 0.01)]
)
def test_model_inversion_noiseless_isa_air_data(field, expected, tolerance):
    altitude = 1000.0
    airspeed = 25.0
    readings = replace(
        standard_readings(),
        baro=reading([isa_pressure(altitude) / 1000.0]),
        airspeed=reading([0.5 * isa_density(altitude) * airspeed**2 / 1000.0]),
    )

    estimate = ModelInversionFilter().update(readings, dt=0.01)

    assert getattr(estimate, field) == pytest.approx(expected, abs=tolerance)
