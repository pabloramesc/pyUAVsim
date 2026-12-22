import numpy as np
import pytest

from simulator.aircraft.aircraft_state import AircraftState
from simulator.sensors.compass import Compass, CompassParams
from simulator.sensors.sensor_system import SensorSystem


def aircraft_state(heading: float = 0.0) -> AircraftState:
    x = np.zeros(12)
    x[3] = 25.0
    x[8] = np.deg2rad(heading)
    return AircraftState(x)


def test_update_samples_explicit_state_at_current_time():
    sensors = SensorSystem(compass_params=CompassParams(
        sample_rate=10.0, bias=0.0, accuracy=0.0
    ))
    sensors.initialize(aircraft_state(), t=2.0)

    initial = sensors.update(aircraft_state(), dt=0.1)
    updated = sensors.update(aircraft_state(45.0), dt=0.1)

    assert initial.compass.time == pytest.approx(2.0)
    assert updated.compass.time == pytest.approx(2.1)
    assert updated.compass.data.item() == pytest.approx(45.0)
    assert initial.compass.data.item() == pytest.approx(0.0)
    assert updated.as_array().shape == (14,)
    assert sensors.t == pytest.approx(2.2)


def test_sensor_sample_rates_and_freshness():
    sensors = SensorSystem()
    state = aircraft_state()
    sensors.initialize(state)

    counts = dict.fromkeys(("accel", "gyro", "baro", "airspeed", "compass", "gps"), 0)
    for _ in range(100):
        readings = sensors.update(state, dt=0.01)
        for name in counts:
            counts[name] += getattr(readings, name).is_new

    assert counts == {
        "accel": 100,
        "gyro": 80,
        "baro": 10,
        "airspeed": 10,
        "compass": 8,
        "gps": 1,
    }
    assert sensors.update(state, dt=0.01).gps.is_new
    assert not sensors.update(state, dt=0.01).gps.is_new


def test_delay_longer_than_sample_period():
    sensor = Compass(CompassParams(
        sample_rate=10.0, reading_delay=0.25, bias=0.0, accuracy=0.0
    ))
    sensor.initialize(aircraft_state(), t=0.0)
    assert sensor.read(0.0).is_new

    for k in range(1, 4):
        sensor.update(aircraft_state(10.0 * k), t=k * 0.1)

    assert not sensor.read(0.34).is_new
    assert sensor.get_data_time(0.35) == pytest.approx(0.1)
    reading = sensor.read(0.35)
    assert reading.is_new
    assert reading.time == pytest.approx(0.1)
    assert reading.data.item() == pytest.approx(10.0)
    assert not sensor.read(0.4).is_new

    reading = sensor.read(0.45)
    assert reading.is_new
    assert reading.time == pytest.approx(0.2)
    assert reading.data.item() == pytest.approx(20.0)

    sensor.initialize(aircraft_state(90.0), t=1.0)
    reading = sensor.read(1.0)
    assert reading.is_new
    assert reading.time == pytest.approx(1.0)
    assert reading.data.item() == pytest.approx(90.0)
