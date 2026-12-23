"""Verify environment model selection and sampling."""

import numpy as np
import pytest

from pyuavsim.aircraft import AircraftState
from pyuavsim.environment import (
    ConstantAtmosphere,
    ConstantWindModel,
    DrydenWindModel,
    Environment,
    ISAAtmosphere,
)
from pyuavsim.environment.isa import isa_density, isa_pressure, isa_temperature
from pyuavsim.sensors.airspeed import Airspeed, AirspeedParams
from pyuavsim.sensors.baro import Baro, BaroParams


def flight_state(altitude=1000.0, yaw=0.0):
    x = np.zeros(12)
    x[2] = -altitude
    x[3] = 25.0
    x[8] = yaw
    return AircraftState(x)


def test_default_models_provide_constant_sea_level_conditions():
    state = flight_state()
    environment = Environment()
    conditions = environment.update(state, 0.01)
    assert conditions.atmosphere.density == state.rho == 1.225
    assert conditions.atmosphere.pressure == 101325.0
    assert conditions.atmosphere.temperature == 288.15
    np.testing.assert_array_equal(conditions.wind, np.zeros(3))
    assert environment.update(flight_state(2000.0), 0.01).atmosphere == conditions.atmosphere


def test_configured_constant_models_and_sensors_use_same_conditions():
    wind = np.array([5.0, 0.0, 0.0])
    atmosphere = ConstantAtmosphere(density=1.0, pressure=90000.0, temperature=280.0)
    wind_model = ConstantWindModel(wind)
    environment = Environment(atmosphere=atmosphere, wind_model=wind_model)
    state = flight_state()
    conditions = environment.update(state, 0.01)
    local_state = AircraftState(state.x, conditions=conditions)
    wind_model.wind[0] = 10.0
    assert environment.atmosphere is atmosphere
    assert environment.wind_model is wind_model
    np.testing.assert_array_equal(local_state.wind, [5.0, 0.0, 0.0])
    assert local_state.airspeed == pytest.approx(20.0)
    pressure, _ = Baro(BaroParams()).measure(local_state, t=0.0)
    pitot, _ = Airspeed(AirspeedParams()).measure(local_state, t=0.0)
    np.testing.assert_allclose(pressure, [90.0])
    np.testing.assert_allclose(pitot, [0.2])


def test_isa_selection_samples_current_altitude():
    environment = Environment(atmosphere="isa", wind_model="constant")
    assert isinstance(environment.atmosphere, ISAAtmosphere)
    for altitude in (1000.0, 2000.0):
        conditions = environment.update(flight_state(altitude), 0.01).atmosphere
        assert conditions.density == isa_density(altitude)
        assert conditions.pressure == isa_pressure(altitude)
        assert conditions.temperature == isa_temperature(altitude)


@pytest.mark.parametrize("kwargs", [{"atmosphere": "unknown"}, {"wind_model": "unknown"}])
def test_unknown_model_names(kwargs):
    with pytest.raises(ValueError, match="Unknown"):
        Environment(**kwargs)


def test_dryden_seed_and_frame_transformation():
    assert isinstance(Environment(wind_model="dryden").wind_model, DrydenWindModel)
    steady = np.array([2.0, 1.0, 0.0])
    model = DrydenWindModel(steady_wind=steady, seed=3)
    rotated_model = DrydenWindModel(steady_wind=steady, seed=3)
    state = flight_state()
    rotated = flight_state(yaw=np.pi / 2)
    np.testing.assert_allclose(model.update(state, 0.0), steady)
    for _ in range(10):
        gust = model.update(state, 0.1) - steady
        rotated_gust = rotated_model.update(rotated, 0.1) - steady
        np.testing.assert_allclose(rotated.R_vb @ rotated_gust, gust, atol=1e-12)
    assert np.linalg.norm(gust) > 0.0
    model.reset()
    np.testing.assert_allclose(model.update(state, 0.0), steady)


def test_dryden_gust_standard_deviations():
    intensities = np.array([1.0, 2.0, 0.5])
    model = DrydenWindModel(length_scales=(5.0, 8.0, 10.0), intensities=intensities, seed=10)
    state = flight_state()
    samples = np.array([model.update(state, 1.0) for _ in range(2000)])
    np.testing.assert_allclose(samples.std(axis=0), intensities, rtol=0.07)
    np.testing.assert_allclose(samples.mean(axis=0), 0.0, atol=0.1)
