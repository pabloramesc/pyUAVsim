from dataclasses import dataclass

import numpy as np

from simulator.aircraft.aircraft_state import AircraftState
from simulator.environment.isa import isa_density
from simulator.sensors.sensor import Sensor, SensorParams
from simulator.sensors.signal import saturate


@dataclass
class AirspeedParams(SensorParams):
    """
    Differential pressure sensor (airspeed) configuration handler, children of `SensorParams`

    Attributes
    ----------
    min_value : float, optional
        The minimum measurable differential pressure in kPa, by default 0.0
    max_value : float, optional
        The maximum measurable differential pressure in kPa, by default 4.0
    bias : float, optional
        The constant bias in kPa, by default 0.020
    deviation : float, optional
        The standard deviation in kPa, by default 0.002
    """

    sample_rate: float = 10.0  # Hz
    reading_delay: float = 0.0  # seconds
    min_value: float = 0.0
    max_value: float = 4.0
    bias: float = 0.020
    deviation: float = 0.002


class Airspeed(Sensor):
    params: AirspeedParams

    def __init__(self, params: AirspeedParams, name: str = "asp") -> None:
        super().__init__(
            params,
            name=name,
            reading_names=["diff_pressure"],
            reading_units=["kPa"],
        )

    def measure(
        self, state: AircraftState, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        h = state.altitude
        rho = isa_density(h)
        Va = state.airspeed
        p = 0.5 * rho * Va**2
        ideal_value = np.array([p]) * 1e-3  # Convert to kPa

        reading = ideal_value + np.random.normal(
            loc=self.params.bias, scale=self.params.deviation, size=1
        )
        reading = saturate(
            reading, min_val=self.params.min_value, max_val=self.params.max_value
        )
        return ideal_value, reading
