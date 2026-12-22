from dataclasses import dataclass

import numpy as np

from simulator.aircraft.aircraft_state import AircraftState
from simulator.environment.isa import isa_pressure
from simulator.sensors.sensor import Sensor, SensorParams
from simulator.sensors.signal import saturate


@dataclass
class BaroParams(SensorParams):
    """
    Absolute pressure sensor (barometer) configuration handler, children of `SensorParams`

    Attributes
    ----------
    min_value : float, optional
        The minimum measurable absolute pressure in kPa, by default 15.0
    max_value : float, optional
        The maximum measurable absolute pressure in kPa, by default 115.0
    bias : float, optional
        The constant bias in kPa, by default 0.125
    deviation : float, optional
        The standard deviation in kPa, by default 0.01
    """

    sample_rate: float = 10.0  # Hz
    reading_delay: float = 0.0  # seconds
    min_value: float = 15.0
    max_value: float = 115.0
    bias: float = 0.125
    deviation: float = 0.01


class Baro(Sensor):
    params: BaroParams

    def __init__(self, params: BaroParams, name: str = "baro") -> None:
        super().__init__(
            params,
            name=name,
            reading_names=["abs_pressure"],
            reading_units=["kPa"],
        )

    def measure(
        self, state: AircraftState, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        h = state.altitude
        p = isa_pressure(h)
        ideal_value = np.array([p]) * 1e-3  # Convert to kPa

        reading = ideal_value + np.random.normal(
            loc=self.params.bias, scale=self.params.deviation, size=1
        )
        reading = saturate(
            reading, min_val=self.params.min_value, max_val=self.params.max_value
        )
        return ideal_value, reading
