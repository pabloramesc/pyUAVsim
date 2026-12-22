from dataclasses import dataclass

import numpy as np

from simulator.aircraft.aircraft_state import AircraftState
from simulator.math.angles import wrap_angle_2pi
from simulator.sensors.sensor import Sensor, SensorParams


@dataclass
class CompassParams(SensorParams):
    """
    Digital compass configuration handler, children of `SensorParams`

    Attributes
    ----------
    bias : float, optional
        Constant bias added to the compass reading (in degrees). Default is 0.5.
    accuracy : float, optional
        Standard deviation of the Gaussian noise added to the compass reading (in degrees). Default is 3.0.
    """

    sample_rate: float = 8.0  # Hz
    reading_delay: float = 0.0  # seconds
    bias: float = 0.5
    accuracy: float = 3.0  # degrees


class Compass(Sensor):
    params: CompassParams

    def __init__(
        self, params: CompassParams, name: str = "hdg"
    ) -> None:
        super().__init__(
            params, name=name, reading_names=["heading"], reading_units=["deg"]
        )

    def measure(
        self, state: AircraftState, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        heading = wrap_angle_2pi(state.yaw)  # in radians
        ideal_value = np.rad2deg([heading])  # convert to degrees

        reading = ideal_value + np.random.normal(
            self.params.bias, self.params.accuracy
        )
        return ideal_value, reading % 360.0  # wrap to [0, 360) degrees
