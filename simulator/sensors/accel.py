"""
Copyright (c) 2024 Pablo Ramirez Escudero

This software is released under the MIT License.
https://opensource.org/licenses/MIT
"""

from dataclasses import dataclass, field

import numpy as np

from simulator.aircraft.aircraft_state import AircraftState
from simulator.environment.constants import EARTH_GRAVITY_CONSTANT as g
from simulator.sensors.noise_models import get_white_noise
from simulator.sensors.sensor import Sensor, SensorParams
from simulator.sensors.signal_simulation import digitalize, saturate


@dataclass
class AccelParams(SensorParams):
    """
    Tri-axial accelerometer configuration handler, children of `SensorParams`

    Attributes
    ----------
    full_scale : float, optional
        The accelerometer measurement range as (-full_scale, full_scale) in g, by default 16.0

    resolution : int, optional
        The resolution of the accelerometer ADC in bits, by default 16

    noise_density : float, optional
        The accelerometer white noise parameter in g/sqrt(Hz), by default 0.0

    offset : numpy.ndarray, optional
        3 size array with accelerometer's constant bias for each axis in g, by default np.zeros(3)
    """

    sample_rate: float = 100.0  # Hz
    reading_delay: float = 0.0  # seconds
    full_scale: float = 16.0
    resolution: int = 16
    noise_density: float = 250.0e-6  # 250 ug/sqrt(Hz)
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))


class Accel(Sensor):
    def __init__(
        self, params: AccelParams, name: str = "acc"
    ) -> None:
        super().__init__(
            params,
            name=name,
            reading_names=["acc_x", "acc_y", "acc_z"],
            reading_units=["g", "g", "g"],
        )

        self.params = params

        self.ideal_value = np.zeros(3)
        self.noisy_value = np.zeros(3)

    def get_ideal_value(self, state: AircraftState, t: float) -> np.ndarray:
        R_vb = state.R_vb
        v_dot = state.body_acceleration
        omega = state.angular_rates
        v = state.body_velocity
        acc = v_dot + np.cross(omega, v) - R_vb @ np.array([0.0, 0.0, g])
        return acc / g

    def get_noisy_value(self, t: float) -> np.ndarray:
        if self.ideal_value is None:
            raise ValueError("Ideal value has not been computed yet.")
        reading = (
            self.ideal_value
            + get_white_noise(Nd=self.params.noise_density, fs=self.sample_rate, nlen=3)
            + self.params.offset
        )
        reading = saturate(reading, -self.params.full_scale, +self.params.full_scale)
        reading = digitalize(reading, self.params.full_scale, self.params.resolution)
        return reading
