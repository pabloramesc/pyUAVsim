"""
Copyright (c) 2022 Pablo Ramirez Escudero

This software is released under the MIT License.
https://opensource.org/licenses/MIT
"""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, replace
from math import floor, isfinite

import numpy as np

from simulator.aircraft import AircraftState
from simulator.sensors.sensor_reading import SensorReading


@dataclass
class SensorParams(ABC):
    """
    General sensor configuration handler

    Attributes
    ----------
    sample_rate : float
        Sensor sampling rate in Hz

    reading_delay : float
        Sensor processing delay between sampling and reading available
    """

    sample_rate: float
    reading_delay: float


class Sensor(ABC):
    def __init__(
        self,
        params: SensorParams,
        name: str | None = None,
        reading_names: list[str] | None = None,
        reading_units: list[str] | None = None,
    ) -> None:
        """General sensor class initialization.

        Parameters
        ----------
        params : SensorParams
            Parameters of the sensor
        name : str, optional
            Name of the sensor, by default None
        reading_names : list[str], optional
            Names of each reading provided by the sensor, by default None
        reading_units : list[str], optional
            Units of each reading provided by the sensor, by default None
        """
        if not isfinite(params.sample_rate) or params.sample_rate <= 0.0:
            raise ValueError("Sensor sample rate must be finite and positive.")
        if not isfinite(params.reading_delay) or params.reading_delay < 0.0:
            raise ValueError("Sensor reading delay must be finite and nonnegative.")

        self.params = params
        self.sample_rate = params.sample_rate
        self.sample_period = 1.0 / params.sample_rate
        self.reading_delay = params.reading_delay

        self.name = name if name is not None else type(self).__name__
        self.reading_names = reading_names
        self.reading_units = reading_units

        self._next_sample_time = 0.0
        self._pending_readings: deque[SensorReading] = deque()
        self._latest_reading: SensorReading | None = None

    def reset(self) -> None:
        """Clear sampling and delivery history."""
        self._latest_reading = None
        self._pending_readings.clear()
        self._next_sample_time = 0.0

    def update(self, state: AircraftState, t: float) -> SensorReading:
        """Sample the state if due and return the latest delivered reading."""

        # Initialize
        if self._latest_reading is None:
            ideal_value, noisy_value = self.measure(state, t)
            self._latest_reading = SensorReading(
                sample_time=t,
                delivery_time=t,
                data=noisy_value,
                ideal_data=ideal_value,
            )
            self._next_sample_time = t + self.sample_period

        # Update if required
        elif t + 1e-9 >= self._next_sample_time:
            ideal_value, noisy_value = self.measure(state, t)
            reading = SensorReading(
                sample_time=t,
                delivery_time=t + self.reading_delay,
                data=noisy_value,
                ideal_data=ideal_value,
            )
            self._pending_readings.append(reading)

            # Keep the sampling schedule independent of simulation step rounding.
            periods = (
                floor((t + 1e-9 - self._next_sample_time) / self.sample_period) + 1
            )
            self._next_sample_time += periods * self.sample_period

        while self._pending_readings:
            if self._pending_readings[0].delivery_time > t + 1e-9:
                break
            self._latest_reading = self._pending_readings.popleft()

        reading = self._latest_reading
        if reading.is_new:
            self._latest_reading = replace(reading, is_new=False)
        return reading

    @abstractmethod
    def measure(
        self, state: AircraftState, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ideal and noisy values from the same sampling instant."""
